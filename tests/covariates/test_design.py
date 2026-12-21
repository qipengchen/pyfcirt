"""Frozen formula encodings, training scales and typed replay."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

import pyfcirt as fc
from pyfcirt.covariates.design import apply_design, fit_design
from pyfcirt.covariates.priors import CoefficientDefaults, coefficient_law
from pyfcirt.data.prepare import prepare_regressions
from pyfcirt.models.priors import same_prior
from tests.factories.inputs import item_input, mixed_model, replay_design
from tests.factories.regressions import regression_pool_uses


@pytest.fixture
def interaction_design(formulae):
    people = pd.DataFrame(
        {"pid": [4, 3, 2, 1], "age": [40.0, 30.0, 20.0, 10.0], "site": ["A", "B", "A", "B"]}
    )
    keys = pd.DataFrame({"pid": [1, 2, 3, 4]})
    spec = fc.Regression("age * site", people, id="pid", standardize_predictors=True)
    return fit_design(spec, keys), people, keys


def test_typed_id_alignment_and_frozen_interaction_replay(interaction_design):
    training, people, keys = interaction_design
    z = (np.array([10.0, 20.0, 30.0, 40.0]) - 25) / np.sqrt(125)
    expected = {"Intercept": np.ones(4), "age": z, "site[A]": [0, 1, 0, 1]}
    expected["age:site[A]"] = z * expected["site[A]"]
    assert set(training.term.values) == expected.keys()
    for term, values in expected.items():
        assert_allclose(training.X.sel(term=term), values)
    assert training.key_0.values.tolist() == [1, 2, 3, 4]
    assert [type(value) for value in training.key_0.values] == [int, int, int, int]
    assert_allclose(replay_design(training, people, keys), training.X)

    people.loc[:, "age"] = 999.0
    new = pd.DataFrame({"pid": [9], "age": [50.0], "site": ["A"]})
    replay = replay_design(training, new, new[["pid"]])
    assert replay.term.identical(training.term)
    assert_allclose(replay.sel(term="age"), [25 / np.sqrt(125)])
    assert_allclose(replay.sel(term="site[A]"), [1])
    assert_allclose(replay.sel(term="age:site[A]"), [25 / np.sqrt(125)])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"site": "unknown"}, "unknown"),
        ({"age": np.nan}, "missing"),
        ({"age": np.inf}, "nonfinite"),
    ],
)
def test_single_person_replay_rejects_unknown_or_invalid_features(
    interaction_design, changes, message
):
    training, _, _ = interaction_design
    new = pd.DataFrame({"pid": [9], "age": [50.0], "site": ["B"]}).assign(**changes)
    with pytest.raises(ValueError, match=message):
        replay_design(training, new, new[["pid"]])


def test_composite_covariate_keys_preserve_large_integer_ids(formulae):
    ids = [2**80, 2**80 + 1]
    data = pd.DataFrame(
        {"block": ["b1", "b2", "b1"], "statement": [ids[0], ids[0], ids[1]], "x": [1.0, 2.0, 4.0]}
    )
    keys = data[["block", "statement"]].iloc[[2, 0, 1]]
    spec = fc.Regression("0 + x", data, id=("block", "statement"), center_predictors=False)
    training = fit_design(spec, keys)
    assert training.key_0.values.tolist() == ["b1", "b1", "b2"]
    assert training.key_1.values.tolist() == [ids[1], ids[0], ids[0]]
    assert_allclose(training.X.sel(term="x"), [4.0, 1.0, 2.0])
    xr.testing.assert_identical(replay_design(training, data, keys), training.X)


@pytest.mark.parametrize("failure", ["missing", "duplicate", "boolean"])
def test_required_covariate_ids_are_not_coerced_or_repaired(formulae, failure):
    keys = pd.DataFrame({"pid": [1, 2]})
    people = pd.DataFrame({"pid": [1, 2], "age": [10.0, 30.0]}).astype({"pid": object})
    if failure == "missing":
        people = people.iloc[:1]
    elif failure == "duplicate":
        people = pd.concat([people, people.iloc[:1]], ignore_index=True)
    else:
        people.at[0, "pid"] = True
    with pytest.raises(ValueError, match="missing required IDs|duplicate IDs|nonempty string"):
        fit_design(fc.Regression("age", people, id="pid"), keys)


@pytest.mark.parametrize(
    ("reference_levels", "expected"),
    [({}, ("west", "fr")), ({"site": "east", "language": "en"}, ("east", "en"))],
)
def test_crossed_design_resolves_population_reference(formulae, reference_levels, expected):
    people = pd.DataFrame(
        {
            "pid": [1, 2, 3, 4],
            "site": pd.Categorical(
                ["east", "west", "west", "east"], categories=["east", "unused", "west"]
            ),
            "language": ["fr", "fr", "en", "en"],
        }
    )
    original_references = reference_levels.copy()
    design = fit_design(
        fc.Regression("site:language", people, id="pid"),
        people[["pid"]],
        include_intercept=False,
        group_columns=("site", "language"),
        reference_levels=reference_levels,
        population_reference=("site", "west"),
    )
    assert reference_levels == original_references
    site_levels = design.attrs["feature_records"][0]["levels"]
    assert site_levels == [expected[0], "east" if expected[0] == "west" else "west"]
    assert design.attrs["group_levels"][0] == expected
    reference_row = (people.site == expected[0]) & (people.language == expected[1])
    assert_array_equal(design.X.values[reference_row], np.zeros((1, 3)))


def test_categorical_design_filters_unused_codes_in_declared_order(formulae):
    people = pd.DataFrame(
        {"pid": [1, 2, 3], "site": pd.Categorical(["a", "b", "c"], ["c", "unused", "a", "b"])}
    )
    design = fit_design(fc.Regression("site", people, id="pid"), people[["pid"]])
    assert design.attrs["feature_records"][0]["levels"] == ["c", "a", "b"]
    assert_array_equal(design.X, [[1, 1, 0], [1, 0, 1], [1, 0, 0]])


@pytest.mark.parametrize(
    ("levels", "other_levels"), [([1, 0], [True, False]), ([True, False], [1, 0])]
)
def test_categorical_replay_preserves_boolean_and_integer_identity(formulae, levels, other_levels):
    people = pd.DataFrame({"pid": [1, 2], "site": pd.Categorical(levels[::-1], categories=levels)})
    design = fit_design(fc.Regression("site", people, id="pid"), people[["pid"]])
    assert design.attrs["feature_records"][0]["levels"] == levels
    assert_array_equal(design.X.values[:, 1], [1, 0])
    positions, identities = np.arange(len(people)), pd.Index(people.pid)
    replay = people.assign(site=pd.Categorical(levels[::-1], categories=levels[::-1]))
    assert_array_equal(apply_design(design, replay, positions, identities), design.X)
    with pytest.raises(ValueError, match="unknown training categories"):
        apply_design(
            design, people.assign(site=pd.Categorical(other_levels)), positions, identities
        )


def test_reference_rows_control_numeric_transform_without_recoding_categories(formulae):
    people = pd.DataFrame(
        {"pid": [1, 2, 3, 4], "x": [10.0, 20.0, 100.0, 200.0], "site": ["A", "A", "B", "B"]}
    )
    design = fit_design(
        fc.Regression("x + site", people, id="pid", standardize_predictors=True),
        people[["pid"]],
        reference_rows=[True, True, False, False],
        include_intercept=False,
    )
    assert "Intercept" not in design.term
    assert_allclose(design.X.sel(term="x"), [-1, 1, 17, 37])
    assert_allclose(design.X.sel(term="site[B]"), [0, 0, 1, 1])
    assert design.attrs["feature_records"][0]["center"] == 15
    assert design.attrs["feature_records"][0]["scale"] == 5
    assert design.attrs["prior_scale_divisors"] == {"x": 1.0, "site[B]": 1.0}
    raw = fit_design(
        fc.Regression("x + site", people, id="pid"),
        people[["pid"]],
        reference_rows=[True, True, False, False],
        include_intercept=False,
    )
    assert raw.attrs["prior_scale_divisors"] == {"x": 5.0, "site[B]": 1.0}


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize("center_predictors", [False, True])
@pytest.mark.parametrize("include_intercept", [False, True])
def test_prior_scale_factors_follow_actual_formulae_columns(
    formulae, standardize, center_predictors, include_intercept
):
    frame = pd.DataFrame(
        {
            "id": range(8),
            "x": [-3.0, -1.0, 1.0, 3.0] * 2,
            "z": [-2, -2, 2, 2] * 2,
            "group": ["C", "C", "C", "A:B", "C", "C", "A:B", "A:B"],
            "site": ["M", "N"] * 4,
        }
    )
    spec = fc.Regression(
        "x * z + x * group + group * site",
        frame,
        id="id",
        standardize_predictors=standardize,
        center_predictors=center_predictors,
    )
    design = fit_design(spec, frame[["id"]], include_intercept=include_intercept)
    sx, sz = (1.0, 1.0) if standardize else (np.sqrt(5), 2.0)
    expected = {
        "x": sx,
        "z": sz,
        "x:z": sx * sz,
        "group[A:B]": 1.0,
        "x:group[A:B]": sx,
        "site[N]": 1.0,
        "group[A:B]:site[N]": 1.0,
    }
    if include_intercept:
        expected["Intercept"] = 1.0
    factors = design.attrs["prior_scale_divisors"]
    assert set(factors) == set(design.term.values) == expected.keys()
    assert_allclose([factors[term] for term in expected], list(expected.values()))
    no_intercept = fit_design(replace(spec, formula="0 + group + x:group"), frame[["id"]])
    expected = {
        "group[C]": 1.0,
        "group[A:B]": 1.0,
        "x:group[C]": sx,
        "x:group[A:B]": sx,
    }
    factors = no_intercept.attrs["prior_scale_divisors"]
    assert factors.keys() == expected.keys()
    assert_allclose([factors[term] for term in expected], list(expected.values()))


def test_shared_statement_training_sd_uses_distinct_free_entities(formulae):
    source = fc.FCInput(
        {"traits": {"A": ["a"], "B": ["b", "c"]}, "blocks": {"one": ["a", "b"], "two": ["a", "c"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": ["p", "p"], "block_id": ["one", "two"], "response": [[1, 2], [2, 1]]}
            ),
            format="block_long",
        ),
    )
    features = pd.DataFrame({"id": list("abc"), "x": [10.0, 30.0, 50.0]})
    spec = fc.Regression("x", features, id="id")
    state = prepare_regressions(
        fc.PreparedData.from_inputs(source), {("fc", "loading_magnitude"): spec}
    )
    plan = state.parameters.regressions[0]
    assert plan.design.sizes["row"] == 3
    assert_allclose(plan.design.attrs["prior_scale_divisors"]["x"], np.std([10, 30, 50], ddof=0))
    target = plan.targets[0]
    assert_array_equal(target.local_position, [0, 1, 2])
    assert target.unit_indices == (0, 1)
    assert_array_equal(regression_pool_uses(state, plan), [(0, 0, -1), (0, 1, -1)])


@pytest.mark.parametrize(
    "formula, options, error",
    [
        ("True", {}, ValueError),
        ("x - 1", {"include_intercept": 1}, TypeError),
        ("x", {"reference_rows": [1, 0]}, TypeError),
        ("x", {"reference_rows": [False, False]}, ValueError),
        ("x", {"reference_rows": [True]}, ValueError),
        ("0", {}, ValueError),
    ],
)
def test_design_contracts_are_checked_before_freezing(formulae, formula, options, error):
    frame = pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0]})
    with pytest.raises(error):
        fit_design(fc.Regression(formula, frame, id="id"), frame[["id"]], **options)


@pytest.mark.parametrize(
    "problem",
    [
        "empty",
        "columns",
        "missing_id",
        "missing_feature",
        "constant",
        "mixed",
        "float_category",
        "complex",
    ],
)
def test_feature_training_rejects_ambiguous_or_degenerate_values(formulae, problem):
    frame = pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0]})
    keys = frame[["id"]]
    if problem == "empty":
        keys = keys.iloc[:0]
    elif problem == "columns":
        frame.columns = ["id", "id"]
    elif problem == "missing_id":
        frame.loc[0, "id"] = np.nan
    elif problem == "missing_feature":
        frame.loc[0, "x"] = np.nan
    elif problem == "constant":
        frame["x"] = 1.0
    elif problem == "mixed":
        frame["x"] = pd.Series(["A", 1], dtype=object)
    elif problem == "float_category":
        frame["x"] = pd.Categorical([0.1, 0.2])
    else:
        frame["x"] = [1j, 2j]
    with pytest.raises(ValueError):
        fit_design(fc.Regression("x", frame, id="id"), keys)


@pytest.mark.parametrize("kind", ["bool", "int", "str"])
def test_categorical_recipes_keep_declared_order_and_exclude_unobserved_levels(formulae, kind):
    levels = {"bool": [True, False], "int": [2, 1, 3], "str": ["B", "A", "unused"]}[kind]
    frame = pd.DataFrame({"id": [1, 2], "x": pd.Categorical(levels[:2], categories=levels)})
    design = fit_design(fc.Regression("x", frame, id="id"), frame[["id"]])
    assert design.attrs["feature_records"][0]["levels"] == levels[:2]
    assert_allclose(replay_design(design, frame, frame[["id"]]), design.X)


def test_design_requires_training_dataset_and_valid_intercept_spec(interaction_design):
    training, people, keys = interaction_design
    with pytest.raises(TypeError):
        fit_design("age", keys)
    with pytest.raises(TypeError):
        apply_design(training.X, people, np.arange(len(keys)), pd.Index(keys.pid))
    spec = fc.Regression("age - 1", people, id="pid", priors={"Intercept": pm.Normal.dist()})
    design = fit_design(spec, keys, include_intercept=False)
    with pytest.raises(ValueError, match="Intercept prior"):
        coefficient_law(
            spec, design, [CoefficientDefaults("PopulationSpec", "population_mean")], theta=True
        )


def test_absent_optional_formulae_reports_the_install_extra(monkeypatch):
    import sys

    frame = pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0]})
    monkeypatch.setitem(sys.modules, "formulae", None)
    with pytest.raises(ImportError, match=r"pyfcirt\[covariates\]"):
        fit_design(fc.Regression("x", frame, id="id"), frame[["id"]])


def test_finite_raw_features_cannot_produce_an_overflowing_interaction(formulae):
    frame = pd.DataFrame(
        {"id": [1, 2], "x": [-1e110, 1e110], "y": [-1e110, 1e110], "z": [-1e110, 1e110]}
    )
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="nonfinite design"):
        fit_design(fc.Regression("x:y:z", frame, id="id"), frame[["id"]])


@pytest.mark.parametrize("standardize", [False, True])
def test_encoding_replay_preserves_numeric_and_interaction_units(formulae, standardize):
    frame = pd.DataFrame(dict(id=range(5), x=[1, 5, 1, 5, 9], z=[2, 2, 8, 8, 17]))
    design = fit_design(
        fc.Regression("x * z", frame, id="id", standardize_predictors=standardize),
        frame[["id"]],
        reference_rows=[True] * 4 + [False],
    )
    scale = np.array([2, 3]) if standardize else np.ones(2)
    sx, sz = (1, 1) if standardize else (2, 3)
    assert design.attrs["prior_scale_divisors"] == {
        "Intercept": 1,
        "x": sx,
        "z": sz,
        "x:z": sx * sz,
    }
    assert design.term.values.tolist() == ["Intercept", "x", "z", "x:z"]
    new = pd.DataFrame(dict(id=[21, 22], x=[7, 7], z=[-1, 11]))
    for rows, actual in [(frame, design.X), (new, replay_design(design, new, new[["id"]]))]:
        x, z = ((rows[["x", "z"]].to_numpy() - [3, 5]) / scale).T
        assert_allclose(actual, np.column_stack((np.ones(len(rows)), x, z, x * z)))


def test_crossed_replay_preserves_typed_observed_combinations(formulae):
    frame = pd.DataFrame(
        dict(id=range(4), flag=[True, False, True, False], code=pd.Categorical([1, 1, 0, 1]))
    )
    design = fit_design(
        fc.Regression("flag:code", frame, id="id"),
        frame[["id"]],
        include_intercept=False,
        group_columns=("flag", "code"),
        reference_levels={"flag": True, "code": 0},
    )
    levels = design.attrs["group_levels"]
    assert levels == ((True, 0), (True, 1), (False, 1))
    assert all(type(flag) is bool and type(code) is int for flag, code in levels)
    new = frame.iloc[[1, 2, 0]]
    assert_array_equal(replay_design(design, new, new[["id"]]), [[0, 1], [0, 0], [1, 0]])
    with pytest.raises(ValueError, match="Unknown training combinations"):
        replay_design(design, new.assign(flag=False), new[["id"]])
    with pytest.raises(ValueError, match="unknown training categories"):
        replay_design(design, new.assign(flag=1), new[["id"]])


def test_reserved_intercept_feature_never_disappears(formulae):
    model = mixed_model()
    people = pd.DataFrame(dict(person_id=[1, 2], Intercept=[0, 1], x=[2, 3]))
    items = pd.DataFrame(dict(item_id=["a", "b", "c"], Intercept=[3, 5, 9], x=[1, 3, 8]))
    with pytest.raises(ValueError, match="Intercept"):
        model.add_regressions("theta ~ Intercept + x", person_data=people)
    with pytest.raises(ValueError, match="Intercept"):
        model.add_dif_terms("items.intercept", formula="Intercept + x", person_data=people)
    with pytest.raises(ValueError, match="column names|Intercept"):
        model.add_dif_terms("items.intercept", groups="Intercept", person_data=people)
    with pytest.raises(ValueError, match="Intercept"):
        fit_design(fc.Regression("0 + Intercept", items, id="item_id"), items[["item_id"]])
    prior = pm.Normal.dist(1.5, 0.6)
    measurement = fc.Model(item_input(items[["item_id"]].assign(trait="A")))
    measurement.add_regressions(
        "items.intercept ~ 1 + x",
        item_data=items,
        options={
            "items.intercept": {"priors": {"Intercept": prior}, "coefficient_noncentered": True}
        },
    )
    (plan,) = measurement.prepared.parameters.regressions
    assert plan.design.term.values.tolist() == ["Intercept", "x"]
    (role,) = plan.blocks[0].centered_roles
    assert same_prior(plan.priors[role], prior)
    replay = replay_design(plan.design, items, items[["item_id"]])
    assert_array_equal(replay.sel(term="Intercept"), np.ones(3))


@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("standardize", [True, False])
def test_constant_numeric_reference_rejected_despite_roundoff(formulae, center, standardize):
    def fit(values, reference=None):
        data = pd.DataFrame(dict(id=range(len(values)), x=values))
        return fit_design(
            fc.Regression(
                "0 + x", data, id="id", center_predictors=center, standardize_predictors=standardize
            ),
            data[["id"]],
            reference_rows=reference,
        )

    for value in (0.1, 1.0, -0.7, 1e15):
        with pytest.raises(ValueError, match="zero reference variation"):
            fit([value] * 3)
        with pytest.raises(ValueError, match="zero reference variation"):
            fit([value] * 3 + [2], [True, True, True, False])
    design = fit([0.1, 0.1, np.nextafter(0.1, np.inf)])
    for size in (1, 3):
        data = pd.DataFrame(dict(id=range(size), x=0.1))
        assert np.isfinite(replay_design(design, data, data[["id"]])).all()


@pytest.mark.parametrize("law", ["pairwise_l1", "truncated_l1"])
def test_numeric_pairwise_fallback_handles_explicit_options(formulae, law):
    people = pd.DataFrame(dict(person_id=[1, 2], x=[1, 5], site=["A", "B"]))
    model = mixed_model()

    def declare(formula, **options):
        model.add_dif_terms(
            "items.intercept", person_data=people, formula=formula, prior=law, prior_options=options
        )
        return model.prepared.parameters.person_effect_regressions[-1]

    for options in ({}, {"strength_prior": pm.Gamma.dist(2, 1)}):
        plan = declare("x", **options)
        (prior,) = plan.priors.values()
        assert same_prior(prior, pm.Laplace.dist(mu=0, b=0.5))
        assert plan.dif_strength.squared == (not options)
        if options:
            assert same_prior(plan.dif_strength.prior, options["strength_prior"])
    before = model.prepared
    invalid = [{"strength": 2.0}]
    if law == "truncated_l1":
        invalid.extend([{"cutoff": 0.5}, {"base_sd": 0.55}])
    for settings in invalid:
        for formula in ("x", "x + site"):
            with pytest.raises(ValueError, match="Laplace"):
                declare(formula, **settings)
            assert model.prepared is before
    model = mixed_model()
    joint = declare("site", strength=2.0)
    assert joint.dif_strength is None and "group_basis" in joint.design.attrs
    (prior,) = joint.priors.values()
    assert float(prior.owner.op.dist_params(prior.owner)[2].data) == 2.0
