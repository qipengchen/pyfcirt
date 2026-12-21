"""Predictor alignment, anchors, training rank and regression bindings."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

import pyfcirt as fc
from pyfcirt.covariates.design import fit_design
from pyfcirt.covariates.specification import DifDeclaration, DifPairwiseSettings
from pyfcirt.data.prepare import prepare_regressions
from pyfcirt.models.priors import same_prior
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import (
    expand_responses,
    item_design,
    item_input,
    location_input,
    mixed_inputs,
    mixed_model,
    replay_design,
    threshold_input,
)


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_pairwise_dif_keeps_joint_pools_and_replays_category_labels(formulae, cutoff):
    from scipy.linalg import helmert

    from pyfcirt.data.generation import prepare_generation

    source, _ = threshold_input()
    categories = pd.Categorical(["north", "west", "east"], categories=["east", "north", "west"])
    people = pd.DataFrame({"person_id": ["p0", "p1", "p2"], "site": categories})
    responses = pd.concat(
        [source.responses.frame.assign(person_id=person) for person in people.person_id],
        ignore_index=True,
    )
    source = replace(
        source,
        responses=fc.ResponseTable(responses, format="block_long"),
        blocks={"one": {"model": fc.TIRT(loading_anchors={"a": 0.9, "b": 1.1})}, **source.blocks},
    )
    model = fc.Model(source)
    target = ("fc", "thresholds")
    term = fc.Regression("site", people, id="person_id")
    options = DifDeclaration(pairwise=DifPairwiseSettings(strength=1.5, cutoff=cutoff))
    model_runtime(model).update_parameters(
        prepare_regressions,
        [(target, term)],
        person_effects=True,
        dif_options={(target, "site"): options},
    )
    (plan,) = model.prepared.parameters.person_effect_regressions
    (block,) = plan.blocks
    assert plan.residual_sd_block is None
    assert block.prior_shapes["prior_0"] == (4, 2)
    basis = helmert(3).T
    offsets = basis - basis[0]
    assert_allclose(plan.design.X.values, offsets[[1, 2, 0]])
    native = model.build()
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point(random_seed=17)))
    assert pm.draw(native["regression_coefficient"], random_seed=41).shape == (8,)
    new_people = pd.DataFrame({"person_id": ["pX", "pY"], "site": ["east", "west"]})
    schedule = fc.generation_schedule(model, ["pY", "pX"], person_data=new_people)
    replay = prepare_generation(model.prepared, schedule)
    assert_allclose(replay.parameters.person_effect_regressions[0].design.X.values, offsets[[2, 0]])
    assert replay.calibration_identity == model.prepared.calibration_identity

    # A schedule produced when the offsets were centered on the group mean is incompatible.
    old_design = plan.design.assign(X=(("row", "term"), basis[[1, 2, 0]])).assign_attrs(
        group_basis=basis.tolist()
    )
    old_plan = replace(model.prepared.parameters, regressions=(replace(plan, design=old_design),))
    old = replace(model.prepared, parameters=old_plan)
    old_schedule = schedule.assign_attrs(calibration_identity=old.calibration_identity)
    old_schedule[f"{plan.name}_person_predictors"] = (
        ("person", f"{plan.name}_term"),
        basis[[2, 0]],
    )
    with pytest.raises(ValueError, match="different frozen design"):
        prepare_generation(model.prepared, old_schedule)

    reordered = people.copy()
    reordered["site"] = reordered["site"].cat.reorder_categories(["west", "north", "east"])
    incompatible = fc.Model(source)
    model_runtime(incompatible).update_parameters(
        prepare_regressions,
        [(target, replace(term, data=reordered))],
        person_effects=True,
        dif_options={(target, "site"): options},
    )
    assert_array_equal(
        incompatible.prepared.parameters.person_effect_regressions[0].design.term,
        plan.design.term,
    )
    with pytest.raises(ValueError, match="different frozen design"):
        prepare_generation(incompatible.prepared, schedule)

    # A more specific replacement keeps complete events in the original pools.
    tirt = ("fc", "TIRT", "thresholds")
    model_runtime(model).update_parameters(prepare_regressions, [(tirt, term)], person_effects=True)
    retained, replaced = model.prepared.parameters.person_effect_regressions
    (retained_block,) = retained.blocks
    assert retained_block.prior_shapes["prior_0"] == (3, 2)
    assert replaced.design.term.values.tolist() == ["site[north]", "site[west]"]
    assert_allclose(retained.design.X, plan.design.X)


@pytest.mark.parametrize("name", ["True", "False", "None"])
def test_dif_group_names_reject_reserved_identifiers(formulae, name):
    model = fc.Model(item_input(pd.DataFrame({"item_id": ["a"], "trait": ["A"]})))
    people = pd.DataFrame({"person_id": ["p"], "site": ["A"], name: ["B"]})
    for groups in (name, [("site", name)]):
        with pytest.raises(ValueError, match="DIF groups require column names"):
            model.add_dif_terms("items.intercept", person_data=people, groups=groups)


def test_dif_alignment_validates_each_source_once_and_reuses_equal_ids(formulae, monkeypatch):
    from unittest.mock import Mock

    from pyfcirt.data import regressions

    prepared = mixed_model().prepared
    people = pd.DataFrame(dict(person_id=[2, 1], x=[1, 0]))
    other = people.assign(x=[-3, 3])
    validate = Mock(wraps=regressions.identity_index)
    match = Mock(wraps=regressions.match_rows)
    monkeypatch.setattr(regressions, "identity_index", validate)
    monkeypatch.setattr(regressions, "match_rows", match)

    def fit(table):
        return prepare_regressions(
            prepared,
            {
                ("items", "loading_magnitude"): fc.Regression("x", people, id="person_id"),
                ("items", "intercept"): fc.Regression("x", table, id="person_id"),
            },
            person_effects=True,
        ).parameters.regressions

    first, second = fit(people)
    assert validate.call_count == match.call_count == 1
    assert_array_equal(first.design.X, second.design.X)
    first, second = fit(other)
    assert validate.call_count == 3 and match.call_count == 2
    assert_allclose(first.design.X.values[:, 0], [-0.5, 0.5])
    assert_allclose(second.design.X.values[:, 0], [3, -3])
    with pytest.raises(ValueError, match="duplicate IDs"):
        fit(other.assign(person_id=[1, 1]))


def test_tirt_dif_formula_anchors_and_population_registration(formulae):
    traits = [("T1", "T2"), ("T1", "T3"), ("T2", "T3")] * 2
    blocks = [f"B{i + 1}" for i in range(len(traits))]
    design = pd.DataFrame(
        [
            (block, j, f"{block}_{j}", trait, 1 if i < 3 or j == 1 else -1)
            for i, (block, pair) in enumerate(zip(blocks, traits, strict=True))
            for j, trait in enumerate(pair, 1)
        ],
        columns=["block_id", "position", "statement_id", "trait", "keying"],
    )
    people = pd.DataFrame(
        {
            "person_id": np.arange(8),
            "site": ["B"] * 4 + ["A"] * 4,
            "language": ["zh", "en"] * 4,
        }
    )
    responses = pd.DataFrame(
        {
            "person_id": people.person_id.repeat(len(blocks)).to_numpy(),
            "block_id": blocks * len(people),
            "response": [0, 1] * (len(people) * len(blocks) // 2),
        }
    )
    model = (
        fc.Model()
        .add_fc(design, responses, format="block_long", model="TIRT", response_format=None)
        .set_population(group="site", reference_group="A", person_data=people)
        .prepare()
    )
    layouts = model.prepared.parameters.layouts
    groups = list(model.prepared.coords["population_group"])
    assert_array_equal(layouts["population_mean"].fixed[groups.index("A")], np.zeros(3))
    assert_array_equal(layouts["population_sd"].fixed[groups.index("A")], np.ones(3))
    assert np.isnan(layouts["population_sd"].fixed[groups.index("B")]).all()
    assert layouts["trait_correlation"].shape == (2, 3, 3)

    model.add_dif_terms(
        {
            "fc.loading_magnitude": {"anchors": ["B1_1", "B1_2"]},
            "fc.thresholds": {
                "anchors": [("B1", "B1_2", "B1_1")],
                "prior": pm.Laplace.dist(mu=0, b=0.25),
            },
        },
        formula="site * language",
        reference_levels={"language": "en"},
    )
    prepared = model.prepared
    loading, threshold = prepared.parameters.person_effect_regressions
    expected = {"site": ["A", "B"], "language": ["en", "zh"]}
    assert loading.formula == "site * language"
    assert {record.name: list(record.levels) for record in loading.feature_records} == expected
    assert prepared.parameters.dif_anchors["thresholds", "site * language"] == (
        ("B1", "B1_1", "B1_2"),
    )
    assert np.isnan(prepared.parameters.layouts["loading"].fixed).all()
    assert np.isnan(prepared.parameters.layouts["threshold"].fixed).all()
    assert np.count_nonzero(prepared.parameters.person_effect_pools["loading"][0][1] >= 0) == 10
    assert np.count_nonzero(prepared.parameters.person_effect_pools["threshold"][0][1] >= 0) == 5
    for plan, scale in ((loading, 1.0), (threshold, 0.25)):
        block = plan.blocks[0]
        for prior in block.priors.values():
            assert isinstance(prior.owner.op, pm.Laplace.rv_type)
            assert_allclose(prior.owner.op.dist_params(prior.owner)[1].eval(), scale)
    assert loading.dif_strength is not None
    assert threshold.dif_strength is None
    assert "Reference levels: {'site': 'A', 'language': 'en'}" in model.summary()
    assert (
        "DIF anchors (thresholds ~ site * language): (('B1', 'B1_1', 'B1_2'),)" in model.summary()
    )
    native = model.build()
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point(random_seed=43)))
    samples = fc.prior_predictive(model, draws=8, random_seed=53, store=False).prior.dataset
    model.attach_samples(xr.DataTree.from_dict({"posterior": samples}))
    coef_names = list(threshold.design.term.values)
    site = coef_names.index("site[B]")
    interaction = coef_names.index("site[B]:language[zh]")
    coefficients = samples.regression_coefficient.values[..., threshold.coefficient_entries]
    for language in ("en", "zh"):
        table = model.dif_summary(contrasts={"site": ("A", "B")}, at={"language": language})
        assert len(table) == 15 and np.isfinite(table["mean"]).all()
        assert all("B1" not in units for units in table.units)
        sample_difference = coefficients[..., site]
        if language == "zh":
            sample_difference = sample_difference + coefficients[..., interaction]
        actual = table.loc[table.parameter == "threshold", "mean"]
        assert_allclose(actual, sample_difference.mean(axis=(0, 1)))


def test_dif_pairwise_formula_and_invalid_anchors_are_atomic(formulae):
    people = pd.DataFrame({"person_id": [1, 2, 3], "site": ["A", "B", "C"]})
    source = item_input(pd.DataFrame({"item_id": ["a", "b"], "trait": ["T"] * 2}))
    source = expand_responses(source, people.person_id)
    model = fc.Model(source)
    model.add_dif_terms(
        "items.intercept",
        person_data=people,
        formula="site",
        prior="pairwise_l1",
        prior_options={"strength": 2.0},
    )
    prepared = model.prepared
    assert "group_basis" in prepared.parameters.person_effect_regressions[0].design.attrs
    with pytest.raises(ValueError, match="DIF anchors do not match"):
        model.add_dif_terms(
            {"items.intercept": {"anchors": ["unknown"]}}, person_data=people, formula="site"
        )
    assert model.prepared is prepared


def test_dif_rank_check_respects_disjoint_anchors(formulae):
    source = item_input(item_design("ab"))
    people = pd.DataFrame({"person_id": [1, 2], "site": ["A", "B"]})
    source = expand_responses(source, people.person_id)
    model = fc.Model(source)
    for formula, anchor in (("site", "a"), ("1 + site", "b")):
        model.add_dif_terms(
            {"items.intercept": {"anchors": [anchor]}}, person_data=people, formula=formula
        )
    assert model.prepared.parameters.dif_anchors == {
        ("intercept", "site"): ("a",),
        ("intercept", "1 + site"): ("b",),
    }
    prepared = model.prepared
    with pytest.raises(ValueError, match="linearly dependent"):
        model.add_dif_terms("items.intercept", person_data=people, formula="site")
    assert model.prepared is prepared


@pytest.mark.parametrize("row_index", [range(4), [10, 20, 30, 40], [3, 1, 0, 2], [1, 1, 2, 2]])
def test_reversed_pair_ids_preserve_features_and_duplicate_pairs_fail(formulae, row_index):
    source, features = threshold_input()
    features.index = row_index
    spec = fc.Regression("0 + x", features, id=("block", "first", "second"))
    plan = prepare_regressions(
        fc.PreparedData.from_inputs(source), {("fc", "thresholds"): spec}
    ).parameters.regressions[0]
    assert plan.design.key_1.values.tolist() == list("aceg")
    assert_allclose(plan.design.X.values.ravel(), [-2.5, -0.5, 0.5, 2.5])
    duplicate = features.iloc[[0]].rename(columns={"first": "second", "second": "first"})
    with pytest.raises(ValueError, match="duplicate or reversed-pair"):
        prepare_regressions(
            fc.PreparedData.from_inputs(source),
            {("fc", "thresholds"): replace(spec, data=pd.concat([features, duplicate]))},
        )


def test_rank_deficient_design_and_unknown_coefficient_prior_fail_before_graph(formulae):
    source = item_input(item_design("abc"))
    features = pd.DataFrame({"item": list("abc"), "x": [-1.0, 0.0, 1.0], "twice": [-2.0, 0.0, 2.0]})
    state = fc.PreparedData.from_inputs(source)
    with pytest.raises(ValueError, match="linearly dependent"):
        prepare_regressions(
            state, {("items", "intercept"): fc.Regression("x + twice", features, id="item")}
        )
    location, covariates = location_input()
    covariates.loc[:5, "x"] = 0.0
    with pytest.raises(
        ValueError, match="pool 0: regression design columns are linearly dependent"
    ):
        fc.Model(location).add_regressions("items.location ~ x", item_data=covariates)
    with pytest.raises(ValueError, match="unknown design columns"):
        prepare_regressions(
            state,
            {
                ("items", "intercept"): fc.Regression(
                    "x", features, id="item", priors={"typo": pm.Normal.dist(mu=0, sigma=1)}
                )
            },
        )


@pytest.mark.parametrize(
    "target, options, error",
    [
        ("invalid", {}, ValueError),
        (("items", "location"), {}, ValueError),
        (("items", "intercept"), {"id": ("item", "other")}, ValueError),
        ("theta", {"id": ("item", "other")}, ValueError),
        ("theta", {"parameter_residual_sd": 1.0}, ValueError),
        ("theta", {"deviation_noncentered": False}, ValueError),
        (
            ("items", "intercept"),
            {"coefficient_noncentered": True, "priors": {"common": pm.StudentT.dist(nu=5)}},
            NotImplementedError,
        ),
    ],
)
def test_target_specific_regression_contracts_fail_before_build(formulae, target, options, error):
    source = item_input(item_design("abc"))
    features = pd.DataFrame({"item": list("abc"), "other": list("abc"), "x": [-1.0, 0.0, 1.0]})
    spec = fc.Regression("x", features, **({"id": "item"} | options))
    with pytest.raises(error):
        prepare_regressions(fc.PreparedData.from_inputs(source), {target: spec})


def test_threshold_regressions_require_pair_ids_and_normal_ordered_priors(formulae):
    source, features = threshold_input()
    with pytest.raises(ValueError, match="id=.*block"):
        prepare_regressions(
            fc.PreparedData.from_inputs(source),
            {("fc", "thresholds"): fc.Regression("1", features, id=("block", "first"))},
        )
    source = replace(
        source,
        model=fc.GTUM(priors={"thresholds": pm.LogNormal.dist(mu=0, sigma=1)}),
    )
    prepared = prepare_regressions(
        fc.PreparedData.from_inputs(source),
        {("fc", "thresholds"): fc.Regression("1", features, id=("block", "first", "second"))},
    )
    assert all(
        target.conditional["family"] == "Normal"
        for target in prepared.parameters.regressions[0].targets
    )


def test_native_residual_prior_and_shared_item_entities_are_retained(formulae):
    source = item_input(pd.DataFrame({"item_id": ["a", "a", "b"], "trait": ["A", "B", "A"]}))
    prior = pm.Exponential.dist(lam=2)
    spec = fc.Regression(
        "0 + x",
        pd.DataFrame({"id": ["a", "b"], "x": [10.0, 30.0]}),
        id="id",
        parameter_residual_sd=prior,
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.add_regressions({("items", "loading_magnitude"): spec})
    plan = model.prepared.parameters.regressions[0]
    assert plan.design.sizes["row"] == 2 and plan.coefficient_positions.shape == (2, 1)
    assert plan.design.attrs["prior_scale_divisors"] == {"x": 10.0}
    assert "residual_sd" not in plan.design.attrs
    assert plan.residual_sd_block.free_flat.size == 2
    layout = next(layout for layout in plan.blocks if layout.key == "residual_sd")
    assert same_prior(plan.priors[layout.prior_role], prior)


def test_public_threshold_regression_uses_default_ordered_pair_columns(formulae):
    source, features = threshold_input()
    features = features.rename(
        columns={"block": "block_id", "first": "statement_1", "second": "statement_2"}
    )
    state = fc.PreparedData.from_inputs(source)
    string_model = fc.Model(state)
    string_model.add_regressions("fc.thresholds ~ 1", pair_data=features)
    mapping_model = fc.Model(state)
    mapping_model.add_regressions(
        {
            ("fc", "thresholds"): fc.Regression(
                "1", features, id=("block_id", "statement_1", "statement_2")
            )
        }
    )
    assert string_model.idata.identical(mapping_model.idata)


def test_pair_keys_keep_typed_ids_and_reversed_interaction_features(formulae):
    blocks = [1, 2, 3, 4, 5, 6]
    left = [10, 12, 20, 22, 30, 32]
    right = [11, 13, 21, 23, 31, 33]
    design = pd.DataFrame(
        [
            (block, position, statement, trait, 1, 0)
            for block, a, b in zip(blocks, left, right, strict=True)
            for position, statement, trait in [(1, a, "A"), (2, b, "B")]
        ],
        columns=["block_id", "position", "statement_id", "trait", "keying", "location_side"],
    )
    source = fc.FCInput(
        design,
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p"] * 6, "block_id": blocks, "response": [0] * 6}),
            format="block_long",
        ),
        model=fc.GTUM(),
        response_format=None,
        scale=fc.CategoryScale((0, 1)),
    )
    features = pd.DataFrame(
        {
            "block": blocks,
            "left": right,
            "right": left,
            "x": [-2.0, 0.0, 2.0, -1.0, 1.0, 3.0],
            "group": pd.Categorical(["a"] * 3 + ["b"] * 3),
        }
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.add_regressions(
        "fc.thresholds ~ x * group",
        pair_data=features,
        id_columns={"pair": ("block", "left", "right")},
    )
    plan = model.prepared.parameters.regressions[0]
    assert plan.design.key_0.values.tolist() == blocks
    assert [type(v) for v in plan.design.key_0.values] == [int, int] * 3
    assert plan.design.key_1.values.tolist() == left
    assert plan.design.key_2.values.tolist() == right
    assert_allclose(plan.design.X.sel(term="x"), features.x - features.x.mean())
    assert_allclose(
        plan.design.X.sel(term="x:group[b]"),
        (features.x - features.x.mean()) * (features.group == "b"),
    )


def test_all_feature_tables_align_by_typed_entity_identity(formulae):
    source, pairs = threshold_input()
    items = item_input(pd.DataFrame(dict(item_id=[101, 102, 103], trait=["A"] * 3)))
    people = pd.DataFrame(dict(person_id=[7, 8, 9], age=[31, 28, 72]))
    statements = pd.DataFrame(dict(statement_id=list("abcdefgh"), s=[1, 4, 2, 8, 5, 7, 9, 6]))
    item_data = pd.DataFrame(dict(item_id=[101, 102, 103], i=[8, 2, 4]))
    channels = []
    for channel in (replace(source, blocks={}), items):
        frame = pd.concat([channel.responses.frame.assign(person_id=p) for p in people.person_id])
        channels.append(
            replace(
                channel, responses=replace(channel.responses, frame=frame.reset_index(drop=True))
            )
        )
    model = fc.Model(tuple(channels))
    model.add_regressions(
        "theta ~ age\nfc.loading_magnitude ~ s\nitems.intercept ~ i\nfc.thresholds ~ x",
        person_data=people.iloc[::-1],
        statement_data=statements.iloc[::-1],
        item_data=item_data.iloc[::-1],
        pair_data=pairs.iloc[::-1],
        id_columns={"pair": ("block", "first", "second")},
    )
    tables = {"age": people, "s": statements, "i": item_data, "x": pairs}
    assert len(model.prepared.parameters.regressions) == len(tables)
    for plan in model.prepared.parameters.regressions:
        design = plan.design
        name = design.attrs["formula"]
        table = tables[name]

        def key(values):
            if len(values) == 3:
                return values[0], frozenset(values[1:])
            return type(values[0]), values[0]

        expected = {key(row[:-1]): row[-1] for row in table.itertuples(index=False, name=None)}
        keys = [design[f"key_{i}"].values for i in range(len(table.columns) - 1)]
        aligned = [expected[key(row)] for row in zip(*keys, strict=True)]
        assert_allclose(design.X.sel(term=name), aligned - np.mean(aligned))


def test_person_predictors_align_by_typed_id_and_center_from_training_data():
    people = pd.DataFrame({"person_id": [2, 1], "age": [30.0, 10.0]})
    model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs()[1]))
    model.add_regressions({"theta": fc.Regression("age", people, id="person_id")})
    design = model.prepared.parameters.regressions[0].design
    np.testing.assert_allclose(design.X.values.ravel(), [-10.0, 10.0])
    assert design.attrs["feature_records"][0]["center"] == 20.0
    assert design.attrs["feature_records"][0]["scale"] == 1.0
    assert not hasattr(model.prepared.cohort, "predictors")
    people.loc[:, "age"] = 999
    np.testing.assert_allclose(design.X.values.ravel(), [-10.0, 10.0])


@pytest.mark.parametrize("formula", ["age ** 2", "log(age)", "age - age", "person_id"])
def test_unsupported_regression_formulas_fail_at_preparation(formula):
    with pytest.raises(ValueError):
        model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs()[1]))
        model.add_regressions(
            {
                "theta": fc.Regression(
                    formula,
                    pd.DataFrame({"person_id": [1, 2], "age": [10.0, 30.0]}),
                    id="person_id",
                )
            }
        )


def test_missing_person_covariates_are_not_imputed():
    with pytest.raises(ValueError, match="missing"):
        model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs()[1]))
        model.add_regressions(
            {
                "theta": fc.Regression(
                    "age", pd.DataFrame({"person_id": [1], "age": [10.0]}), id="person_id"
                )
            }
        )


def test_frozen_person_recipe_reuses_training_scale_and_rejects_new_levels():
    training = pd.DataFrame(
        {"person_id": [1, 2, 3, 4], "age": [10.0, 20.0, 30.0, 40.0], "school": ["A", "B", "A", "B"]}
    )
    design = fit_design(
        fc.Regression("age + school", training, id="person_id", standardize_predictors=True),
        training[["person_id"]],
        include_intercept=False,
    )
    new = pd.DataFrame({"person_id": [9], "age": [50.0], "school": ["A"]})
    result = replay_design(design, new, new[["person_id"]])
    np.testing.assert_allclose(result, [[25.0 / np.sqrt(125.0), 0.0]])
    assert result.term.values.tolist() == design.term.values.tolist()
    new.loc[0, "school"] = "unknown"
    with pytest.raises(ValueError, match="unknown"):
        replay_design(design, new, new[["person_id"]])


@pytest.mark.parametrize("case", ["no_regression", "item_only", "group_predictor"])
def test_group_regression_requires_theta_without_repeating_group_indicators(case):
    people = pd.DataFrame(
        {"person_id": range(4), "school": ["A", "A", "B", "B"], "x": [0.0, 1.0, 2.0, 3.0]}
    )
    data = fc.ItemInput(
        {"traits": {"T": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": range(4), "item_id": ["a"] * 4, "response": [0, 1, 0, 1]}),
            format="item_long",
        ),
    )
    state = fc.PreparedData.from_inputs(
        data,
        person_data=people,
        population=fc.PopulationSpec(group="school", regression_by_group=True),
    )
    regressions = None
    if case == "item_only":
        regressions = {
            ("items", "intercept"): fc.Regression("1", pd.DataFrame({"id": ["a", "b"]}), id="id")
        }
    elif case == "group_predictor":
        regressions = {"theta": fc.Regression("x + school", people, id="person_id")}
    model = fc.Model(state)
    if case == "group_predictor":
        with pytest.raises(ValueError, match="repeat.*group"):
            model.add_regressions(regressions)
    else:
        if regressions is not None:
            model.add_regressions(regressions)
        with pytest.raises(ValueError, match="requires a theta"):
            model.build()
        # A later theta declaration completes the same prepared population.
        model.add_regressions({"theta": fc.Regression("x", people, id="person_id")})
        assert "regression_coefficient" in model.build()
