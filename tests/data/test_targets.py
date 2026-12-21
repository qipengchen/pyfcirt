"""Target eligibility, active pools and partial prior replacement."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

import pyfcirt as fc
from pyfcirt.covariates.model import build_regressions
from pyfcirt.data.prepare import prepare_regressions
from pyfcirt.models.priors import same_prior
from tests.factories.inputs import (
    expand_responses,
    item_design,
    item_input,
    location_input,
    mixed_inputs,
    mixed_model,
    threshold_input,
)
from tests.factories.regressions import normal_arguments, regression_pool_uses
from tests.factories.samples import supplied_posterior


@pytest.mark.parametrize(
    ("model", "target"),
    [
        (fc.GPCM(), "category_intercept"),
        (fc.GGUM(), "threshold"),
        (fc.DichotomousIRT(kind="3PL"), "lower_asymptote"),
        (fc.DichotomousIRT(kind="1PL"), "loading_magnitude"),
    ],
)
def test_model_declarations_keep_unavailable_regression_targets_rejected(
    model, target, graph_builds
):
    source = item_input(
        pd.DataFrame(dict(item_id=list("abc"), trait=["A"] * 3, location_side=[1] * 3)),
        model=model,
        categories=(0, 1) if isinstance(model, fc.DichotomousIRT) else (0, 1, 2),
    )
    analysis = fc.Model(fc.PreparedData.from_inputs(source))
    prepared = analysis.prepared
    with pytest.raises(ValueError):
        analysis.add_regressions(
            f"items.{target} ~ 1", item_data=pd.DataFrame({"item_id": list("abc")})
        )
    assert analysis.prepared is prepared and not graph_builds.called


def test_scaled_statement_effect_keeps_its_original_regression_exclusion(graph_builds):
    source = replace(mixed_inputs()[0], model=fc.TIRT())
    analysis = fc.Model(fc.PreparedData.from_inputs(source))
    prepared = analysis.prepared
    features = pd.DataFrame({"statement_id": prepared.design.statement_labels})
    with pytest.raises(ValueError, match="Unsupported parameter target"):
        analysis.add_regressions("fc.statement_effect ~ 1", statement_data=features)
    assert analysis.prepared is prepared and not graph_builds.called


def test_item_trait_pools_exclude_fixed_and_inactive_slots(formulae):
    source = item_input(
        pd.DataFrame(
            {
                "item_id": ["pair", "pair", "7", "third"],
                "trait": ["A", "B", "A", "B"],
                "fix_loading": [1.0, np.nan, np.nan, np.nan],
            }
        )
    )
    spec = fc.Regression("1", pd.DataFrame({"item": ["third", "7", "pair"]}), id="item")
    prepared = prepare_regressions(
        fc.PreparedData.from_inputs(source), {("items", "loading_magnitude"): spec}
    )
    plan = prepared.parameters.regressions[0]
    target = plan.targets[0]
    assert plan.design.key_0.values.tolist() == ["pair", "7", "third"]
    assert_array_equal(target.local_position, [1, 2, 5])
    assert_array_equal(target.row_index, [0, 1, 2])
    assert_array_equal(target.pool_index, [0, 1, 0])
    assert plan.coefficient_positions.shape == (2, 1)
    assert target.noncentered is True
    assert not target.pool_index.flags.writeable
    (layout,) = prepared.parameters.blocks_by_kind["loading"]
    assert_array_equal(np.flatnonzero(layout.entry_index.ravel() < 0), [3, 4])
    canonical = prepared.parameters.layouts["loading"]
    assert canonical.shape == (4,)
    assert_array_equal(canonical.fixed_flat, [0])
    assert_array_equal(canonical.fixed_value, [1])
    assert_array_equal(layout.entry_index, [[0, 1], [2, -1], [-1, 3]])
    residual = next(layout for layout in plan.blocks if layout.key == "residual_sd")
    assert same_prior(plan.priors[residual.prior_role], pm.HalfNormal.dist(sigma=0.2))
    assert residual.prior_role_index is None

    bindings, _ = build_regressions(
        (plan,),
        {
            "regression_coefficient": pt.as_tensor_variable([0.25, 0.75]),
            "regression_sd": pt.as_tensor_variable([0.5, 1.5]),
        },
    )
    binding = bindings[target.binding_id, target.prior_role]
    mean, scale = pytensor.function([], [binding.mean, binding.scale], mode="JAX")()
    assert_allclose(mean, [0.25, 0.75, 0.25])
    assert_allclose(scale, [0.5, 1.5, 0.5])


@pytest.mark.parametrize("all_tirt_anchored", [False, True])
def test_dif_partial_replacement_removes_only_replaced_anchors(formulae, all_tirt_anchored):
    source, _ = threshold_input()
    people = pd.DataFrame({"person_id": ["A", "B"], "site": ["A", "B"]})
    responses = pd.concat(
        [source.responses.frame.assign(person_id=person) for person in people.person_id],
        ignore_index=True,
    )
    source = replace(
        source,
        model=fc.TIRT(residuals="fixed", loading_anchors={"a": 0.9, "b": 1.1}),
        blocks={"three": {"model": fc.GTUM()}, "other": source.blocks["other"]},
        responses=replace(source.responses, frame=responses),
    )
    model = fc.Model(source)
    tirt = (("one", "a", "b"), ("two", "c", "d")) if all_tirt_anchored else (("one", "a", "b"),)
    gtum = ("three", "e", "f")
    model.add_dif_terms(
        {"fc.thresholds": {"anchors": [*tirt, gtum]}}, person_data=people, formula="site"
    )
    before = model.prepared
    model.add_dif_terms("fc.GTUM.thresholds", person_data=people, formula="site")
    assert set(before.parameters.dif_anchors["thresholds", "site"]) == {*tirt, gtum}
    assert model.prepared.parameters.dif_anchors == {("thresholds", "site"): tirt}
    assert f"DIF anchors (thresholds ~ site): {tirt!r}" in model.summary()


def test_dif_default_contrasts_respect_each_targets_fitted_levels(formulae):
    source = item_input(item_design("ab"))
    people = pd.DataFrame({"person_id": list("abcdef"), "site": list("AABBCC")})
    source = expand_responses(source, people.person_id)
    model = fc.Model(source)
    model.add_dif_terms("items.loading_magnitude", person_data=people, groups="site")
    model.add_dif_terms("items.intercept", person_data=people.replace({"C": "B"}), groups="site")
    prior = fc.prior_predictive(model, draws=3, random_seed=19, store=False)
    model.attach_samples(xr.DataTree.from_dict({"posterior": prior.prior.dataset}))

    result = model.dif_summary()
    assert len(result) == 8
    assert set(
        result[["parameter", "reference", "compared"]].itertuples(index=False, name=None)
    ) == {
        ("loading", "A", "B"),
        ("loading", "A", "C"),
        ("loading", "B", "C"),
        ("item_intercept", "A", "B"),
    }
    explicit = model.dif_summary({"site": ("A", "B")})
    common = result.loc[(result.reference == "A") & (result.compared == "B")]
    pd.testing.assert_frame_equal(explicit, common.reset_index(drop=True))


def test_available_covariate_targets_follow_mixed_design_and_fixed_roles(formulae):
    source, _ = threshold_input()
    source = replace(
        source,
        model=fc.TIRT(residuals="fixed", loading_anchors={"a": 0.9, "b": 1.1}),
        blocks={"three": {"model": fc.GTUM()}, "other": source.blocks["other"]},
    )
    item = item_input(
        item_design("ab"),
        model=fc.DichotomousIRT(kind="1PL"),
    )
    model = fc.Model().prepare((source, item))
    before = model.prepared
    targets = model.available_covariate_targets()
    assert model.prepared is before
    assert set(model.available_covariate_targets(level="person").target) == {"theta"}
    assert set(model.available_covariate_targets(level="item").target) == {"items.intercept"}
    assert "fc.residual_variance" not in set(targets.target)
    assert model.available_covariate_targets(level="person", kind="dif").empty
    with pytest.raises(ValueError, match="level must be"):
        model.available_covariate_targets(level="threshold")
    with pytest.raises(ValueError, match="kind must be"):
        model.available_covariate_targets(kind="unknown")

    statement = model.available_covariate_targets(level="statement", kind="regression")
    target = ("fc", "GTUM", "loading_magnitude")
    gtum = statement.loc[statement.target.map(lambda value: value == target)].iloc[0]
    assert gtum.predictor_level == "statement"
    features = pd.DataFrame({"statement_id": list("abcdefgh"), "length": np.arange(8)})
    model.add_regressions({gtum.target: fc.Regression("length", features, id="statement_id")})
    (plan,) = model.prepared.parameters.regressions
    assert {
        model.prepared.design.unit_models[unit]
        for bound in plan.targets
        for unit in bound.unit_indices
    } == {"GTUM"}

    pairs = model.available_covariate_targets(level="pair", kind="dif")
    assert set(pairs.target) == {"fc.TIRT.thresholds", "fc.GTUM.thresholds"}
    assert set(pairs.predictor_level) == {"person"}


def test_model_qualified_priors_share_one_formula_and_preserve_other_models(formulae):
    source, _ = threshold_input()
    tirt = fc.TIRT(loading_anchors={"a": 0.9, "b": 1.1})
    source = replace(
        source,
        model=tirt,
        blocks={"three": {"model": fc.GTUM()}, "other": source.blocks["other"]},
    )
    model = fc.Model(source)
    features = pd.DataFrame({"statement_id": list("abcdefgh"), "length": np.arange(8)})
    common = pm.Normal.dist(mu=0.5, sigma=0.3)
    tirt_slope = pm.Normal.dist(mu=0.2, sigma=0.1)
    gtum_slope = pm.Normal.dist(mu=-0.2, sigma=0.4)
    formula = "fc.loading_magnitude ~ length"
    options = {
        "fc.loading_magnitude": {"priors": {"Intercept": common, "length": common}},
        "fc.TIRT.loading_magnitude": {"priors": {"length": tirt_slope}},
        "fc.GTUM.loading_magnitude": {"priors": {"common": gtum_slope}},
    }
    model.add_regressions(formula, statement_data=features, options=options)
    before = model.prepared
    initial = fc.PreparedData.from_inputs(
        source, regressions=formula, statement_data=features, regression_options=options
    )
    (initial_plan,) = initial.parameters.regressions
    (plan,) = before.parameters.regressions
    for role, prior in plan.priors.items():
        assert same_prior(initial_plan.priors[role], prior)
    assert plan.design.term.values.tolist() == ["Intercept", "length"]
    for target in plan.targets:
        (family,) = set(before.design.unit_models[list(target.unit_indices)])
        expected = tirt_slope if family == "TIRT" else gtum_slope
        for pool in np.unique(target.pool_index):
            roles = plan.blocks[0].prior_role_index[plan.coefficient_positions[pool]]
            assert same_prior(plan.priors[roles[0]], common)
            assert same_prior(plan.priors[roles[1]], expected)
    loading = before.parameters.layouts["loading"]
    assert_allclose(loading.fixed_value, [0.9, 1.1])
    native = model.build()
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point(random_seed=45)))
    with pytest.raises(ValueError, match="No applicable free parameter targets"):
        model.add_regressions(
            "fc.loading_magnitude ~ length",
            statement_data=features,
            options={"fc.TIRTRank.loading_magnitude": {"priors": {"length": tirt_slope}}},
        )
    assert model.prepared is before and model.build() is native

    ordinary = pm.LogNormal.dist(mu=0.4, sigma=0.25)
    model.set_priors({"fc.TIRT.loading_magnitude": ordinary})
    (after,) = model.prepared.parameters.regressions
    assert after.design.attrs["encoder"] is plan.design.attrs["encoder"]
    assert {unit for target in after.targets for unit in target.unit_indices} == {2, 3}
    tirt_binding = next(
        block for block in model.prepared.parameters.blocks_by_kind["loading"] if block.priors
    )
    assert same_prior(tirt_binding.priors["loading_magnitude"], ordinary)
    np.testing.assert_array_equal(model.prepared.coords["loading_id"], before.coords["loading_id"])


def test_mixed_model_prior_replacement_compacts_middle_pool_and_preserves_labels(formulae):
    source, features = threshold_input()
    source = replace(
        source,
        blocks={
            "two": {"model": fc.TIRT(loading_anchors={"c": 0.9, "d": 1.1})},
            "three": source.blocks["three"],
        },
    )
    model = fc.Model(source)
    means = np.array([0.1, 0.4, 0.7])
    scales = np.array([0.2, 0.3, 0.5])
    model.add_regressions(
        "fc.thresholds ~ 1",
        pair_data=features,
        id_columns={"pair": ("block", "first", "second")},
        options={
            "fc.thresholds": {
                "priors": {"Intercept": pm.Normal.dist(mu=means, sigma=scales)},
                "parameter_residual_sd": pm.HalfNormal.dist(sigma=scales),
            }
        },
    )
    original = model.prepared
    (before,) = original.parameters.regressions
    assert [target.pool_index.item() for target in before.targets] == [0, 1, 2, 0]

    replacement = pm.Normal.dist(mu=-0.3, sigma=0.8)
    model.set_priors({"fc.TIRT.thresholds": replacement})
    prepared = model.prepared
    (after,) = prepared.parameters.regressions
    assert after.name == before.name
    assert after.design.attrs["encoder"] is before.design.attrs["encoder"]
    xr.testing.assert_identical(after.design.X, before.design.X)
    assert [target.pool_index.item() for target in after.targets] == [0, 1, 0]
    assert [target.pool_index.item() for target in before.targets] == [0, 1, 2, 0]
    assert_array_equal(regression_pool_uses(prepared, after), [(0, 0, -1), (0, 3, -1), (1, 2, -1)])
    remaining = [0, 2]
    for previous, current in zip(before.blocks, after.blocks, strict=True):
        dim = f"{current.kind}_id"
        assert current.binding_id == previous.binding_id
        assert_array_equal(
            prepared.coords[dim][current.entry_index],
            original.coords[dim][previous.entry_index[remaining]],
        )
    coefficient, residual = after.blocks
    values = np.array([0.3, 0.6])
    intercept_prior = after.priors[coefficient.prior_role_index[0]]
    scale_prior = after.priors[residual.prior_role]
    assert_allclose(
        pm.logp(intercept_prior, values).eval(),
        stats.norm.logpdf(values, loc=means[remaining], scale=scales[remaining]),
    )
    assert_allclose(
        pm.logp(scale_prior, values).eval(), stats.halfnorm.logpdf(values, scale=scales[remaining])
    )
    (removed_target,) = (target for target in before.targets if target.unit_indices == (1,))
    restored = next(
        block
        for block in prepared.parameters.blocks_by_kind["threshold"]
        if block.binding_id == removed_target.binding_id
    )
    assert same_prior(restored.priors["thresholds"], replacement)

    graph = model.build()
    assert np.isfinite(graph.compile_logp(mode="JAX")(graph.initial_point(random_seed=45)))
    anchors = model.coef(blocks=["two"], var_names=["loading"], kind="stats")
    assert anchors.attrs["model_response_format"] == "TIRT"
    assert anchors.index.get_level_values("statement").tolist() == ["c", "d"]
    assert_allclose(anchors["mean"], [0.9, 1.1])
    assert anchors[["sd", "hdi95_lb", "hdi95_ub"]].isna().all().all()
    dim = "regression_coefficient_id"
    ids = prepared.coords[dim]
    posterior_values = xr.Dataset({"regression_coefficient": (dim, values)}, coords={dim: ids})
    supplied_posterior(model, posterior_values, inference_method="mcmc", draws=range(8))
    for entry, expected in zip(ids, values, strict=True):
        summary = model.coef(
            component="regression",
            var_names=["regression_coefficient"],
            coords={dim: [entry]},
            kind="stats",
        )
        assert summary.attrs["model"] == "GTUM"
        assert summary.attrs["target"] == "threshold"
        assert summary.index.tolist() == ["Intercept"]
        assert_allclose(summary["mean"], [expected])


def test_equal_model_qualified_array_priors_bind_their_own_pools(formulae):
    source, features = threshold_input()
    source = replace(
        source,
        model=fc.TIRT(loading_anchors={"a": 1, "b": 1}),
        blocks={
            "two": {"scale": fc.CategoryScale((0, 1, 2))},
            "three": {"model": fc.GTUM(), "scale": fc.CategoryScale((0, 1, 2))},
            "other": {"model": fc.GTUM()},
        },
    )
    model = fc.Model(source)
    options = {
        f"fc.{family}.thresholds": {
            "priors": {"Intercept": pm.Normal.dist(mu=[0.1, 0.2], sigma=0.4)}
        }
        for family in ("TIRT", "GTUM")
    }
    pairing = {"pair": ("block", "first", "second")}
    model.add_regressions(
        "fc.thresholds ~ 1", pair_data=features, id_columns=pairing, options=options
    )
    (plan,) = model.prepared.parameters.regressions
    roles = plan.blocks[0].prior_role_index.reshape(plan.coefficient_positions.shape)
    assert roles.shape == (4, 1)
    assert roles[0, 0] == roles[1, 0] and roles[2, 0] == roles[3, 0]
    assert roles[0, 0] != roles[2, 0]
    for role in (roles[0, 0], roles[2, 0]):
        assert_array_equal(normal_arguments(plan.priors[role])[0].eval(), [0.1, 0.2])

    before = model.prepared
    with pytest.raises(TypeError, match="unnamed native"):
        model.add_regressions(
            "fc.thresholds ~ 1",
            pair_data=features,
            id_columns=pairing,
            options={"fc.TIRT.thresholds": {"priors": {"Intercept": pt.dscalar()}}},
        )
    assert model.prepared is before


def test_thresholds_pool_across_blocks_but_keep_count_and_prior_distinct(formulae):
    source, features = threshold_input()
    spec = fc.Regression("1", features, id=("block", "first", "second"))
    state = prepare_regressions(fc.PreparedData.from_inputs(source), {("fc", "thresholds"): spec})
    plan = state.parameters.regressions[0]
    assert [target.pool_index.item() for target in plan.targets] == [0, 0, 1, 2]
    assert [target.row_index.shape for target in plan.targets] == [(1,)] * 4
    assert [target.noncentered for target in plan.targets] == [True, True, False, False]
    for index, target in enumerate(plan.targets):
        assert_array_equal(target.local_position, [0])
        assert target.unit_indices == (index,)
        assert not target.local_position.flags.writeable
    assert_array_equal(
        regression_pool_uses(state, plan), [(0, 0, -1), (0, 1, -1), (1, 2, -1), (2, 3, -1)]
    )
    coefficients = plan.blocks[0]
    priors = [plan.priors[role] for role in coefficients.prior_role_index]
    assert [normal_arguments(prior)[0].eval() for prior in priors] == [0, 0, 0]
    assert [normal_arguments(prior)[1].eval() for prior in priors] == [1, 1, 1]
    residual = next(layout for layout in plan.blocks if layout.key == "residual_sd")
    assert same_prior(plan.priors[residual.prior_role], pm.HalfNormal.dist(sigma=1.0))
    assert residual.prior_role_index is None
    slopes = prepare_regressions(
        fc.PreparedData.from_inputs(source),
        {("fc", "thresholds"): replace(spec, formula="0 + x")},
    ).parameters.regressions[0]
    for role in slopes.blocks[0].prior_role_index:
        prior = slopes.priors[role]
        assert same_prior(prior, pm.Normal.dist(mu=0, sigma=1 / np.std(features.x, ddof=0)))


@pytest.mark.parametrize("prior", [pm.StudentT.dist(nu=5), pm.Normal.dist(tau=1)])
def test_item_regression_replaces_arbitrary_ordinary_native_law(formulae, prior):
    source = item_input(
        item_design("abc"),
        model=fc.DichotomousIRT(priors={"intercept": prior}),
    )
    spec = fc.Regression("1", pd.DataFrame({"item": list("abc")}), id="item")
    plan = prepare_regressions(
        fc.PreparedData.from_inputs(source), {("items", "intercept"): spec}
    ).parameters.regressions[0]
    assert plan.targets[0].conditional["family"] == "Normal"
    assert same_prior(plan.priors[plan.blocks[0].prior_role], pm.Normal.dist(mu=0.0, sigma=1.0))


def test_intercept_pools_keep_rank_and_graded_prior_roles_separate(formulae):
    source = mixed_inputs()[0]
    answers = source.responses.frame.copy(deep=True)
    pair = answers.block_id.eq("pair")
    answers.loc[pair, "response"] = [1, 0]
    source = replace(
        source,
        responses=fc.ResponseTable(answers, format="block_long"),
        blocks={
            **source.blocks,
            "pair": {"response_format": None, "scale": fc.CategoryScale((0, 1))},
        },
    )
    spec = fc.Regression("1", pd.DataFrame({"id": list("abcdefghi")}), id="id")
    prepared = prepare_regressions(fc.PreparedData.from_inputs(source), {("fc", "intercept"): spec})
    assert prepared.parameters.regressions[0].coefficient_positions.shape == (2, 1)
    (intercept,) = prepared.parameters.blocks_by_kind["statement_intercept"]
    assert intercept.prior_role_index is not None
    plan = prepared.parameters.regressions[0]
    roles = plan.blocks[0].prior_role_index[plan.coefficient_positions[:, 0]]
    assert all(same_prior(plan.priors[role], pm.Normal.dist(mu=0.0, sigma=1.0)) for role in roles)


@pytest.mark.parametrize("ordinary_last", [False, True])
@pytest.mark.parametrize("fixed_scale", [False, True])
def test_native_prior_and_regression_latest_call_wins_for_one_location_side(
    formulae, ordinary_last, fixed_scale
):
    source, features = location_input()
    model = fc.Model(fc.PreparedData.from_inputs(source))
    native = pm.StudentT.dist(nu=5, mu=3, sigma=0.7)
    if not ordinary_last:
        with pytest.warns(fc.IdentificationWarning):
            model.set_priors({"items.location_positive": native})
    means = np.array([0.1, 0.2, 0.3])
    settings = {"priors": {"x": pm.Normal.dist(mu=means, sigma=0.4)}}
    if fixed_scale:
        settings["parameter_residual_sd"] = 0.4
    model.add_regressions(
        "items.location ~ x * group", item_data=features, options={"items.location": settings}
    )
    original = model.prepared
    frozen = original.parameters.regressions[0]
    encoder = frozen.design.copy(deep=False)
    if ordinary_last:
        with pytest.warns(fc.IdentificationWarning):
            model.set_priors({"items.location_positive": native})
    plans = model.prepared.parameters.regressions
    roles = {target.prior_role for plan in plans for target in plan.targets}
    assert roles == (
        {"location_negative", "location_free"}
        if ordinary_last
        else {"location_positive", "location_negative", "location_free"}
    )
    active = plans[0]
    canonical = model.prepared.parameters.layouts["regression_sd"]
    earlier = original.parameters.layouts["regression_sd"]
    assert_array_equal(canonical.entry_data.domain, ["positive"] * len(active.targets))
    assert_array_equal(earlier.entry_data.domain, ["positive"] * 3)
    assert canonical.fixed_source.tolist() == (
        ["fixed"] * len(active.targets) if fixed_scale else []
    )
    if fixed_scale:
        assert_array_equal(canonical.fixed_value, np.full(len(active.targets), 0.4))
        assert earlier.fixed_source.tolist() == ["fixed"] * 3
    xr.testing.assert_identical(model.prepared.observed_data, original.observed_data)
    xr.testing.assert_identical(
        model.prepared.parameters.uses.isel(
            parameter_use=~model.prepared.parameters.uses.kind.isin(
                ["regression_coefficient", "regression_sd"]
            )
        ),
        original.parameters.uses.isel(
            parameter_use=~original.parameters.uses.kind.isin(
                ["regression_coefficient", "regression_sd"]
            )
        ),
    )
    assert active.name == "r0"
    assert active.design.X.identical(encoder.X)
    assert active.design.attrs["encoder"] is encoder.attrs["encoder"]
    assert active.design.attrs["feature_records"] == encoder.attrs["feature_records"]
    assert active.design.sizes["row"] == encoder.sizes["row"]
    assert active.coefficient_positions.shape[0] == (2 if ordinary_last else 3)
    retained = slice(1, None) if ordinary_last else slice(None)
    for previous, current in zip(frozen.blocks, active.blocks, strict=True):
        key = f"{previous.kind}_id"
        assert current.binding_id == previous.binding_id
        assert_array_equal(
            model.prepared.coords[key][current.entry_index],
            original.coords[key][previous.entry_index[retained]],
        )
    x_position = list(active.design.term.values).index("x")
    prior = active.priors[active.blocks[0].prior_role_index[x_position]]
    selected_means = means[retained]
    expected = -0.5 * (selected_means / 0.4) ** 2 - np.log(0.4 * np.sqrt(2 * np.pi))
    assert_allclose(pm.logp(prior, np.zeros(len(expected))).eval(), expected)
    start = 6 if ordinary_last else 0
    expected_uses = []
    for pool, target in enumerate(active.targets):
        units = np.arange(start + 6 * pool, start + 6 * (pool + 1))
        assert_array_equal(target.local_position, units)
        assert target.unit_indices == tuple(units)
        expected_uses.extend((pool, unit, 0) for unit in units)
    assert_array_equal(regression_pool_uses(model.prepared, active), expected_uses)
    # A successful partial update does not remap any older immutable prepared view.
    assert_array_equal(regression_pool_uses(original, frozen)[-6:, 0], np.full(6, 2))
    if ordinary_last:
        (location,) = model.prepared.parameters.blocks_by_kind["location"]
        assert same_prior(location.priors["location_positive"], native)
        assert set(active.priors) == {
            role for block in active.blocks for role in block.prior_shapes
        }
        assert all(block.priors is active.priors for block in active.blocks)
    graph = model.build()
    assert len([name for name in graph.named_vars if name == "location"]) == 1
    assert np.isfinite(graph.compile_logp(mode="JAX")(graph.initial_point(random_seed=51)))


@pytest.mark.parametrize(("index", "side"), [(0, "positive"), (1, "negative")])
def test_partial_prior_replacement_keeps_equal_coefficient_and_scale_templates_distinct(
    formulae, index, side
):
    source, features = location_input()
    sigma = np.array([0.3, 0.4, 0.5])
    prior = pm.HalfNormal.dist(sigma=sigma)
    model = fc.Model(source)
    model.add_regressions(
        "items.location ~ residual_sd",
        item_data=features.rename(columns={"x": "residual_sd"}),
        options={
            "items.location": {"priors": {"residual_sd": prior}, "parameter_residual_sd": prior}
        },
    )
    previous = model.prepared.parameters.regressions[0]
    model.set_priors({f"items.location_{side}": pm.HalfNormal.dist(sigma=0.9)})
    active = model.prepared.parameters.regressions[0]
    assert previous.coefficient_positions.shape[0] == 3
    assert active.coefficient_positions.shape[0] == 2
    assert not any(
        name.endswith("_entry_ids")
        for dataset in model.prepared.result_metadata.values()
        for name in dataset.variables
    )
    coefficient, scale = active.blocks
    term = list(active.design.term.values).index("residual_sd")
    coefficient_role = coefficient.prior_role_index[term]
    assert coefficient_role != scale.prior_role
    values = np.full(2, 0.4)
    selected = np.delete(sigma, index)
    expected = np.log(np.sqrt(2 / np.pi) / selected) - (values / selected) ** 2 / 2
    for role in (coefficient_role, scale.prior_role):
        assert_allclose(pm.logp(active.priors[role], values).eval(), expected)
    assert previous.design.attrs["encoder"] is active.design.attrs["encoder"]


@pytest.mark.parametrize("generic_last", [False, True])
def test_location_multiline_order_and_partial_replacement_keep_sparse_monotonic_ids(
    formulae, generic_last
):
    source, features = location_input()
    model = fc.Model(fc.PreparedData.from_inputs(source))
    lines = ["items.location ~ x * group", "items.location_positive ~ 1"]
    if generic_last:
        lines.reverse()
    model.add_regressions("\n".join(lines), item_data=features)
    plans = model.prepared.parameters.regressions
    assert [plan.name for plan in plans] == (["r0"] if generic_last else ["r0", "r1"])
    if not generic_last:
        assert {t.prior_role for t in plans[0].targets} == {"location_negative", "location_free"}
        assert {t.prior_role for t in plans[1].targets} == {"location_positive"}
    general = pm.Normal.dist(mu=0, sigma=2)
    positive = pm.HalfNormal.dist(sigma=1)
    updates = [("items.location", general), ("items.location_positive", positive)]
    model.set_priors(dict(reversed(updates) if generic_last else updates))
    (location,) = model.prepared.parameters.blocks_by_kind["location"]
    priors = location.priors
    assert same_prior(priors["location_positive"], general if generic_last else positive)
    assert same_prior(priors["location_negative"], general)
    assert not model.prepared.parameters.regressions
    assert "covariates" not in model.idata
    assert not any(kind.startswith("regression_") for kind in model.prepared.parameters.layouts)
    assert not model.prepared.parameters.spec_state.regressions
    expected_id = 1 if generic_last else 2
    model.add_regressions("items.location_free ~ x", item_data=features)
    assert [p.name for p in model.prepared.parameters.regressions] == [f"r{expected_id}"]
    fc.Model(model.prepared)  # Sparse IDs are valid external records.


def test_replacing_regressions_keeps_other_owned_axes_in_a_mixed_grouped_model(formulae):
    inputs = tuple(
        replace(
            source,
            responses=replace(
                source.responses,
                frame=pd.concat(
                    [
                        source.responses.frame,
                        source.responses.frame.assign(
                            person_id=source.responses.frame.person_id + 2
                        ),
                    ],
                    ignore_index=True,
                ),
            ),
        )
        for source in mixed_inputs()
    )
    people = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "group": ["A", "A", "B", "B"],
            "x": [-1.0, 1.0, -2.0, 2.0],
            "z": [0.0, 1.0, 2.0, 4.0],
        }
    )
    model = fc.Model(
        fc.PreparedData.from_inputs(
            inputs,
            population=fc.PopulationSpec(group="group", reference_group="A"),
            person_data=people,
        )
    )
    model.add_regressions(
        "theta ~ x\nitems.loading_magnitude ~ 1",
        person_data=people,
        item_data=pd.DataFrame({"item_id": ["pair", "ordinal"]}),
    )

    def coefficient_identity(prepared, plan):
        axis = "regression_coefficient_id"
        entries = prepared.coords[axis][plan.coefficient_entries.ravel()]
        names = [
            "regression_coefficient_parameter_set_index",
            "regression_coefficient_regression_index",
        ]
        return prepared.output_coords[names].sel({axis: entries})

    earlier = model.prepared
    first_theta, item = earlier.parameters.regressions
    model.add_regressions("theta ~ z", person_data=people)
    replacement = model.prepared
    current_item, current_theta = replacement.parameters.regressions
    assert current_item.design.attrs["encoder"] is item.design.attrs["encoder"]
    xr.testing.assert_identical(
        coefficient_identity(replacement, current_item), coefficient_identity(earlier, item)
    )
    assert replacement.coords["theta_predictor"].tolist() == ["z"]
    xr.testing.assert_identical(earlier.observed_data, replacement.observed_data)
    for kind, layout in earlier.parameters.layouts.items():
        if kind in ("regression_coefficient", "regression_sd"):
            continue
        retained = replacement.parameters.layouts[kind]
        xr.testing.assert_identical(layout.entry_data, retained.entry_data)
        if layout.fixed.size:
            assert np.shares_memory(layout.fixed, retained.fixed)
    assert "theta_predictor" in earlier.coords
    assert first_theta.name not in {plan.name for plan in replacement.parameters.regressions}

    model.set_priors({"items.loading_magnitude": pm.LogNormal.dist(mu=0.1, sigma=0.4)})
    after = model.prepared
    (retained,) = after.parameters.regressions
    assert retained.design.attrs["encoder"] is current_theta.design.attrs["encoder"]
    xr.testing.assert_identical(
        coefficient_identity(after, retained), coefficient_identity(replacement, current_theta)
    )
    assert after.coords["theta_predictor"].tolist() == ["z"]
    assert item.name not in {plan.name for plan in after.parameters.regressions}
    uses = earlier.parameters.uses
    measurement = ~uses.kind.isin(["regression_coefficient", "regression_sd"])
    xr.testing.assert_identical(uses.isel(parameter_use=measurement), after.parameters.uses)
    graph = model.build()
    assert np.isfinite(graph.compile_logp(mode="JAX")(graph.initial_point(random_seed=4)))


def test_exact_repeated_target_uses_last_line_and_only_validates_active_design(formulae):
    source, features = location_input()
    model = fc.Model(fc.PreparedData.from_inputs(source))
    with pytest.raises(ValueError, match="Invalid regression formula syntax"):
        model.add_regressions(
            "items.location_free ~ x +\nitems.location_free ~ x", item_data=features
        )
    model.add_regressions(
        "items.location_free ~ absent\nitems.location_free ~ x", item_data=features
    )
    plans = model.prepared.parameters.regressions
    assert len(plans) == 1 and plans[0].name == "r0"
    assert plans[0].design.attrs["formula"] == "x"


@pytest.mark.parametrize("first", ["baseline", "dif", "prior"])
def test_incremental_baseline_dif_replacement_matrix(formulae, first):
    model = mixed_model()
    items = pd.DataFrame({"item_id": ["pair", "ordinal"]})
    people = pd.DataFrame(dict(person_id=[1, 2], site=["A", "B"]))
    target = "items.intercept"
    prior = pm.Normal.dist(0.4, 0.7)
    actions = {
        "baseline": lambda: model.add_regressions(f"{target} ~ 1", item_data=items),
        "dif": lambda: model.add_dif_terms(target, person_data=people, formula="site"),
        "prior": lambda: model.set_priors({target: prior}),
    }
    expected = {}
    for action in (first, "dif", "baseline", "dif", "prior", "baseline", "prior"):
        actions[action]()
        params = model.prepared.parameters
        if action == "prior":
            expected.pop(False, None)
            (block,) = params.blocks_by_kind["item_intercept"]
            assert same_prior(block.priors["intercept"], prior)
        else:
            expected[action == "dif"] = "site" if action == "dif" else "1"
        assert len(params.regressions) == len(expected)
        assert {
            plan.person_effects: plan.design.attrs["formula"] for plan in params.regressions
        } == expected
        assert all(plan.targets[0].kind == "item_intercept" for plan in params.regressions)


def test_partial_replacement_preserves_multidimensional_prior_batch(formulae):
    source, features = threshold_input()
    source = replace(
        source,
        blocks={
            "two": {"model": fc.TIRT(loading_anchors={"c": 0.9, "d": 1.1})},
            "three": source.blocks["three"],
        },
    )
    model = fc.Model(source)
    means, scales = np.array([0.1, 0.4, 0.7]), np.array([0.2, 0.3, 0.5])

    def configure(prior):
        model.add_regressions(
            "fc.thresholds ~ 1",
            pair_data=features,
            id_columns={"pair": ("block", "first", "second")},
            options={"fc.thresholds": {"priors": {"Intercept": prior}}},
        )
        return model.prepared

    replacement = {"fc.TIRT.thresholds": pm.Normal.dist()}
    initial = configure(pm.Normal.dist(means[:, None], scales[:, None]))
    model.set_priors(replacement)
    prepared = model.prepared
    (plan,) = prepared.parameters.regressions
    block = plan.blocks[0]
    keep = [0, 2]
    assert_array_equal(regression_pool_uses(prepared, plan), [(0, 0, -1), (0, 3, -1), (1, 2, -1)])
    axis = "regression_coefficient_id"
    assert_array_equal(
        prepared.coords[axis][block.entry_index],
        initial.coords[axis][initial.parameters.regressions[0].coefficient_entries[keep]],
    )
    values = np.array([0.3, 0.6])
    assert_allclose(
        pm.logp(plan.priors[block.prior_role_index[0]], values).eval(),
        stats.norm.logpdf(values, loc=means[keep], scale=scales[keep]),
    )
    before = configure(pm.MvNormal.dist(mu=means, cov=np.eye(3)))
    with pytest.raises(ValueError, match="joint"):
        model.set_priors(replacement)
    assert model.prepared is before


def test_shared_dif_cross_trait_pool_has_truthful_metadata(formulae):
    model = mixed_model()
    people = pd.DataFrame(dict(person_id=[1, 2], site=["A", "B"]))
    model.add_dif_terms(
        "items.loading_magnitude", person_data=people, groups="site", pooling="shared"
    )
    before = model.prepared
    (plan,) = before.parameters.person_effect_regressions
    assert plan.coefficient_entries.shape == (1, 1)
    layout = before.parameters.layouts["regression_coefficient"]
    assert_array_equal(layout.entry_data.trait_index, [-1])
    assert_array_equal(regression_pool_uses(before, plan), [(0, 3, -1), (0, 4, -1)])
    model.add_dif_terms("items.DichotomousIRT.loading_magnitude", person_data=people, groups="site")
    after = model.prepared
    retained, replacement = after.parameters.person_effect_regressions
    assert retained.name == plan.name
    assert_array_equal(
        after.parameters.layouts["regression_coefficient"].entry_data.trait_index, [1, 0]
    )
    assert_array_equal(regression_pool_uses(after, retained), [(0, 4, 1)])
    assert_array_equal(regression_pool_uses(after, replacement), [(0, 3, 0)])
