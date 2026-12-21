"""Fitted coefficient and residual laws, scaling and prior support."""

from contextlib import nullcontext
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
from pyfcirt.covariates.design import fit_design
from pyfcirt.covariates.priors import CoefficientDefaults, coefficient_law
from pyfcirt.covariates.specification import DifDeclaration
from pyfcirt.data.prepare import prepare_regressions
from pyfcirt.models.graph import ParameterFactory
from pyfcirt.models.priors import same_prior
from pyfcirt.models.specification import regression_defaults
from tests.factories.inputs import (
    expand_responses,
    item_design,
    item_input,
    location_input,
    mixed_inputs,
    mixed_model,
    replay_design,
)
from tests.factories.regressions import normal_arguments


@pytest.mark.parametrize("center_predictors", [False, True])
def test_default_prior_unit_changes_preserve_predictions_and_jacobian_adjusted_density(
    formulae, center_predictors
):
    frame = pd.DataFrame(
        {
            "id": range(8),
            "x": np.arange(8) + 10.0,
            "z": [-2.0, -1.0, 2.0, 4.0] * 2,
            "group": ["A"] * 6 + ["B"] * 2,
        }
    )
    spec = fc.Regression("x * z + x * group", frame, id="id", center_predictors=center_predictors)
    raw = fit_design(spec, frame[["id"]])
    changed = fit_design(
        replace(spec, data=frame.assign(x=12 * frame.x, z=3 * frame.z)), frame[["id"]]
    )
    standardized = fit_design(replace(spec, standardize_predictors=True), frame[["id"]])
    base = [
        CoefficientDefaults(
            "MGPPM", "loading_magnitude", *regression_defaults(fc.MGPPM(), "loading_magnitude")
        )
    ]
    normalized_beta = np.linspace(-0.4, 0.4, raw.sizes["term"])
    log_densities, predictions = [], []
    for design in (raw, changed, standardized):
        factors = np.array([design.attrs["prior_scale_divisors"][t] for t in design.term.values])
        _, law = coefficient_law(spec, design, base)
        scales = np.array([normal_arguments(law.priors[role])[1].eval() for role in law.roles[0]])
        beta = normalized_beta / factors
        predictions.append(design.X.values @ beta)
        log_densities.append(stats.norm.logpdf(beta, scale=scales).sum() - np.log(factors).sum())
    assert_allclose(predictions[0], predictions[1], atol=1e-12)
    assert_allclose(predictions[0], predictions[2], atol=1e-12)
    assert_allclose(log_densities, log_densities[0], atol=1e-12)
    factors = raw.attrs["prior_scale_divisors"]
    changed_factors = changed.attrs["prior_scale_divisors"]
    assert_allclose(changed_factors["x"], 12 * factors["x"])
    assert_allclose(changed_factors["x:z"], 36 * factors["x:z"])
    assert_allclose(changed_factors["x:group[B]"], 12 * factors["x:group[B]"])
    assert changed_factors["group[B]"] == factors["group[B]"] == 1.0
    balanced = fit_design(
        replace(spec, data=frame.assign(group=["A"] * 4 + ["B"] * 4)), frame[["id"]]
    )
    assert balanced.attrs["prior_scale_divisors"] == factors
    before = dict(raw.attrs["prior_scale_divisors"])
    new = frame.iloc[[0]].assign(id=99, x=100.0)
    replay = replay_design(raw, new, new[["id"]])
    assert replay.shape == (1, raw.sizes["term"])
    assert raw.attrs["prior_scale_divisors"] == before


@pytest.mark.parametrize("magnitude", [1e110, 1e-110])
def test_nonfinite_or_zero_interaction_prior_scale_requires_new_units(formulae, magnitude):
    frame = pd.DataFrame(
        {
            "id": range(6),
            "x": [-magnitude, magnitude, 0, 0, 0, 0],
            "y": [0, 0, -magnitude, magnitude, 0, 0],
            "z": [0, 0, 0, 0, -magnitude, magnitude],
        }
    )
    with pytest.raises(ValueError, match="prior scale.*adjust feature units"):
        fit_design(
            fc.Regression("0 + x:y:z", frame, id="id", center_predictors=False), frame[["id"]]
        )


@pytest.mark.parametrize("override", ["common", "x"])
def test_only_automatic_priors_convert_the_coefficient_sd(formulae, override):
    frame = pd.DataFrame({"id": [1, 2], "x": [-1.0, 1.0]})
    spec = fc.Regression("x", frame, id="id")
    design = fit_design(spec, frame[["id"]])
    design.attrs["prior_scale_divisors"]["x"] = 1e-310
    base = [
        CoefficientDefaults(
            "MGPPM", "loading_magnitude", *regression_defaults(fc.MGPPM(), "loading_magnitude")
        )
    ]
    with pytest.raises(ValueError, match="automatic prior SD"):
        coefficient_law(spec, design, base)
    prior = pm.Normal.dist(mu=0.2, sigma=0.7)
    _, law = coefficient_law(replace(spec, priors={override: prior}), design, base)
    slope = list(design.term.values).index("x")
    assert same_prior(law.priors[law.roles[0, slope]], prior)


@pytest.mark.parametrize("channel", ["fc", "items"])
@pytest.mark.parametrize("family", ["Normal", "LogNormal", "TruncatedNormal"])
@pytest.mark.parametrize("standardize", [False, True])
def test_loading_slope_defaults_follow_target_role_and_explicit_priors_take_precedence(
    formulae, channel, family, standardize
):
    base = getattr(pm, family).dist(
        mu=0.4, sigma=0.8, **{"lower": 0} if family == "TruncatedNormal" else {}
    )
    if channel == "fc":
        source = replace(mixed_inputs()[0], model=fc.MGPPM(priors={"loading_magnitude": base}))
        labels = list("abcdefghi")
    else:
        labels = list("abcd")
        source = item_input(
            pd.DataFrame({"item_id": labels, "trait": ["A"] * len(labels)}),
            model=fc.DichotomousIRT(priors={"loading_magnitude": base}),
        )
    with pytest.warns(fc.IdentificationWarning) if family == "Normal" else nullcontext():
        state = fc.PreparedData.from_inputs(source)
    features = pd.DataFrame(
        {"id": labels, "x": np.arange(len(labels)), "z": np.arange(len(labels)) ** 2}
    )
    spec = fc.Regression("x + z", features, id="id", standardize_predictors=standardize)
    for overrides in (
        {},
        {"common": pm.Normal.dist(mu=0.3, sigma=0.7)},
        {
            "common": pm.Normal.dist(mu=0.3, sigma=0.7),
            "x": pm.Normal.dist(mu=-0.2, sigma=0.8),
            "Intercept": pm.StudentT.dist(nu=5, mu=0.4, sigma=0.9),
        },
    ):
        plan = prepare_regressions(
            state, {(channel, "loading_magnitude"): replace(spec, priors=overrides)}
        ).parameters.regressions[0]
        expected = {
            "Intercept": overrides.get("Intercept", pm.Normal.dist(mu=0.0, sigma=0.5)),
            "x": overrides.get(
                "x",
                overrides.get(
                    "common",
                    pm.Normal.dist(
                        mu=0, sigma=0.25 / plan.design.attrs["prior_scale_divisors"]["x"]
                    ),
                ),
            ),
            "z": overrides.get(
                "common",
                pm.Normal.dist(mu=0, sigma=0.25 / plan.design.attrs["prior_scale_divisors"]["z"]),
            ),
        }
        roles = plan.blocks[0].prior_role_index.reshape(plan.coefficient_positions.shape)
        for column, term in enumerate(plan.design.term.values):
            assert all(same_prior(plan.priors[role], expected[term]) for role in roles[:, column])
        residual = next(layout for layout in plan.blocks if layout.key == "residual_sd")
        assert same_prior(plan.priors[residual.prior_role], pm.HalfNormal.dist(sigma=0.2))
        assert residual.prior_role_index is None


@pytest.mark.parametrize("noncentered", [None, False, True])
def test_mixed_location_sides_resolve_noncentering_per_role(formulae, noncentered):
    source, features = location_input()
    spec = fc.Regression("x", features, id="item_id", deviation_noncentered=noncentered)
    state = fc.PreparedData.from_inputs(source)
    if noncentered is True:
        with pytest.raises(NotImplementedError, match="centered"):
            prepare_regressions(state, {("items", "location"): spec})
        return
    plan = prepare_regressions(state, {("items", "location"): spec}).parameters.regressions[0]
    assert {target.prior_role for target in plan.targets} == {
        "location_positive",
        "location_negative",
        "location_free",
    }
    for target in plan.targets:
        assert target.noncentered is (noncentered is None and target.prior_role == "location_free")
        assert target.conditional["family"] == (
            "Normal" if target.prior_role == "location_free" else "TruncatedNormal"
        )
    roles = plan.blocks[0].prior_role_index.reshape(plan.coefficient_positions.shape)
    assert_allclose(
        [normal_arguments(plan.priors[role])[0].eval() for role in roles[:, 0]], [1, -1, 0]
    )
    assert all(
        same_prior(plan.priors[role], pm.Normal.dist(mu=0.0 if center == 0 else center, sigma=1.0))
        for role, center in zip(roles[:, 0], [1, -1, 0], strict=True)
    )
    assert all(
        same_prior(plan.priors[role], pm.Normal.dist(mu=0, sigma=1 / np.std(features.x)))
        for role in roles[:, 1]
    )


@pytest.mark.parametrize("residual_sd", [None, pm.HalfStudentT.dist(nu=4, sigma=0.4), 0.6])
@pytest.mark.parametrize("key", ["loading_magnitude", "intercept"])
def test_residual_priors_and_fixed_values_apply_to_all_pools(formulae, residual_sd, key):
    source = item_input(
        item_design("abc"),
        model=fc.DichotomousIRT(priors={key: pm.Normal.dist(mu=0, sigma=1)}),
    )
    source = replace(
        source,
        items={"b": {"model": fc.DichotomousIRT(priors={key: pm.LogNormal.dist(sigma=0.7)})}},
    )
    spec = fc.Regression(
        "1", pd.DataFrame({"id": list("abc")}), id="id", parameter_residual_sd=residual_sd
    )
    with pytest.warns(fc.IdentificationWarning) if key == "loading_magnitude" else nullcontext():
        state = fc.PreparedData.from_inputs(source)
    prepared = prepare_regressions(state, {("items", key): spec})
    plan = prepared.parameters.regressions[0]
    residual = plan.residual_sd_block
    assert residual is plan.blocks[1]
    assert residual.shape == (2,)
    canonical = prepared.parameters.layouts["regression_sd"]
    assert_array_equal(canonical.entry_data.domain, ["positive", "positive"])
    if isinstance(residual_sd, float):
        assert residual.free_flat.size == 0
        assert_allclose(canonical.fixed_value, [0.6, 0.6])
        assert all(target.conditional["residual_sd_source"] == "fixed" for target in plan.targets)
    else:
        assert_array_equal(residual.free_flat, [0, 1])
        expected = (
            pm.HalfNormal.dist(sigma=0.2 if key == "loading_magnitude" else 1.0)
            if residual_sd is None
            else residual_sd
        )
        assert same_prior(plan.priors[residual.prior_role], expected)
        from pyfcirt.data.validation import validate_parameters

        point = xr.Dataset(
            {"regression_sd": (canonical.dims, [0.2, 0.3])},
            coords={dim: prepared.coords[dim] for dim in canonical.dims},
        )
        assert_allclose(validate_parameters(prepared, point).regression_sd, [0.2, 0.3])
        for invalid in (0.0, -0.2):
            point.regression_sd.values[0] = invalid
            with pytest.raises(ValueError, match="regression_sd: values must be positive"):
                validate_parameters(prepared, point)
    assert {target.conditional["family"] for target in plan.targets} == (
        {"LogNormal"} if key == "loading_magnitude" else {"Normal"}
    )


@pytest.mark.parametrize("categorical", [False, True])
def test_dif_reference_and_prior_use_fitted_predictor_type(formulae, categorical):
    source = item_input(item_design("ab"))
    people = pd.DataFrame(
        {"person_id": [1, 2, 3, 4], "site": [1, 1, 0, 0], "language": ["en", "fr"] * 2}
    )
    if categorical:
        people["site"] = pd.Categorical(people.site, categories=[1, 0])
    source = expand_responses(source, people.person_id)
    model = fc.Model().set_population(group="site", reference_group=0, person_data=people)
    model.prepare(source)
    formula = "1 + (site)"
    model.add_dif_terms("items.intercept", formula=formula, groups="language", prior="pairwise_l1")
    plans = {
        plan.design.attrs["formula"]: plan
        for plan in model.prepared.parameters.person_effect_regressions
    }
    assert "group_basis" in plans["language"].design.attrs
    assert ("group_basis" in plans[formula].design.attrs) is categorical
    record = plans[formula].design.attrs["feature_records"][0]
    if categorical:
        assert record["levels"] == [0, 1]
        for other in ({"formula": "site"}, {"groups": [("site", "language")]}):
            with pytest.raises(ValueError, match="unknown reference level True"):
                model.add_dif_terms("items.intercept", reference_levels={"site": True}, **other)
    else:
        assert record["kind"] == "numeric"
        assert all(
            isinstance(prior.owner.op, pm.Laplace.rv_type)
            for prior in plans[formula].priors.values()
        )


@pytest.mark.parametrize(
    ("n_people", "n_groups", "expected"), [(8, 2, 0.30), (8, 4, 0.15), (32, 2, 0.60)]
)
def test_truncated_dif_loading_strength_uses_fitted_design(formulae, n_people, n_groups, expected):
    source = item_input(item_design("ab"))
    ids = np.arange(1, n_people + 1)
    source = expand_responses(source, ids)
    people = pd.DataFrame(
        {
            "person_id": np.arange(1, n_people + 2),
            "site": pd.Categorical([*(f"G{i % n_groups}" for i in ids), "unused"]),
        }
    )
    model = fc.Model(source)
    loading, intercept = "items.loading_magnitude", "items.intercept"

    def strengths():
        values = {}
        for plan in model.prepared.parameters.person_effect_regressions:
            (prior,) = plan.priors.values()
            values[plan.targets[0].kind] = float(prior.owner.op.dist_params(prior.owner)[2].eval())
        return values

    model.add_dif_terms(
        [loading, intercept], person_data=people, formula="site", prior="truncated_l1"
    )
    assert strengths() == pytest.approx({"loading": expected, "item_intercept": 1.5})

    model.add_dif_terms(
        {loading: {"prior_options": {"strength": 2.0}}, intercept: {}},
        person_data=people,
        formula="site",
        prior="truncated_l1",
        prior_options={"strength": 1.2},
    )
    assert strengths() == pytest.approx({"loading": 2.0, "item_intercept": 1.2})


@pytest.mark.parametrize("change_units", [1.0, 1000.0])
def test_person_effect_slopes_scale_with_training_units_and_keep_explicit_priors(
    formulae, change_units
):
    people = pd.DataFrame(
        {
            "pid": [1, 2, 3, 4],
            "x": np.array([-2.0, 0.0, 1.0, 3.0]) * change_units,
            "site": ["A", "A", "B", "B"],
        }
    )
    spec = fc.Regression("x * site", people, id="pid", priors={"site[B]": pm.Normal.dist(sigma=2)})
    matrix = fit_design(spec, people[["pid"]], include_intercept=False)
    _, law = coefficient_law(
        spec, matrix, [CoefficientDefaults("TIRT", "thresholds")], dif=DifDeclaration()
    )
    terms = matrix.term.values.tolist()
    assert terms == ["x", "site[B]", "x:site[B]"]
    assert_array_equal(law.standardized[0], [True, False, True])
    effects = np.column_stack(
        [
            matrix.X[:, i] * normal_arguments(law.priors[role])[1].eval()
            for i, role in enumerate(law.roles[0])
        ]
    )
    x = np.array([-2.0, 0.0, 1.0, 3.0])
    z = (x - x.mean()) / x.std()
    b = np.array([0.0, 0.0, 1.0, 1.0])
    assert_allclose(effects, np.column_stack((z, 2 * b, z * b)))


@pytest.mark.parametrize("mode", ["centered", "noncentered", "hierarchical"])
def test_residual_sd_prior_requires_positive_support(formulae, mode):
    model = mixed_model()
    people = pd.DataFrame(dict(person_id=[1, 2], site=["A", "B"]))
    items = pd.DataFrame(dict(item_id=["pair", "ordinal"]))

    def assign(prior):
        if mode == "hierarchical":
            model.add_dif_terms(
                "items.loading_magnitude",
                groups="site",
                person_data=people,
                prior="hierarchical",
                prior_options={"parameter_residual_sd": prior},
            )
        else:
            model.add_regressions(
                {
                    ("items", "loading_magnitude"): fc.Regression(
                        "1",
                        items,
                        id="item_id",
                        deviation_noncentered=mode == "noncentered",
                        parameter_residual_sd=prior,
                    )
                }
            )

    for prior in (
        pm.HalfNormal.dist(sigma=[1.0]),
        pm.Exponential.dist(2),
        pm.Uniform.dist([0.1, 0.3], 1.0),
    ):
        assign(prior)
        (plan,) = model.prepared.parameters.regressions
        assert plan.residual_sd_block.shape == (2,)
    before, graph = model.prepared, model.build()
    for prior in (
        pm.Normal.dist(),
        pm.Uniform.dist(-2, -1),
        pm.Uniform.dist([-0.1, 0.2], 1),
        pm.HalfFlat.dist(),
    ):
        with pytest.raises(ValueError, match="positive support|proper prior"):
            assign(prior)
        assert model.prepared is before and model.build() is graph


@pytest.mark.parametrize(
    "sigma", [-1.0, 0.0, np.inf, np.nan, [1.0, 0.0], [1.0, np.inf], [0.6, 1.5]]
)
def test_noncentered_normal_rejects_invalid_native_scale(formulae, sigma):
    state = fc.PreparedData.from_inputs(mixed_inputs()[1])
    spec = fc.Regression(
        "x",
        pd.DataFrame({"person": [1, 2], "x": [-1.0, 1.0]}),
        id="person",
        coefficient_noncentered=True,
        priors={"common": pm.Normal.dist(mu=0.3, sigma=sigma)},
    )
    if not np.all(np.isfinite(sigma) & (np.asarray(sigma) > 0)):
        with pytest.raises(ValueError, match="Normal scale must be finite and positive"):
            prepare_regressions(state, {"theta": spec})
        return

    z = np.array([0.4, -0.7])
    for noncentered in (False, True):
        prepared = prepare_regressions(
            state, {"theta": replace(spec, coefficient_noncentered=noncentered)}
        )
        with pm.Model(coords=prepared.coords) as graph:
            final = ParameterFactory(prepared).build(["regression_coefficient"])[
                "regression_coefficient"
            ]
        (value,) = graph.value_vars
        (coefficients,) = graph.replace_rvs_by_values([final])
        density = graph.logp()
        evaluate = pytensor.function(
            [value], [coefficients, density, pt.grad(density, value)], mode="JAX"
        )
        expected = 0.3 + np.asarray(sigma) * z
        actual, logp, gradient = evaluate(z if noncentered else expected)
        assert_allclose(actual.ravel(), expected.ravel())
        jacobian = 0 if noncentered else np.log(sigma).sum()
        assert_allclose(logp + jacobian, stats.norm.logpdf(z).sum())
        assert_allclose(gradient, -z if noncentered else -z / sigma)
