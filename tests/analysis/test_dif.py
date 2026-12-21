"""Numerical and public-workflow checks for DIF evidence."""

import inspect
from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from arviz_stats import bayes_factor
from numpy.testing import assert_allclose
from scipy.stats import norm

import pyfcirt as fc
from pyfcirt.analysis.dif import _bf_fields, _spike_evidence
from pyfcirt.data.prepare import prepare_regressions
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import (
    expand_responses,
    item_design,
    item_input,
    mixed_inputs,
    mixed_model,
)
from tests.factories.regressions import tirt_dif_model
from tests.factories.samples import supplied_posterior, workflow_point


def _prior_as_samples(model, *, draws=1500):
    native = model.build()
    names = ["loading", "threshold", "regression_coefficient"]
    values = pm.draw([native[name] for name in names], draws=draws, random_seed=930)
    dimensions = model.prepared.parameters.layouts
    variables = {
        name: (("chain", "draw", *dimensions[name].dims), draws_array[None])
        for name, draws_array in zip(names, values, strict=True)
    }
    coords = {dim: model.prepared.coords[dim] for name in names for dim in dimensions[name].dims}
    dataset = xr.Dataset(variables, coords={"chain": [0], "draw": np.arange(draws), **coords})
    return xr.DataTree.from_dict({"/posterior": model.prepared.annotate_coordinates(dataset)})


def test_dif_summary_is_model_only_and_preserves_signature():
    assert not hasattr(fc, "dif_summary")
    parameters = inspect.signature(fc.Model.dif_summary).parameters
    assert list(parameters) == [
        "self",
        "contrasts",
        "at",
        "prob",
        "significant_only",
        "bayes_factor",
        "prior_draws",
        "random_seed",
    ]
    assert parameters["contrasts"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters["contrasts"].default is None
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in list(parameters.values())[2:])


def test_unsupported_coefficient_law_keeps_contrasts_but_rejects_evidence():
    model = tirt_dif_model(pm.StudentT.dist(nu=5))
    for plan in model.prepared.parameters.person_effect_regressions:
        (prior,) = plan.dif_priors.values()
        assert not prior.supports_evidence
    model.attach_samples(_prior_as_samples(model, draws=80))
    assert len(model.dif_summary()) == 3
    with pytest.raises(ValueError, match="supported continuous or spike-and-slab"):
        model.dif_summary(bayes_factor=True)


def test_dif_summary_accepts_positional_or_keyword_contrasts():
    model = tirt_dif_model("laplace")
    model.attach_samples(_prior_as_samples(model, draws=20))
    contrasts = {"site": ("A", "B")}

    positional = model.dif_summary(contrasts, prob=0.8)
    keyword = model.dif_summary(
        contrasts=contrasts,
        at=None,
        prob=0.8,
        significant_only=False,
        bayes_factor=False,
        prior_draws=4000,
        random_seed=None,
    )

    assert len(positional) == 3
    pd.testing.assert_frame_equal(positional, keyword)
    with pytest.raises(TypeError, match="positional"):
        model.dif_summary(contrasts, None)


@pytest.mark.parametrize("law", ["normal", "laplace", "pairwise_l1", "truncated_l1"])
def test_bayes_factor_reuses_fitted_groups_and_prior(law):
    prior = pm.Normal.dist(0.12, 0.4) if law == "normal" else law
    model = tirt_dif_model(prior)
    params = model.prepared.parameters
    for plan, fitted in zip(params.regressions, params.spec_state.regressions, strict=True):
        assert plan.priors is plan.blocks[0].priors is fitted.law.priors
        assert plan.dif_strength is plan.blocks[0].dif_strength is fitted.law.dif_strength
        assert plan.dif_priors is fitted.law.dif_priors
        assert not plan.standardized_coefficients.flags.writeable
        assert not fitted.law.roles.flags.writeable
        assert not {
            "dif_strength",
            "resolved_priors",
            "residual_sd",
            "noncentered",
            "coefficient_noncentered",
        }.intersection(plan.design.attrs)
        (metadata,) = plan.dif_priors.values()
        assert metadata.family == ("pairwise_l1" if law == "truncated_l1" else law)
        assert metadata.supports_evidence and metadata.inclusion_probability is None
    samples = _prior_as_samples(model)
    model.attach_samples(samples)
    options = {"bayes_factor": True, "random_seed": 894}
    direct = model.dif_summary({"site": ("A", "B")}, **options)
    reverse = model.dif_summary({"site": ("B", "A")}, **options)
    interval = model.dif_summary({"site": ("A", "B")})
    assert direct[interval.columns].equals(interval)
    assert direct.units.tolist() == [("B3",)] * 3
    assert direct.bf_scale.tolist() == ["log_loading", "log_loading", "threshold"]
    assert "bf_status" not in direct.columns
    assert_allclose(direct.BF10, 1, atol=0.22)
    assert_allclose(direct.BF10 * direct.BF01, 1)
    assert_allclose(direct.BF10, reverse.BF10, rtol=0.015)
    assert_allclose(direct["mean"], -reverse["mean"])


@pytest.mark.parametrize("law", ["laplace", "pairwise_l1", "truncated_l1"])
def test_dif_shared_strength_and_fixed_override(law):
    model = tirt_dif_model(law)
    native = model.build()
    strength_nodes = [
        name
        for name in native.named_vars
        if name.startswith("dif_strength_") and not name.endswith("_raw")
    ]
    assert len(strength_nodes) == 2
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point()))
    strengths = pm.draw([native[name] for name in strength_nodes], draws=500, random_seed=671)
    assert np.all(np.array(strengths) > 0)
    if law == "laplace":
        assert_allclose(np.mean(np.square(strengths), axis=1), 10, rtol=0.09)

    fixed = {"b": 0.3} if law == "laplace" else {"strength": 3.0}
    assert all(
        plan.dif_strength is None
        for plan in tirt_dif_model(law, prior_options=fixed).prepared.parameters.regressions
    )
    user = {"strength_prior": pm.Uniform.dist(1, 3)}
    custom = tirt_dif_model(law, prior_options=user).build()
    explicit = [node for node in custom.free_RVs if node.name.startswith("dif_strength_")]
    vals = pm.draw(explicit, draws=50, random_seed=273)
    assert len(vals) == 2
    assert np.all((np.array(vals) >= 1) & (np.array(vals) <= 3))


def test_posterior_scoring_retains_reported_squared_dif_strength():
    reference = tirt_dif_model("laplace")
    native = reference.build()
    raw_names = [rv.name for rv in native.free_RVs if rv.name.startswith("dif_strength_")]
    names = set(model_runtime(reference).bindings.sampling_names()) | {
        rv.name for rv in native.free_RVs
    }
    draws = pm.sample_prior_predictive(
        model=native, var_names=sorted(names), draws=20, random_seed=31
    )["prior"].to_dataset()
    posterior = reference.prepared.annotate_coordinates(draws)
    reference.attach_samples(
        xr.DataTree.from_dict({"posterior": posterior}), assume_same_batch=True
    )
    approximation = reference.posterior_approximation(var_names=raw_names, method="mvn")
    new = pd.DataFrame({"person_id": ["new"], "block_id": ["B3"], "response": [1]})
    scored = reference.score_model(
        new,
        format="block_long",
        person_data=pd.DataFrame({"person_id": ["new"], "site": ["B"]}),
        calibration="posterior",
        approximation=approximation,
    )
    graph = scored.build()
    names = [raw.removesuffix("_squared_raw") for raw in raw_names]
    assert len(names) == 2
    assert set(names) <= set(model_runtime(scored).bindings.sampling_names())
    values = pm.draw(
        [graph[name] for name in (*raw_names, *names)],
        draws=4,
        random_seed=32,
    )
    assert_allclose(np.square(values[len(names) :]), values[: len(names)])


def test_dif_evidence_validates_seed_and_scale_and_preserves_empty_columns(monkeypatch):
    model = tirt_dif_model("laplace")
    model.attach_samples(_prior_as_samples(model, draws=80))
    options = dict(contrasts={"site": ("A", "B")}, bayes_factor=True, prior_draws=80)
    with pytest.raises(ValueError, match="random_seed"):
        model.dif_summary(**options, random_seed=True)

    expected = model.dif_summary(**options, random_seed=np.int64(42))
    base = model.dif_summary(options["contrasts"])
    assert expected.columns.tolist() == [*base.columns, "BF10", "BF01", "bf_scale"]
    filtered = model.dif_summary(**options, significant_only=True, random_seed=42)
    assert filtered.empty
    pd.testing.assert_frame_equal(filtered, expected.loc[expected.detected].reset_index(drop=True))
    pools = model.prepared.parameters.person_effect_pools
    invalid = {
        **pools,
        "loading": [(plan, lookup, "identity") for plan, lookup, _ in pools["loading"]],
    }
    with monkeypatch.context() as patch:
        patch.setitem(model.prepared.parameters.__dict__, "person_effect_pools", invalid)
        with pytest.raises(ValueError, match="'loading' with link 'identity'"):
            model.dif_summary(**options, random_seed=42)

    monkeypatch.setitem(model.prepared.parameters.__dict__, "person_effect_pools", {})
    empty = model.dif_summary(**options, significant_only=True)
    assert empty.empty
    assert empty.columns.equals(expected.columns)


@pytest.mark.parametrize("endpoint", [np.nan, np.array(["A", "B"]), ["A"], None])
def test_dif_rejects_malformed_endpoints_before_comparing(endpoint):
    model = tirt_dif_model("laplace")
    with pytest.raises(ValueError, match="contrast endpoints must be nonmissing predictor values"):
        model.dif_summary(contrasts={"site": (endpoint, "B")})


def test_bayes_factor_rejects_a_single_comparison_from_three_groups():
    model = tirt_dif_model("laplace", sites=("A", "B", "C"))
    model.attach_samples(_prior_as_samples(model, draws=80))
    contrast = {"site": ("A", "B")}
    assert len(model.dif_summary(contrast)) == 3
    with pytest.raises(ValueError, match="two-group TIRT"):
        model.dif_summary(contrast, bayes_factor=True)


def test_continuous_bayes_factor_matches_normal_marginal_likelihood():
    rng = np.random.default_rng(930)
    # y ~ Normal(delta, 0.5), delta ~ Normal(0, 1), observed y = 0.75.
    observed, likelihood_sd, prior_sd = 0.75, 0.5, 1.0
    variance = 1 / (prior_sd**-2 + likelihood_sd**-2)
    expected = norm.pdf(observed, scale=np.hypot(prior_sd, likelihood_sd)) / norm.pdf(
        observed, scale=likelihood_sd
    )
    prior = rng.normal(0, prior_sd, size=(25_000, 3))
    posterior = rng.normal(
        variance * observed / likelihood_sd**2, np.sqrt(variance), size=(25_000, 3)
    )
    grid = (np.arange(prior.shape[0]) + 0.5) / prior.shape[0]
    prior[:, 0] = norm.ppf(grid, scale=prior_sd)
    posterior[:, 0] = norm.ppf(
        grid, loc=variance * observed / likelihood_sd**2, scale=np.sqrt(variance)
    )
    posterior[:, 1] = np.abs(posterior[:, 1]) + 1
    posterior[:, 2] = 0
    with pytest.warns(UserWarning, match="outside the posterior range"):
        result = _bf_fields(posterior, prior)
    assert_allclose(result["BF10"][0], expected, rtol=0.055)
    assert np.isnan(result["BF10"][2])
    assert "bf_status" not in result

    data = xr.DataTree.from_dict(
        {
            "/posterior": xr.Dataset({"effect": (("chain", "draw"), posterior[None, :, 1])}),
            "/prior": xr.Dataset({"effect": (("chain", "draw"), prior[None, :, 1])}),
        }
    )
    with pytest.warns(UserWarning, match="outside the posterior range"):
        native = bayes_factor(data, "effect")
    for kind in ("BF10", "BF01"):
        value = (
            native["effect"][kind] if isinstance(native, dict) else native.effect.sel(bf_type=kind)
        )
        assert result[kind][1] == float(value)


def test_spike_and_slab_native_prior_and_posterior_odds(monkeypatch):
    model = tirt_dif_model("spike_and_slab", prior_options={"inclusion_prob": 0.25, "slab_sd": 0.4})
    for plan in model.prepared.parameters.person_effect_regressions:
        (metadata,) = plan.dif_priors.values()
        assert metadata.family == "spike_and_slab" and metadata.inclusion_probability == 0.25
    native = model.build()
    assert sum(rv.name.endswith("_included") for rv in native.free_RVs) == 2
    assert sum(rv.name.endswith("_slab") for rv in native.free_RVs) == 2

    samples = _prior_as_samples(model)
    coefficients = samples.posterior.regression_coefficient.values
    model.attach_samples(samples)
    result = model.dif_summary({"site": ("A", "B")}, bayes_factor=True)
    base = model.dif_summary({"site": ("A", "B")})
    assert result.columns.tolist() == [
        *base.columns,
        "BF10",
        "BF01",
        "bf_status",
        "inclusion_probability",
        "bf_scale",
    ]
    filtered = model.dif_summary({"site": ("A", "B")}, bayes_factor=True, significant_only=True)
    assert filtered.empty
    pd.testing.assert_frame_equal(filtered, result.loc[result.detected].reset_index(drop=True))
    probability = np.mean(coefficients != 0, axis=(0, 1))
    assert_allclose(probability, 0.25, atol=0.035)
    assert_allclose(result.inclusion_probability, probability)
    assert_allclose(result.BF10, (probability / (1 - probability)) * 3)
    assert_allclose(result.BF10 * result.BF01, 1)

    monkeypatch.setitem(model.prepared.parameters.__dict__, "person_effect_pools", {})
    empty = model.dif_summary({"site": ("A", "B")}, bayes_factor=True)
    assert empty.empty
    assert empty.columns.equals(result.columns)

    edge = _spike_evidence(np.column_stack([np.zeros(80), np.r_[1, np.zeros(79)]]), 0.25)
    assert edge["bf_status"].tolist() == ["indicator_state_unobserved", "few_indicator_draws"]
    assert np.isnan(edge["BF10"][0])
    assert_allclose(edge["BF10"][1], 3 / 79)


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
@pytest.mark.parametrize("fixed", [False, True])
def test_integer_baseline_dif_preserves_fractional_offsets(dtype, fixed):
    model = tirt_dif_model("laplace", prior_options={"b": 0.4})
    people = pd.DataFrame(dict(person_id=range(12), x=[-1, 1] * 6))
    model.add_dif_terms(
        ["fc.loading_magnitude", "fc.thresholds"],
        person_data=people,
        formula="x",
        prior=pm.Normal.dist(),
    )
    draws = _prior_as_samples(model, draws=100).posterior.to_dataset().copy(deep=True)
    for name in ("loading", "threshold"):
        draws[name] = xr.ones_like(draws[name], dtype=dtype)
    # Keep zero in the sampled range for KDE while the central interval excludes it.
    effect = norm.ppf((np.arange(100) + 0.5) / 100, loc=0.5, scale=0.25)
    for plan in model.prepared.parameters.regressions:
        offset = effect if plan.formula == "site" else np.full(100, 0.125)
        draws.regression_coefficient.values[0, :, plan.coefficient_entries.ravel()] = offset
    model.attach_samples(xr.DataTree.from_dict({"posterior": draws}))
    if fixed:
        model.idata["fixed_parameters"] = draws[["loading", "threshold"]].isel(
            chain=0, draw=0, drop=True
        )
    options = dict(at={"x": 1}, prob=0.8)
    direct = model.dif_summary({"site": ("A", "B")}, **options)
    reverse = model.dif_summary({"site": ("B", "A")}, **options)
    assert len(direct) == 3 and direct.detected.all()
    for row in direct.itertuples():
        if row.parameter == "loading":
            baseline, compared = np.exp(0.125), np.exp(effect + 0.125)
        else:
            baseline, compared = 1.125, 1.125 + effect
        diff = compared - baseline
        assert_allclose(
            [row.reference_mean, row.compared_mean, row.mean],
            [baseline, compared.mean(), diff.mean()],
        )
        assert_allclose([row.lower, row.upper], np.quantile(diff, [0.1, 0.9]))
    assert_allclose(direct[["mean", "lower", "upper"]], -reverse[["mean", "upper", "lower"]])
    if not fixed:
        evidence = model.dif_summary(
            {"site": ("A", "B")}, **options, bayes_factor=True, prior_draws=200, random_seed=42
        )
        pd.testing.assert_frame_equal(evidence[direct.columns], direct)
        assert np.isfinite(evidence.BF10).all()
        assert_allclose(evidence.BF10 * evidence.BF01, 1)


@pytest.mark.parametrize("crossed", [False, True])
def test_dif_profiles_keep_boolean_and_integer_levels_distinct(crossed):
    model = mixed_model()
    people = pd.DataFrame(dict(person_id=[1, 2], site=[False, True], language=["en", "fr"]))
    groups = [("site", "language")] if crossed else "site"
    model.add_dif_terms("items.loading_magnitude", person_data=people, groups=groups)
    model.add_dif_terms(
        "items.intercept", person_data=people.assign(site=pd.Categorical([0, 1])), groups=groups
    )
    point = workflow_point(model)
    point.regression_coefficient.values[:] = 0.5
    supplied_posterior(model, point, inference_method="mcmc")
    result = model.dif_summary()
    assert len(result) == 3
    for row in result.itertuples():
        is_loading = row.parameter == "loading"
        low, high = (False, True) if is_loading else (0, 1)
        if crossed:
            assert row.reference[1] == "en" and row.compared[1] == "fr"
        actual = (row.reference[0], row.compared[0]) if crossed else (row.reference, row.compared)
        assert actual == (low, high) and all(type(v) is type(low) for v in actual)
        assert_allclose(row.mean, np.expm1(0.5) if is_loading else 0.5)


@pytest.mark.parametrize("law", ["laplace", "pairwise_l1"])
def test_bf_rejects_divergent_marginal_density_at_zero(law):
    for prior in (pm.HalfCauchy.dist(1), pm.InverseGamma.dist(alpha=0.75, beta=2)):
        model = tirt_dif_model(law, prior_options={"strength_prior": prior})
        assert all(
            not plan.dif_strength.finite_mean for plan in model.prepared.parameters.regressions
        )
        model.attach_samples(_prior_as_samples(model, draws=80))
        assert len(model.dif_summary()) == 3
        with pytest.raises(ValueError, match="finite.*density"):
            model.dif_summary(bayes_factor=True, prior_draws=100, random_seed=8)
    # For two groups both difference laws have density E[lambda]/2 at zero.
    model = tirt_dif_model(law, prior_options={"strength_prior": pm.Gamma.dist(alpha=4, beta=2)})
    model.attach_samples(_prior_as_samples(model, draws=400))
    evidence = model.dif_summary(bayes_factor=True, prior_draws=800, random_seed=8)
    assert np.isfinite(evidence.BF10).all()
    prior = pm.draw(model.build()["regression_coefficient"], draws=16000, random_seed=48)
    contrast = prior[:, 0] * (np.sqrt(2) if law == "pairwise_l1" else 1)
    assert_allclose(np.mean(np.abs(contrast) < 0.025) / 0.05, (4 / 2) / 2, atol=0.12)


def test_dif_summary_uses_common_baseline_and_held_predictor_on_parameter_scale(formulae):
    from pyfcirt.analysis.dif import summarize_dif

    source = item_input(item_design("ab"))
    people = pd.DataFrame(
        {"person_id": ["p1", "p2", "p3", "p4"], "site": ["A", "A", "B", "B"], "x": [0, 1, 0, 1]}
    )
    source = expand_responses(source, people.person_id)
    model = fc.Model(source)
    target = ("items", "loading_magnitude")
    terms = [
        (target, fc.Regression(name, people, id="person_id", priors={"common": pm.Normal.dist()}))
        for name in ("site", "x")
    ]
    model_runtime(model).update_parameters(prepare_regressions, terms, person_effects=True)
    assert "regression_sd" not in model.prepared.parameters.layouts
    original = fc.prior_predictive(model, draws=1, random_seed=49, store=False)
    point = original.prior.dataset.isel(chain=0, draw=0, drop=True)
    site, x = model.prepared.parameters.person_effect_regressions
    coefficients = np.zeros_like(point.regression_coefficient.values)
    coefficients[site.coefficient_entries.ravel()] = [np.log(2), 0.0]
    coefficients[x.coefficient_entries.ravel()] = np.log(3)
    point = point.assign(
        regression_coefficient=point.regression_coefficient.copy(data=coefficients),
        loading=point.loading.copy(data=np.asarray([1.5, 2.0])),
    )
    supplied_posterior(model, point, inference_method="mcmc")
    summary = summarize_dif(model, contrasts={"site": ("A", "B")}, at={"x": 1.5})
    assert summary.predictor.tolist() == ["site", "site"]
    assert summary.units.tolist() == [("a",), ("b",)]
    assert summary.detected.tolist() == [True, False]
    assert_allclose(summary[["mean", "lower", "upper"]], [[4.5] * 3, [0.0] * 3])
    assert summarize_dif(model, contrasts={"site": ("A", "B")}, significant_only=True).shape[0] == 1


def test_dif_summary_encodes_only_profiles_used_by_each_target(formulae, monkeypatch):
    source = item_input(item_design("ab"))
    people = pd.DataFrame(
        {
            "person_id": list("abcdef"),
            "site": ["A", "A", "A", "A", "B", "B"],
            "language": ["en", "en", "zh", "zh", "zh", "zh"],
        }
    )
    source = expand_responses(source, people.person_id)
    model = fc.Model(source)
    model.add_dif_terms(
        "items.loading_magnitude", person_data=people, groups=[("site", "language")]
    )
    model.add_dif_terms("items.intercept", person_data=people, groups="site")
    prior = fc.prior_predictive(model, draws=3, random_seed=19, store=False)
    model.attach_samples(xr.DataTree.from_dict({"posterior": prior.prior.dataset}))

    from pyfcirt.analysis import dif

    read, tables = [], []
    coefficients = dif._coefficients
    membership = fc.PreparedData.parameter_unit_table

    def load(plan, source):
        read.append(plan.name)
        return coefficients(plan, source)

    def usage(prepared):
        tables.append(prepared)
        return membership(prepared)

    with monkeypatch.context() as patch:
        patch.setattr(dif, "_coefficients", load)
        patch.setattr(fc.PreparedData, "parameter_unit_table", usage)
        result = model.dif_summary()
        assert result.groupby("predictor").parameter.unique().map(list).to_dict() == {
            "site": ["item_intercept"],
            "site:language": ["loading"],
        }
        assert len(result) == 8

        assert len(tables) == 1
        assert len(read) == 2
        tables.clear()
        read.clear()
        selected = model.dif_summary({"site": ("A", "B")})
        assert selected.parameter.tolist() == ["item_intercept"] * 2
        assert read == [model.prepared.parameters.person_effect_regressions[1].name]
        assert len(tables) == 1
    with pytest.raises(ValueError, match="Unknown training combinations"):
        model.dif_summary({"site:language": (("A", "en"), ("B", "en"))})


def test_mixed_measurement_dif_can_share_covariates_with_theta(formulae):
    people = pd.DataFrame(
        {
            "person_id": np.arange(1, 9),
            "site": ["A", "A", "B", "B"] * 2,
            "language": ["en", "zh"] * 4,
        }
    )
    channels = []
    for source in mixed_inputs():
        original = source.responses.frame
        responses = pd.concat(
            [original[original.person_id == 1].assign(person_id=p) for p in people.person_id],
            ignore_index=True,
        )
        channels.append(replace(source, responses=replace(source.responses, frame=responses)))
    model = fc.Model().prepare(
        tuple(channels),
        regressions={"theta": fc.Regression("site", people, id="person_id")},
    )
    model.add_dif_terms(
        {
            "fc.intercept": {},
            "items.intercept": {},
            "fc.MGPPM.intercept": {"prior": "pairwise_l1"},
        },
        person_data=people,
        groups=["site", "language"],
    )
    prepared = model.prepared
    assert prepared.parameters.theta_regression.design.attrs["formula"] == "site"
    assert len(prepared.parameters.person_effect_regressions) == 4
    assert {
        target.kind
        for plan in prepared.parameters.person_effect_regressions
        for target in plan.targets
    } == {"statement_intercept", "item_intercept"}
    native = model.build()
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point()))
    with pytest.raises(ValueError, match="linearly dependent"):
        model.add_dif_terms("items.intercept", person_data=people, formula="1 + site")
    assert model.prepared is prepared and model.build() is native
