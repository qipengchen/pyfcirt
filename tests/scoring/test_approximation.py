"""Native support transforms and empirical posterior densities."""

from dataclasses import replace

import numpy as np
import pymc as pm
import pytest
import xarray as xr
from pymc.distributions.transforms import LogTransform
from pytensor.graph.traversal import ancestors
from scipy.special import expit
from scipy.stats import multivariate_normal, norm

import pyfcirt as fc
from tests.factories.inputs import pair_input
from tests.factories.scoring import attach_prior_draws, pair_responses


def test_native_correlation_transform_preserves_matrix_support():
    with pm.Model() as model:
        correlation = pm.LKJCorr("correlation", n=3, eta=2)
    samples = pm.draw(correlation, draws=24, random_seed=31)
    posterior = xr.Dataset(
        {"correlation": (("chain", "draw", "row", "column"), samples.reshape(2, 12, 3, 3))},
        coords={"chain": [3, 5], "draw": np.arange(12) + 7},
    )
    approximation = fc.PosteriorApproximation.from_idata(
        xr.DataTree.from_dict({"posterior": posterior}), model=model, var_names=["correlation"]
    )

    inputs = correlation.type()
    transform = model.rvs_to_transforms[correlation]
    forward = pm.compile([inputs], transform.forward(inputs, *correlation.owner.inputs))
    expected = np.stack([forward(value) for value in samples])
    _, mean, _ = approximation.densities["correlation"]
    np.testing.assert_allclose(mean[0], expected.mean(axis=0))

    updated = approximation.apply(model)
    factors = pm.draw(updated["correlation"], draws=20, random_seed=32)
    matrices = factors @ factors.swapaxes(-2, -1)
    np.testing.assert_allclose(np.diagonal(matrices, axis1=-2, axis2=-1), 1)
    np.testing.assert_allclose(matrices, matrices.swapaxes(-2, -1))
    assert np.all(np.linalg.eigvalsh(matrices) > 0)


def test_dependent_bounds_follow_the_native_graph():
    with pm.Model() as model:
        lower = pm.Beta("lower", 1, 4, shape=2)
        upper = pm.Truncated("upper", pm.Beta.dist(4, 1, shape=2), lower=lower, upper=1)
        theta = pm.Normal("theta")
        pm.Normal("y", (upper - lower) * theta, observed=[1.0, -0.5])
    generator = np.random.default_rng(92)
    c = generator.uniform(0.02, 0.4, (2, 30, 2))
    d = c + (1 - c) * generator.uniform(0.1, 0.9, c.shape)
    dims = ("chain", "draw", "pair")
    posterior = xr.Dataset(
        {"lower": (dims, c), "upper": (dims, d)},
        coords={"chain": [3, 5], "draw": np.arange(30) + 7},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    for missing in (posterior.drop_vars("lower"), posterior.set_coords("lower")):
        with pytest.raises(ValueError, match="Missing posterior draws for transform input 'lower'"):
            fc.PosteriorApproximation.from_idata(
                xr.DataTree.from_dict({"posterior": missing}), model=model, var_names=["upper"]
            )
    upper_only = fc.PosteriorApproximation.from_idata(idata, model=model, var_names=["upper"])
    assert upper_only.var_names == ("upper",)
    _, upper_mean, _ = upper_only.densities["upper"]
    np.testing.assert_allclose(upper_mean[0], np.log((d - c) / (1 - d)).mean(axis=(0, 1)))
    upper_model = upper_only.apply(model)
    c_only, d_only = pm.draw([upper_model["lower"], upper_model["upper"]], draws=40, random_seed=7)
    assert upper_model["lower"] in upper_model.free_RVs
    assert np.all((c_only > 0) & (d_only > c_only) & (d_only < 1))
    approximation = fc.PosteriorApproximation.from_idata(
        idata,
        model=model,
        var_names={"asymptotes": ("lower", "upper")},
        random_seed=2,
    )
    updated = approximation.apply(model)
    lower_samples, upper_samples = pm.draw(
        [updated["lower"], updated["upper"]], draws=50, random_seed=41
    )
    assert np.all((lower_samples > 0) & (upper_samples > lower_samples) & (upper_samples < 1))
    assert [rv.name for rv in model.free_RVs] == ["lower", "upper", "theta"]
    assert updated["lower"] in updated.deterministics
    (latent,) = (rv for rv in updated.free_RVs if rv.name != "theta")
    raw = np.array([-0.4, -1.2, 0.7, -0.3])
    ability = 0.3
    point = {updated.rvs_to_values[latent].name: raw, "theta": ability}
    c = expit(raw[:2])
    d = c + (1 - c) * expit(raw[2:])
    _, means, cholesky = approximation.densities["asymptotes"]
    expected = (
        multivariate_normal.logpdf(raw, mean=means[0], cov=cholesky[0] @ cholesky[0].T)
        + norm.logpdf(ability)
        + norm.logpdf([1.0, -0.5], loc=(d - c) * ability).sum()
    )
    np.testing.assert_allclose(updated.compile_logp(mode="JAX")(point), expected, atol=1e-11)


@pytest.mark.parametrize("default", [None, LogTransform()])
def test_native_override_and_label_alignment(default):
    with pm.Model(coords={"item": ["a", "b"]}) as model:
        pm.HalfNormal("scale", dims="item", default_transform=default)
    rng = np.random.default_rng(93)
    posterior = xr.Dataset(
        {"scale": (("chain", "draw", "item"), rng.lognormal(size=(2, 32, 2)))},
        coords={"chain": [1, 5], "draw": np.arange(32), "item": ["a", "b"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    with pytest.raises(ValueError, match="posterior labels differ"):
        fc.PosteriorApproximation.from_idata(
            idata.sel(item=["b", "a"]), model=model, var_names=["scale"]
        )
    with pytest.raises(ValueError, match="constrained native RV cannot disable"):
        fc.PosteriorApproximation.from_idata(
            idata, model=model, var_names=["scale"], transforms={"scale": None}
        )
    calls = []

    class TrackedLogTransform(LogTransform):
        def forward(self, value, *inputs):
            calls.append(value)
            return super().forward(value, *inputs)

    approximation = fc.PosteriorApproximation.from_idata(
        idata,
        model=model,
        var_names=["scale"],
        method="mean_field",
        transforms={"scale": TrackedLogTransform()},
    )
    assert len(calls) == 1
    assert approximation.diagnostics["kinds"]["scale"]["family"] == "mean_field"
    automatic = fc.PosteriorApproximation.from_idata(
        idata, model=model, var_names=["scale"], method="mean_field"
    )
    with pm.Model(coords=model.coords) as destination:
        pm.HalfNormal("scale", dims="item", default_transform=None)
    for fitted in (approximation, automatic):
        original = pm.draw(fitted.apply(model)["scale"], draws=15, random_seed=43)
        transferred = pm.draw(fitted.apply(destination)["scale"], draws=15, random_seed=43)
        np.testing.assert_array_equal(original, transferred)
        assert np.all(transferred > 0)
    assert destination.rvs_to_transforms[destination["scale"]] is None


def test_named_posterior_axes_are_read_in_native_order():
    coords = {"row": ["a", "b"], "column": ["c", "d"]}
    with pm.Model(coords=coords) as model:
        pm.Normal("weight", dims=("row", "column"))
    rng = np.random.default_rng(94)
    values = rng.normal(size=(2, 30, 2, 2)) + [[1, 2], [3, 4]]
    posterior = xr.Dataset(
        {"weight": (("chain", "draw", "row", "column"), values)},
        coords={"chain": [0, 1], "draw": np.arange(30), **coords},
    ).transpose("column", "draw", "chain", "row")
    fit = fc.PosteriorApproximation.from_idata(
        xr.DataTree.from_dict({"posterior": posterior}), model=model, var_names=["weight"]
    )
    np.testing.assert_allclose(fit.densities["weight"][1][0], values.mean(axis=(0, 1)).ravel())


def test_fitted_simplex_keeps_its_native_shape_and_support():
    with pm.Model() as source:
        pm.Dirichlet("probability", np.ones(3))
    with pm.Model() as destination:
        pm.Dirichlet("probability", np.ones(3), default_transform=None)
    rng = np.random.default_rng(44)
    values = rng.dirichlet([2, 3, 4], size=(2, 30))
    posterior = xr.Dataset(
        {"probability": (("chain", "draw", "category"), values)},
        coords={"chain": [0, 1], "draw": np.arange(30)},
    )
    fitted = fc.PosteriorApproximation.from_idata(
        xr.DataTree.from_dict({"posterior": posterior}), model=source, var_names=["probability"]
    )
    ((_, means, _),) = fitted.densities.values()
    log_values = np.log(values)
    centered = log_values[..., :2] - log_values.mean(axis=-1, keepdims=True)
    np.testing.assert_allclose(means[0], centered.mean(axis=(0, 1)))
    updated = fitted.apply(destination)
    draws = pm.draw(updated["probability"], draws=20, random_seed=45)
    assert draws.shape == (20, 3)
    assert np.all(draws > 0)
    np.testing.assert_allclose(draws.sum(axis=-1), 1)


def test_explicit_auto_compares_mixture_directly_on_untransformed_draws(monkeypatch):
    def unexpected_conversion(*args, **kwargs):
        pytest.fail("Untransformed variables require no conversion graph")

    monkeypatch.setattr("pyfcirt.scoring.approximation.vectorize_graph", unexpected_conversion)
    rng = np.random.default_rng(146)
    states = rng.normal(0, 0.12, (4, 128)) + np.where(np.arange(128) % 2, 4, -4)
    with pm.Model() as model:
        pm.Normal("x")
        pm.Normal("unrelated", shape=2)
    posterior = xr.Dataset(
        {"x": (("draw", "chain"), states.T)},
        coords={"chain": np.arange(4), "draw": np.arange(128)},
    )
    tree = xr.DataTree.from_dict({"posterior": posterior})
    default = fc.PosteriorApproximation.from_idata(tree, model=model, var_names=["x"])
    mixed = fc.PosteriorApproximation.from_idata(
        tree, model=model, var_names=["x"], method="auto", random_seed=32
    )
    assert default.diagnostics["requested_method"] == "mvn"
    assert not default.diagnostics["kinds"]["x"]["comparison_performed"]
    np.testing.assert_allclose(default.densities["x"][1][0], states.mean())
    assert mixed.diagnostics["kinds"]["x"]["family"] == "gmm"
    updated = mixed.apply(model)
    assert np.isfinite(updated.compile_logp()(updated.initial_point()))


def _fit_native(model, values, *, dims=(), coords=None, **options):
    chains, draws = values.shape[:2]
    posterior = xr.Dataset(
        {"x": (("chain", "draw", *dims), values)},
        coords={"chain": np.arange(chains) + 2, "draw": np.arange(draws), **(coords or {})},
    ).transpose("draw", ..., "chain")
    return fc.PosteriorApproximation.from_idata(
        xr.DataTree.from_dict({"posterior": posterior}),
        model=model,
        var_names=["x"],
        random_seed=37,
        **options,
    )


@pytest.mark.parametrize("method", ["mvn", "mean_field", "auto", "gmm"])
def test_constant_samples_cannot_acquire_fitted_variance(method):
    with pm.Model() as model:
        pm.Normal("x")
    for count in (3, 20):
        states = np.full((4, count), 0.1)
        with pytest.raises(ValueError, match="Constant"):
            _fit_native(model, states, method=method)
    for scale in (1e-8, 1.0, 1e12):
        states = scale + np.arange(80).reshape(4, 20) * np.spacing(scale)
        with pytest.raises(ValueError, match="unresolved"):
            _fit_native(model, states, method=method)
    if method in {"gmm", "auto"}:
        # Variation on the two held-out chains cannot rescue a degenerate training fit.
        states = np.random.default_rng(10).normal(size=(4, 20))
        states[:2] = 0.1
        with pytest.raises(ValueError, match="Constant"):
            _fit_native(model, states, method=method)
        # Resolved in the 40 training states, unresolved in the 80-state refit.
        states.fill(1)
        states[:2, ::2] += 100 * np.finfo(float).eps
        with pytest.raises(ValueError, match="unresolved"):
            _fit_native(model, states, method=method)


def test_standardized_joint_density_matches_empirical_moments():
    with pm.Model() as model:
        pm.Normal("x", shape=2)
    rng = np.random.default_rng(41)
    values = rng.normal(size=(4, 32, 2))
    values[..., 1] += 0.4 * values[..., 0]
    for scale, offset in (([1, 1], 0), ([2e-5, 7e4], 3)):
        states = values * scale + offset
        fit = _fit_native(model, states, dims=("entry",))
        _, means, factors = fit.densities["x"]
        covariance = np.cov(states.reshape(-1, 2).T, ddof=0)
        np.testing.assert_allclose(means[0], states.mean(axis=(0, 1)), atol=1e-12)
        np.testing.assert_allclose(
            factors[0] @ factors[0].T,
            covariance + 1e-6 * np.diag(covariance.diagonal()),
            rtol=1e-9,
        )
    for slope, offset in ((1, 0), (2, 3)):
        values[..., 1] = slope * values[..., 0] + offset
        with pytest.raises(ValueError, match="full numerical rank"):
            _fit_native(model, values, dims=("entry",))
        assert _fit_native(model, values, dims=("entry",), method="mean_field")


def test_native_apply_rejects_reversed_labels():
    coords = {"item": [1, 2], "trait": ["a", "b"]}
    dims = ("item", "trait")
    with pm.Model(coords=coords) as source:
        pm.Normal("x", dims=dims)
    values = np.random.default_rng(23).normal(size=(2, 25, 2, 2))
    fitted = _fit_native(source, values, dims=dims, coords=coords)
    for labels, axes in (([2, 1], dims), ([1.0, 2.0], dims), ([1, 2], dims[::-1])):
        with pm.Model(coords={**coords, "item": labels}) as destination:
            pm.Normal("x", dims=axes)
        before = dict(destination.named_vars)
        with pytest.raises(ValueError, match="coordinates"):
            fitted.apply(destination)
        assert dict(destination.named_vars) == before
    with pytest.raises(ValueError, match="posterior labels"):
        _fit_native(source, values, dims=dims, coords={**coords, "item": [1.0, 2.0]})
    with pm.Model(coords=coords) as compatible:
        pm.StudentT("x", nu=4, mu=10, dims=dims)
    assert fitted.apply(compatible) is not compatible


def test_native_apply_rejects_changed_support():
    states = np.random.default_rng(19).uniform(0.2, 0.8, size=(2, 30))
    with pm.Model() as source:
        pm.Normal("x")
    with pm.Model() as positive:
        pm.HalfNormal("x", default_transform=None)
    with pm.Model() as unit:
        pm.Uniform("x", lower=0, upper=1)
    with pm.Model() as widened:
        pm.Uniform("x", lower=0, upper=2)
    with pm.Model() as custom:
        pm.Uniform("x", lower=0, upper=1, default_transform=LogTransform())
    with pm.Model() as custom_widened:
        pm.Uniform("x", lower=0, upper=2, default_transform=LogTransform())
    custom_fit = _fit_native(custom, states)
    with pytest.raises(ValueError, match="support"):
        custom_fit.apply(custom_widened)
    with pm.Model() as mutable:
        upper = pm.Data("endpoint", np.array(1.0))
        pm.Uniform("x", lower=0, upper=upper)
    before = _fit_native(mutable, states)
    upper.set_value(np.array(2.0))
    with pytest.raises(ValueError, match="support"):
        before.apply(mutable)
    for transforms in (None, {"x": pm.distributions.transforms.Interval(lower=0, upper=1)}):
        for original, changed in ((source, positive), (unit, widened)):
            fit = _fit_native(original, states, transforms=transforms)
            assert fit.apply(original) is not original
            with pytest.raises(ValueError, match="support"):
                fit.apply(changed)
    with pm.Model() as dependent:
        lower = pm.Beta("lower", 1, 4)
        pm.Uniform("x", lower=lower, upper=1)
    with pm.Model() as changed:
        pm.Beta("lower", 1, 4)
        other = pm.Beta("other", 1, 4)
        pm.Uniform("x", lower=other, upper=1)
    draws = xr.Dataset(
        {"x": (("chain", "draw"), states), "lower": (("chain", "draw"), states / 4)},
        coords={"chain": [0, 1], "draw": np.arange(30)},
    )
    fit = fc.PosteriorApproximation.from_idata(
        xr.DataTree.from_dict({"posterior": draws}), model=dependent, var_names=["x"]
    )
    with pytest.raises(ValueError, match="coordinates"):
        fit.apply(changed)


def test_invalid_simplex_draws_are_rejected():
    with pm.Model() as source:
        pm.Dirichlet("x", np.ones(3))
    values = np.random.default_rng(12).dirichlet(np.ones(3), size=(2, 30))
    assert _fit_native(source, values.astype(np.float32), dims=("component",))
    values[0, 2] *= 2
    with pytest.raises(ValueError, match="round-trip"):
        _fit_native(source, values, dims=("component",))


def test_fixed_snapshot_cannot_change_fit_identity():
    source = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}))
    reference = fc.Model(source)
    graph = reference.build()
    (intercept,) = set(graph.free_RVs).intersection(ancestors([graph["statement_intercept"]]))
    attach_prior_draws(reference, [intercept.name, "covariance"], seed=61)
    fitted = reference.posterior_approximation(var_names=[intercept.name], random_seed=62)
    original = fitted.fixed_parameters
    fit_id = fitted.fit_id
    exposed = fitted.fixed_parameters
    exposed.covariance.values[:] = 0
    exposed["covariance"] = exposed.covariance + 1
    exposed.attrs["changed"] = True
    xr.testing.assert_identical(fitted.fixed_parameters, original)
    assert fitted.fit_id == fit_id
    scored = reference.score_model(
        pair_responses("new"), calibration="posterior", approximation=fitted
    )
    xr.testing.assert_identical(scored.idata.fixed_parameters.covariance, original.covariance)
    supplied = xr.Dataset({"weight": ("item", [1.0, 2.0])}, coords={"item": [5, 6]})
    replacement = replace(fitted, fixed_parameters=supplied)
    assert replacement.fit_id != fit_id
    supplied.weight.values[0] = -3
    for ds in (supplied, replacement.fixed_parameters):
        assert not np.shares_memory(ds.item.values, replacement.fixed_parameters.item.values)
    np.testing.assert_array_equal(replacement.fixed_parameters.weight, [1.0, 2.0])
