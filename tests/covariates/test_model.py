"""Conditional regression densities, gradients and parameterizations."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from pytensor.graph.replace import graph_replace
from scipy import stats

import pyfcirt as fc
from pyfcirt.covariates.model import RegressionBinding, build_regressions
from pyfcirt.data.parameters import ParameterBlock
from pyfcirt.data.prepare import prepare_regressions
from pyfcirt.models.graph import ParameterFactory
from pyfcirt.models.priors import same_prior


def conditional_layout():
    return ParameterBlock(
        binding_id=0,
        key="intercept",
        kind="item_intercept",
        component="measurement",
        entry_index=np.arange(3),
        priors={},
        dims=("entity",),
        shape=(3,),
        prior_role="base",
        prior_groups=(("base", np.arange(2)),),
        free_flat=np.array([0, 2]),
    )


@pytest.mark.parametrize("family", ["Normal", "LogNormal", "TruncatedNormal"])
def test_native_conditional_density_gradients_and_fixed_slots(family):
    mean, scale, value = pt.dvectors("mean", "scale", "value")
    bounds = {"lower": -1.0, "upper": 2.0} if family == "TruncatedNormal" else {}
    prior = getattr(pm, family).dist(mu=19, sigma=5, **bounds)
    layout = replace(conditional_layout(), priors={"base": prior})
    parameters = SimpleNamespace(
        layouts={
            layout.kind: SimpleNamespace(
                kind=layout.kind,
                dims=layout.dims,
                shape=layout.shape,
                fixed=np.array([np.nan, 7.0, np.nan]),
            )
        },
        blocks_by_kind={layout.kind: [layout]},
        regressions=(),
    )
    with pm.Model(coords={"entity": range(3)}) as graph:
        bindings = ParameterFactory(SimpleNamespace(parameters=parameters)).build(
            [layout.kind],
            regressions={
                (0, "base"): RegressionBinding(
                    conditional={
                        "family": family,
                        "link": "identity",
                        "bounds": (-1, 2) if bounds else None,
                    },
                    mean=mean,
                    scale=scale,
                    noncentered=False,
                )
            },
        )
    final = bindings[layout.kind]
    raw = graph.free_RVs[0]
    logp = pm.logp(raw, value).sum()
    evaluate = pytensor.function(
        [value, mean, scale], [logp, *pt.grad(logp, [value, mean, scale])], mode="FAST_COMPILE"
    )
    mu, sd, q = np.array([0.2, -0.4]), np.array([0.7, 1.3]), np.array([0.5, 1.2])
    residual = (np.log(q) if family == "LogNormal" else q) - mu
    dmean, dscale = residual / sd**2, residual**2 / sd**3 - 1 / sd
    dvalue = -dmean
    if family == "LogNormal":
        expected = stats.lognorm.logpdf(q, s=sd, scale=np.exp(mu))
        dvalue = -(dmean + 1) / q
    elif family == "TruncatedNormal":
        a, b = (-1 - mu) / sd, (2 - mu) / sd
        expected = stats.truncnorm.logpdf(q, a, b, loc=mu, scale=sd)
        normalizer = stats.norm.cdf(b) - stats.norm.cdf(a)
        dmean -= (stats.norm.pdf(a) - stats.norm.pdf(b)) / (sd * normalizer)
        dscale -= (a * stats.norm.pdf(a) - b * stats.norm.pdf(b)) / (sd * normalizer)
    else:
        expected = stats.norm.logpdf(q, loc=mu, scale=sd)
    actual = evaluate(q, mu, sd)
    # The native truncated-normal CDF approximation differs slightly from SciPy.
    tolerance = 2e-8 if family == "TruncatedNormal" else 1e-10
    for result, reference in zip(actual, [expected.sum(), dvalue, dmean, dscale], strict=True):
        assert_allclose(result, reference, atol=tolerance, rtol=tolerance)
    scattered = graph_replace(final, replace={raw: value})
    scatter = pytensor.function([value], scattered, mode="FAST_COMPILE")
    assert_allclose(scatter(q), [q[0], 7, q[1]])
    if family != "Normal":
        invalid = [-0.1, 1.2] if family == "LogNormal" else [-1.1, 2.1]
        assert np.isneginf(evaluate(invalid, mu, sd)[0])


@pytest.mark.parametrize("theta", [False, True])
@pytest.mark.parametrize("noncentered", [False, True])
def test_beta_and_B_use_centered_priors_unless_explicitly_noncentered(formulae, theta, noncentered):
    source = fc.ItemInput(
        {"traits": {"A": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [1, 2, 3, 4],
                    "item_id": ["a", "b", "a", "b"],
                    "response": [0, 1, 1, 0],
                }
            ),
            format="item_long",
        ),
    )
    features = pd.DataFrame(
        {
            "id": [1, 2, 3, 4] if theta else ["a", "b"],
            "x": [-3.0, -1.0, 1.0, 3.0] if theta else [-1.0, 1.0],
        }
    )
    # A single theta term can occupy the entire term-by-trait shape.
    slope_shape = (1, 1) if theta and noncentered else ()
    priors = {
        "common": pm.Normal.dist(mu=np.full(slope_shape, 0.4), sigma=np.full(slope_shape, 0.7))
    }
    if not theta:
        priors["Intercept"] = pm.Normal.dist(mu=-0.2, sigma=0.8)
    spec = fc.Regression(
        "x",
        features,
        id="id",
        priors=priors,
        parameter_residual_sd=None if theta else 0.6,
        **({"coefficient_noncentered": True} if noncentered else {}),
    )
    target = "theta" if theta else ("items", "intercept")
    defaults = prepare_regressions(
        fc.PreparedData.from_inputs(source), {target: replace(spec, priors=None)}
    ).parameters.regressions[0]
    for column, term in enumerate(defaults.design.term.values):
        expected_mu = 0.0 if term == "Intercept" else 0
        expected_sd = 1.0 if term == "Intercept" else float(1 / np.std(features.x, ddof=0))
        roles = defaults.blocks[0].prior_role_index[defaults.coefficient_positions[:, column]]
        assert all(
            same_prior(defaults.priors[role], pm.Normal.dist(mu=expected_mu, sigma=expected_sd))
            for role in roles
        )
    prepared = prepare_regressions(fc.PreparedData.from_inputs(source), {target: spec})
    plan = prepared.parameters.regressions[0]
    with pm.Model(coords=prepared.coords) as graph:
        factory = ParameterFactory(prepared)
        globals_ = factory.build(
            kind for kind in ("regression_coefficient", "regression_sd") if kind in factory.layouts
        )
        targets, _ = build_regressions(prepared.parameters.regressions, globals_)
    key = "regression_coefficient"
    assert globals_[key].name == "regression_coefficient"
    assert any("noncentered" in rv.name for rv in graph.free_RVs) is noncentered
    values = [np.full(rv.type.shape, 0.25) for rv in graph.free_RVs]
    logp = sum(pm.logp(rv, value).sum() for rv, value in zip(graph.free_RVs, values, strict=True))
    outputs = graph.replace_rvs_by_values(
        [
            globals_[key],
            targets[(plan.targets[0].binding_id, plan.targets[0].prior_role)].mean,
            logp,
        ]
    )
    evaluate = pytensor.function(
        [graph.rvs_to_values[rv] for rv in graph.free_RVs], outputs, mode="JAX"
    )
    coefficients, means, density = evaluate(*values)
    expected = np.full(plan.coefficient_positions.shape, 0.25)
    expected[:, list(plan.design.term.values).index("x")] = (
        0.4 + 0.7 * 0.25 if noncentered else 0.25
    )
    assert_allclose(coefficients.ravel()[plan.coefficient_positions], expected)
    assert_allclose(means.ravel(), (plan.design.X.values @ expected.T).ravel())
    expected_density = stats.norm.logpdf(
        0.25, loc=0 if noncentered else 0.4, scale=1 if noncentered else 0.7
    )
    if not theta:
        expected_density += stats.norm.logpdf(0.25, loc=-0.2, scale=0.8)
    assert_allclose(density, expected_density)
    if not theta and noncentered:
        assert any("centered" in rv.name and "noncentered" not in rv.name for rv in graph.free_RVs)
