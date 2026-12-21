"""Check the normalization and generation of the pairwise shrinkage prior."""

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.linalg import helmert
from scipy.stats import norm

from pyfcirt.covariates.pairwise import PairwiseL1, _conditional_log_mass, truncated_normalizer


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_two_group_pairwise_density_normalizes_and_matches_generation(cutoff):
    rv = PairwiseL1.dist(2, strength=1.2, cutoff=cutoff)
    z = pt.vector("z")
    logp = pytensor.function([z], pm.logp(rv, z), mode="JAX")

    def density(value):
        return float(np.exp(logp(np.asarray([value], dtype=z.dtype))))

    bounds = (0.0, np.inf) if cutoff is None else (0.0, cutoff / np.sqrt(2), np.inf)
    intervals = list(zip(bounds[:-1], bounds[1:], strict=True))
    integral = 2 * sum(quad(density, a, b, epsabs=1e-7)[0] for a, b in intervals)
    moment = 2 * sum(quad(lambda x: x**2 * density(x), a, b)[0] for a, b in intervals)
    draws = pm.draw(rv, draws=12_000, random_seed=32)
    assert_allclose(integral, 1, atol=5e-5)
    assert_allclose(np.mean(draws**2), moment, rtol=0.05)
    assert_allclose(draws.mean(), 0, atol=0.03)


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_named_batched_pairwise_density_is_group_permutation_invariant(cutoff):
    groups = 3
    basis = helmert(groups).T
    coords = {"trial": range(4), "contrast": range(groups - 1)}
    with pm.Model(coords=coords) as model:
        rv = PairwiseL1("offset", groups, cutoff=cutoff, dims=("trial", "contrast"))
    draws = pm.draw(rv, draws=300, random_seed=42)
    assert draws.shape == (300, 4, 2)
    assert np.isfinite(model.compile_logp(mode="JAX")(model.initial_point()))
    selected = draws[0]
    reordered = (selected @ basis.T)[:, [2, 0, 1]] @ basis
    assert_allclose(pm.logp(rv, selected).eval(), pm.logp(rv, reordered).eval(), atol=1e-6)


def test_ordinary_pairwise_spacing_rates():
    groups = 4
    strength = 1.5
    prior = PairwiseL1.dist(groups, strength=strength)
    values = pm.draw(prior, draws=12_000, random_seed=87)
    spacings = np.diff(np.sort(values @ helmert(groups), axis=-1), axis=-1)
    k = np.arange(1, groups)
    assert_allclose(spacings.mean(axis=0), 1 / (strength * k * (groups - k)), rtol=0.05)
    with pytest.raises(ValueError, match="at least two"):
        PairwiseL1.dist(1)


def test_conditional_truncated_mass_matches_independent_two_group_quadrature():
    coefficients, _ = truncated_normalizer(2, 6.0, 0.5, 0.55)
    assert not coefficients.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        coefficients[0, 0] = 0
    strength = pt.scalar("strength")
    log_mass = _conditional_log_mass(2, strength, 6.0, 0.5, 0.55)
    evaluate = pytensor.function([strength], [log_mass, pt.grad(log_mass, strength)], mode="JAX")
    for value in np.linspace(0.1, 6, 13):

        def integrand(z, strength_value=value):
            return 2 * norm.pdf(z, scale=0.55 * np.sqrt(2)) * np.exp(-strength_value * min(z, 0.5))

        mass = quad(integrand, 0, 0.5)[0] + quad(integrand, 0.5, np.inf)[0]
        derivative = -quad(lambda z: z * integrand(z), 0, 0.5)[0]
        derivative -= 0.5 * quad(integrand, 0.5, np.inf)[0]
        result = evaluate(value)
        assert_allclose(result, [np.log(mass), derivative / mass], atol=5e-5)


def test_pairwise_gradient_and_conditional_endpoint_oracles():
    cutoff, sd, upper = 0.5, 0.55, 6.0
    z, strength = pt.dvector("z"), pt.dscalar("strength")
    ordinary = pm.logp(PairwiseL1.dist(2, strength=1.2), z)
    template = PairwiseL1.dist(2, cutoff=cutoff, base_sd=sd)
    with pm.Model():
        conditional = PairwiseL1.conditioned(template, "offset", (1,), strength, upper)
    truncated = pm.logp(conditional, z)
    evaluate = pytensor.function(
        [z, strength],
        [pt.grad(ordinary, z), truncated, pt.grad(truncated, z), pt.grad(truncated, strength)],
        mode="JAX",
    )

    def penalty(value):
        return min(np.sqrt(2) * abs(value), cutoff)

    def log_mass(rate):
        def density(value):
            return 2 * norm.pdf(value, scale=sd) * np.exp(-rate * penalty(value))

        kink = cutoff / np.sqrt(2)
        return np.log(quad(density, 0, kink)[0] + quad(density, kink, np.inf)[0])

    def derivative(fn, x):
        step = 1e-5
        return (fn(x + step) - fn(x - step)) / (2 * step)

    for rate in (1.3, upper):
        mass = log_mass(rate)
        for value in (-0.8, -0.13, 0.21, 0.9):

            def log_density(x, rate=rate, mass=mass):
                return norm.logpdf(x, scale=sd) - rate * penalty(x) - mass

            grad, logp, dz, dr = evaluate([value], rate)
            assert_allclose(
                grad, derivative(lambda x: -1.2 * np.sqrt(2) * abs(x), value), atol=1e-6
            )
            assert_allclose(logp, log_density(value), atol=5e-5)
            assert_allclose(dz, derivative(log_density, value), atol=1e-6)
            assert_allclose(dr, -penalty(value) - derivative(log_mass, rate), atol=5e-5)
