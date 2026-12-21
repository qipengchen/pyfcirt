"""Comparison intervals, Gaussian integration and tail derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from scipy.stats import beta, norm

from pyfcirt.models.thurstonian import tirt
from tests.reference.thurstonian import tirt_log_probs


@pytest.mark.parametrize("link", ["probit", "logit"])
@pytest.mark.parametrize("eta", [-1000.0, -30.0, 30.0, 1000.0])
def test_tirt_extreme_graded_intervals_and_gradients(link, eta):
    cuts = np.array([-0.8, 0.2, 1.1])

    def logs(theta):
        return tirt.TIRTDistribution.kernel(
            theta, jnp.ones(2), jnp.array(cuts), jnp.zeros(2), jnp.array([0.5, 0.5]), 1.0, link=link
        )

    point = jnp.array([eta, 0.0])
    expected = tirt_log_probs(eta, cuts, link)
    assert_allclose(logs(point), expected, atol=3e-9, rtol=2e-13)
    derivative = jax.jacfwd(logs)(point)
    finite = (
        tirt_log_probs(eta + 1e-4, cuts, link) - tirt_log_probs(eta - 1e-4, cuts, link)
    ) / 2e-4
    assert_allclose(derivative[:, 0], finite, atol=1e-5, rtol=3e-7)
    assert_allclose(derivative[:, 0], -derivative[:, 1], atol=1e-12)


@pytest.mark.parametrize("dtype,width", [(np.float32, 1e-8), (np.float64, 1e-17)])
@pytest.mark.parametrize("link", ["logit", "probit"])
def test_graded_narrow_intervals_keep_all_category_adjoints(dtype, width, link):
    from scipy.integrate import quad
    from scipy.stats import logistic

    law, factor = (logistic, 1.702) if link == "logit" else (norm, 1.0)
    cuts = np.array([0, width], dtype=dtype)
    ones = np.ones(2, dtype=dtype)
    tolerance = 4e-6 if dtype == np.float32 else 2e-13
    for contrast in (0.0, 2.0):
        theta = np.array([contrast, 0.0], dtype=dtype)

        def logs(t, theta=theta):
            return tirt.TIRTDistribution.kernel(theta, ones, t, 0.0, ones / 2, 1, link=link)

        left = -factor * contrast
        delta = factor * float(cuts[1])
        # Integrate on the unit interval so even a shifted sub-ulp width survives.
        middle = delta * quad(lambda u, x=left, w=delta: law.pdf(x + u * w), 0, 1)[0]
        mass = np.array([law.cdf(left), middle, law.sf(left + delta)])
        a, b = factor * law.pdf([left, left + delta])
        expected = np.array([[a, 0], [-a, b], [0, -b]]) / mass[:, None]
        assert_allclose(logs(cuts), np.log(mass), rtol=tolerance, atol=tolerance)
        for jacobian in (jax.jacfwd(logs), jax.jit(jax.jacrev(logs))):
            actual = jacobian(cuts)
            assert actual.dtype == dtype and np.isfinite(actual).all()
            assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)

    thresholds = pt.vector("thresholds", shape=(2,), dtype=np.dtype(dtype).name)
    rv = tirt.TIRTDistribution.dist(
        theta, ones, thresholds, statement_effect=ones * 0, residual_variance=ones / 2, link=link
    )
    category = pt.iscalar()
    logp = pm.logp(rv, category)
    evaluate = pytensor.function(
        [thresholds, category], [logp, pt.grad(logp, thresholds)], mode="JAX"
    )
    for k in range(3):
        value, gradient = evaluate(cuts, k)
        assert_allclose(value, np.log(mass[k]), rtol=tolerance, atol=tolerance)
        assert_allclose(gradient, expected[k], rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("link,eta,precision", [("logit", 90, 1e6), ("probit", 14, 1e8)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_beta_shapes_preserve_representable_tail_after_precision(link, eta, precision, sign):
    from scipy.special import log_expit, log_ndtr

    from pyfcirt.models.thurstonian.normal import beta_shapes

    eta *= sign
    logcdf = log_expit if link == "logit" else log_ndtr
    tails = logcdf(np.array([eta, -eta], dtype=float))
    expected = np.exp(np.log(precision) + tails)
    log_pdf = tails.sum() if link == "logit" else norm.logpdf(eta)
    slope = np.exp(np.log(precision) + log_pdf)

    def shapes(x, phi):
        return jnp.stack(beta_shapes(x, phi, link=link))

    args = (np.float32(eta), np.float32(precision))
    actual = shapes(*args)
    assert actual.dtype == np.float32 and np.all(actual > 0)
    assert_allclose(actual, expected, rtol=2e-5)
    for diff in (jax.jacfwd, jax.jacrev):
        contrast, scale = diff(shapes, argnums=(0, 1))(*args)
        assert_allclose(contrast, [slope, -slope], rtol=3e-5, atol=np.finfo(np.float32).tiny)
        # d(shape)/d(phi) itself can be below the float32 normal range.
        assert_allclose(scale, np.exp(tails), rtol=2e-5, atol=np.finfo(np.float32).tiny)
    value = 0.5
    rv = tirt.TIRTDistribution.dist(
        np.array([eta, 0], np.float32),
        np.ones(2, np.float32),
        np.float32(0),
        link="beta_" + link,
        precision=args[1],
    )
    logp = pytensor.function([], pm.logp(rv, value), mode="JAX")()
    assert_allclose(logp, beta.logpdf(value, *expected), rtol=2e-5)


@pytest.mark.parametrize("contrast", [-1000.0, 1000.0])
def test_probit_tail_preserves_width_below_shifted_ulp(contrast):
    from scipy.integrate import quad

    from pyfcirt.models.thurstonian.normal import interval_log_probs

    cuts = np.array([0.0, 1e-5], dtype=np.float32)
    width = float(cuts[1])

    # Factor out the density at the left endpoint before quadrature.
    def relative_density(u):
        return np.exp(contrast * u - u**2 / 2)

    mass = quad(relative_density, 0, width)[0]
    expected = norm.logpdf(contrast) + np.log(mass)
    derivative = np.array([-1.0, relative_density(width)]) / mass

    def logs(t):
        return interval_log_probs(t, contrast=contrast)

    assert_allclose(logs(cuts)[1], expected, atol=0.04, rtol=0)
    for diff in (jax.jacfwd, jax.jacrev):
        jacobian = diff(logs)(cuts)
        assert np.isfinite(jacobian).all()
        assert_allclose(jacobian[1], derivative, rtol=2e-5)


@pytest.mark.parametrize("link", ["probit", "logit"])
def test_graded_integer_threshold_width_uses_evaluation_dtype(link):
    from pyfcirt.models.thurstonian.normal import interval_log_probs

    cuts = np.array([-100, 100], dtype=np.int8)
    assert_allclose(
        interval_log_probs(cuts, link=link), interval_log_probs(cuts.astype(float), link=link)
    )


@pytest.mark.parametrize(
    "options", [{"dimension": 0}, {"dimension": 2, "n_points": 127}, {"dimension": 2, "seed": -1}]
)
def test_region_node_configuration_rejects_invalid_integration_requests(options):
    from pyfcirt.models.thurstonian.normal import sobol_nodes

    with pytest.raises(ValueError):
        sobol_nodes(**options)


@pytest.mark.parametrize("problem", ["covariance", "limits", "nodes", "chunk"])
def test_region_integral_rejects_misaligned_dimensions(problem):
    from pyfcirt.models.thurstonian.normal import region_logcdf

    arguments = dict(
        upper=np.zeros(2), mean=np.zeros(2), covariance=np.eye(2), nodes=np.ones((4, 1)) * 0.5
    )
    if problem == "covariance":
        arguments["covariance"] = np.eye(3)
    elif problem == "limits":
        arguments["upper"] = np.zeros(3)
    elif problem == "nodes":
        arguments["nodes"] = np.empty((0, 1))
    else:
        arguments["chunk_size"] = 0
    with pytest.raises(ValueError):
        region_logcdf(**arguments)


def test_comparison_links_match_independent_interval_and_beta_means():
    from scipy.special import expit

    from pyfcirt.models.thurstonian.normal import beta_shapes, interval_log_probs

    cuts = np.array([-2.0, 0.3, 3.0])
    expected = np.diff(np.r_[0.0, expit(cuts), 1.0])
    assert_allclose(np.exp(interval_log_probs(cuts, link="logit")), expected, atol=1e-14)
    alpha, beta = beta_shapes(cuts, 4.0, link="logit")
    assert_allclose(alpha / (alpha + beta), expit(cuts))
    for function in (interval_log_probs, lambda value, **kw: beta_shapes(value, 4.0, **kw)):
        with pytest.raises(ValueError, match="link"):
            function(cuts, link="unsupported")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("chunk_size", [7, 128, 511])
def test_near_certain_gaussian_cdf_stays_bounded_without_clipping(dtype, chunk_size):
    from pyfcirt.models.thurstonian.normal import region_logcdf, sobol_nodes

    upper = jnp.full(3, 8, dtype=dtype)
    mean = jnp.zeros(3, dtype=dtype)
    covariance = jnp.asarray(np.eye(3) * 0.65 + 0.35, dtype=dtype)
    actual = region_logcdf(
        upper,
        mean,
        covariance,
        nodes=sobol_nodes(3, n_points=128),
        chunk_size=chunk_size,
    )
    assert actual.dtype == dtype
    assert np.isfinite(actual) and actual <= 0
    assert 0 <= np.exp(actual) <= 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sobol_nodes_remain_open_in_evaluation_dtype(dtype):
    from pyfcirt.models.thurstonian.normal import _open_nodes, sobol_nodes

    raw = sobol_nodes(2, n_points=65536, seed=1207)
    assert raw.max() < 1 and raw.astype(np.float32).max() == 1
    nodes = np.asarray(_open_nodes(raw, dtype))
    assert nodes.dtype == dtype and np.all((0 < nodes) & (nodes < 1))
    unchanged = raw.astype(dtype) < 1
    np.testing.assert_array_equal(nodes[unchanged], raw.astype(dtype)[unchanged])


def test_binary_broadcast_threshold_keeps_finite_jax_and_compiled_logp():
    from pytensor.compile.mode import JAX, Mode

    from pyfcirt.models.thurstonian import gtum

    threshold = pt.vector("threshold", shape=(1,))
    broadcast = pt.alloc(threshold, 2)[:, None]
    theta = np.zeros((2, 2))
    loading = np.ones((2, 2))
    location = np.array([[1.0, -1.0], [1.0, -1.0]])
    y = np.array([1, 0])
    responses = (
        tirt.TIRTDistribution.dist(
            theta,
            loading,
            broadcast,
            statement_effect=np.zeros((2, 2)),
            residual_variance=np.full((2, 2), 0.5),
        ),
        gtum.GTUMDistribution.dist(theta, loading, location, broadcast),
    )
    modes = (
        Mode(linker="py", optimizer="fast_run"),
        "JAX",
        JAX.including("local_check_parameter_to_ninf_switch"),
    )
    for response in responses:
        logp = pm.logp(response, y).sum()
        expected = pytensor.function([threshold], logp, mode="FAST_COMPILE")(np.array([0.0]))
        for mode in modes:
            compiled = pytensor.function([threshold], logp, mode=mode)
            assert_allclose(compiled(np.array([0.0])), expected, rtol=1e-12, atol=1e-12)
