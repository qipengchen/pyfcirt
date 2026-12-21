"""Shared comparison response laws and fixed-node Gaussian region integration."""

from functools import partial
from numbers import Integral

import jax.numpy as jnp
import numpy as np
import pytensor.tensor as pt
from jax import lax, vmap
from jax.nn import log_sigmoid
from jax.scipy.special import erf, erfcx, log_ndtr, ndtri_exp
from scipy.stats import qmc

from pyfcirt.models import categorical
from pyfcirt.models.graph import response_rv


def comparison_rv(
    kernel,
    arguments,
    direction,
    *,
    thresholds,
    size,
    beta,
    precision,
    categorical_arguments=None,
    checks=(),
    restriction="",
    batch=None,
    smooth=None,
    **options,
):
    """Prepare one argument set for the native likelihood and Fisher information."""
    if beta != (precision is not None):
        raise ValueError(
            "Beta comparisons require precision"
            if beta
            else "Categorical comparisons do not accept precision"
        )
    parameters = categorical.static_tensors(*arguments.values(), names=arguments)
    thresholds = categorical.static_tensor(thresholds, name="thresholds")
    parameters += (thresholds,)
    if categorical_arguments is not None:
        parameters += categorical.static_tensors(
            *categorical_arguments.values(), names=categorical_arguments
        )
    orientation = categorical.static_tensor(direction, name="direction")
    valid = pt.eq(pt.abs(orientation), 1)
    if beta:
        precision = categorical.static_tensor(precision, name="precision")
        parameters += (precision,)
        support = (precision > 0,)
        message = "; precision > 0"
    else:
        if thresholds.ndim < 1 or thresholds.type.shape[-1] < 1:
            raise ValueError("thresholds require a final ordered-boundary axis of length >= 1")
        # Binary comparisons have one boundary and no adjacent pair to order;
        # a zero-width slice lets PyTensor 3.4 fold pt.all(Alloc(False, ..., 0)) to False.
        if thresholds.type.shape[-1] > 1:
            support = (thresholds[..., 1:] > thresholds[..., :-1],)
            message = "; thresholds must be strictly increasing"
        else:
            support = ()
            message = ""
    return response_rv(
        kernel,
        parameters,
        size=size,
        batch=batch,
        beta=beta,
        smooth=smooth,
        direction=orientation if batch is None else direction,
        checks=(valid, *support, *checks),
        message="direction must be +/-1" + message + restriction,
        **options,
    )


def utility_difference(utility):
    """Read the signed contrast on the prepared two-statement axis."""
    if utility.ndim < 1 or utility.shape[-1] != 2:
        raise ValueError("Comparison utilities require a final two-statement axis")
    return utility[..., 0] - utility[..., 1]


def _link_logcdf(link, message):
    if link == "probit":
        return log_ndtr
    if link == "logit":
        return log_sigmoid
    raise ValueError(message)


def _normal_interval(lower, upper, width):
    """Integrate narrow intervals about their midpoint, including in either tail."""
    midpoint = lower + width / 2
    narrow = width * (1 + jnp.abs(midpoint)) < 0.01
    # Integrate the Gaussian Taylor series through order four relative to the
    # midpoint density. The next term scales as (width * (1 + |midpoint|))**6 / 322560.
    w = jnp.where(narrow, width, 1.0)
    m = jnp.where(narrow, midpoint, 0.0)
    mw2, w2 = (m * w) ** 2, w**2
    correction = (mw2 - w2) / 24 + (mw2**2 - 6 * mw2 * w2 + 3 * w2**2) / 1920
    local = jnp.log(w) - (m**2 + jnp.log(2 * jnp.pi)) / 2 + jnp.log1p(correction)

    # Across zero the two erf terms have opposite signs. In a single tail,
    # factor the Gaussian exponential out of the survival ratio so its log
    # uses width * (near + width / 2) even if the shifted endpoints coincide.
    crossing = (lower < 0) & (upper > 0)
    central = crossing & ~narrow
    lo = jnp.where(central, lower, -1.0)
    hi = jnp.where(central, upper, 1.0)
    root_two = jnp.sqrt(2.0)
    center = jnp.log((erf(hi / root_two) - erf(lo / root_two)) / 2)
    tail = ~crossing & ~narrow
    near = jnp.where(tail, jnp.where(lower >= 0, lower, -upper), 0.0)
    step = jnp.where(tail, width, 1.0)
    scaled = jnp.log(erfcx(near / root_two))
    ratio = jnp.log(erfcx((near + step) / root_two)) - scaled - step * (near + step / 2)
    outside = scaled - jnp.log(2.0) - near**2 / 2 + jnp.log(-jnp.expm1(ratio))
    return jnp.where(narrow, local, jnp.where(crossing, center, outside))


def interval_log_probs(thresholds, *, link="probit", contrast=0.0, multiplier=1.0):
    """Transform raw thresholds and their widths independently of the common shift."""
    thresholds = jnp.asarray(thresholds)
    factor = jnp.asarray(multiplier)[..., None]
    boundaries = (thresholds - jnp.asarray(contrast)[..., None]) * factor
    logcdf = _link_logcdf(link, "Interval link must be 'probit' or 'logit'")
    first = logcdf(boundaries[..., :1])
    last = logcdf(-boundaries[..., -1:])
    if boundaries.shape[-1] == 1:
        return jnp.concatenate((first, last), axis=-1)
    width = jnp.diff(thresholds.astype(boundaries.dtype), axis=-1) * factor
    lower, upper = boundaries[..., :-1], boundaries[..., 1:]
    if link == "logit":
        middle = log_sigmoid(upper) + log_sigmoid(-lower) + jnp.log(-jnp.expm1(-width))
    else:
        middle = _normal_interval(lower, upper, width)
    return jnp.concatenate((first, middle, last), axis=-1)


def beta_shapes(eta, precision, *, link):
    """Compute complementary Beta shapes, exposing underflow rather than clipping it."""
    dtype = jnp.result_type(eta, precision, 0.0)
    eta, precision = jnp.asarray(eta, dtype), jnp.asarray(precision, dtype)
    logcdf = _link_logcdf(link, "Beta comparison link must be 'probit' or unscaled 'logit'")
    # Only subtract the smaller shape from precision. This also preserves the
    # opposite derivative when the large tail's CDF has rounded to one.
    log_tail = logcdf(-jnp.abs(eta))
    small = jnp.sign(precision) * jnp.exp(jnp.log(jnp.abs(precision)) + log_tail)
    large = precision - small
    return jnp.where(eta < 0, small, large), jnp.where(eta < 0, large, small)


def _beta_parameters(contrast, intercept, precision, direction, *, link):
    """Apply the unscaled link to the oriented contrast minus its offset."""
    eta = jnp.asarray(direction) * (contrast - jnp.asarray(intercept))
    return beta_shapes(eta, precision, link=link)


def _require_int(value, minimum, message):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(message)


def sobol_rule(dimension, *, n_points, seed):
    """Validate a fixed-node rule before its first marginal likelihood is needed."""
    _require_int(dimension, 1, "dimension must be a positive integer")
    points_message = "n_points must be a power of two, at least 128"
    _require_int(n_points, 128, points_message)
    if n_points & (n_points - 1):
        raise ValueError(points_message)
    _require_int(seed, 0, "seed must be a nonnegative integer")
    return partial(_sobol_nodes, int(dimension), int(n_points), int(seed))


def sobol_nodes(dimension, *, n_points=4096, seed=914):
    """Prepare fixed scrambled Sobol nodes for a dimension-D Gaussian integral."""
    return sobol_rule(dimension, n_points=n_points, seed=seed)()


def _sobol_nodes(dimension, n_points, seed):
    if dimension == 1:
        return np.empty((n_points, 0), dtype=np.float64)
    nodes = qmc.Sobol(dimension - 1, scramble=True, seed=seed).random_base2(
        n_points.bit_length() - 1
    )
    if not np.all((nodes > 0) & (nodes < 1)):
        raise ValueError("Sobol nodes must be strictly inside (0, 1); choose a different seed")
    return nodes


def _open_nodes(nodes, dtype):
    """Round interior Sobol nodes inward when conversion hits a unit endpoint."""
    nodes = jnp.asarray(nodes, dtype=dtype)
    # Positive points of this 30-bit rule are at least 2**-30, exact in
    # either precision. Only the upper endpoint can be reached by rounding.
    one = jnp.asarray(1, dtype=dtype)
    return jnp.where(nodes == one, jnp.nextafter(one, 0.0), nodes)


def region_logcdf(upper, mean, covariance, *, nodes, chunk_size=128):
    """Approximate P(X <= upper) by chunked Genz conditional integration.

    Batch axes broadcast; the final axis is Gaussian dimension D. ``nodes`` has
    shape (n_points, D-1). Independent regions are vmapped, while dimensions and
    node chunks use scans so no observation-by-node-by-dimension history is kept.
    No mass floor, normalization or alternate integration backend is applied.
    """
    upper, mean, covariance = jnp.asarray(upper), jnp.asarray(mean), jnp.asarray(covariance)
    dtype = jnp.result_type(upper, mean, covariance, 0.0)
    upper, mean, covariance = upper.astype(dtype), mean.astype(dtype), covariance.astype(dtype)
    nodes = _open_nodes(nodes, dtype)
    dimension = mean.shape[-1]
    if covariance.shape[-2:] != (dimension, dimension) or upper.shape[-1] != dimension:
        raise ValueError("upper, mean and covariance must have aligned Gaussian dimensions")
    if nodes.ndim != 2 or nodes.shape[1] != dimension - 1 or nodes.shape[0] < 1:
        raise ValueError("nodes must have shape (n_points, dimension - 1)")
    _require_int(chunk_size, 1, "chunk_size must be a positive integer")
    limits = upper - mean
    if dimension == 1:
        return log_ndtr(limits[..., 0] / jnp.sqrt(covariance[..., 0, 0]))
    batch_shape = jnp.broadcast_shapes(limits.shape[:-1], covariance.shape[:-2])
    limits = jnp.broadcast_to(limits, (*batch_shape, dimension)).reshape(-1, dimension)
    chol = jnp.linalg.cholesky(covariance)
    chol = jnp.broadcast_to(chol, (*batch_shape, dimension, dimension)).reshape(
        -1, dimension, dimension
    )
    count = nodes.shape[0]
    padding = (-count) % chunk_size
    chunks = jnp.pad(nodes, ((0, padding), (0, 0)), constant_values=0.5).reshape(
        -1, chunk_size, dimension - 1
    )
    valid = (jnp.arange(count + padding) < count).reshape(-1, chunk_size)

    def integrate(limit, factor):
        def chunk_step(state, chunk):
            previous_max, total = state
            uniforms, keep = chunk
            log_uniforms = jnp.log(uniforms)

            def dimension_step(state, index):
                previous, log_weight = state
                shift = previous @ factor[index, :-1]
                mass = log_ndtr((limit[index] - shift) / factor[index, index])
                previous = previous.at[:, index].set(ndtri_exp(log_uniforms[:, index] + mass))
                return (previous, log_weight + mass), None

            initial = (
                jnp.zeros((chunk_size, dimension - 1), dtype=limit.dtype),
                jnp.zeros((chunk_size,), dtype=limit.dtype),
            )
            (previous, log_weight), _ = lax.scan(dimension_step, initial, jnp.arange(dimension - 1))
            # The last conditional mass contributes a weight but needs no draw.
            final_shift = previous @ factor[-1, :-1]
            log_weight += log_ndtr((limit[-1] - final_shift) / factor[-1, -1])
            # Padding belongs only to the final numerical chunk, never to response support.
            weights = jnp.where(keep, log_weight, -jnp.inf)
            maximum = lax.stop_gradient(jnp.maximum(previous_max, jnp.max(weights)))
            shift = jnp.where(jnp.isfinite(maximum), maximum, 0.0)
            total = total * jnp.exp(previous_max - shift) + jnp.exp(weights - shift).sum()
            return (maximum, total), None

        (maximum, total), _ = lax.scan(
            chunk_step,
            (jnp.asarray(-jnp.inf, dtype=limit.dtype), jnp.asarray(0.0, dtype=limit.dtype)),
            (chunks, valid),
        )
        # A shifted positive-weight average stays <= 1 even near certain events;
        # subtracting two separately rounded log normalizers can exceed it.
        return maximum + jnp.log(total / count)

    return vmap(integrate)(limits, chol).reshape(batch_shape)
