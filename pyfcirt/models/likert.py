"""Native single-item distributions with one shared graph and binding workflow."""

import jax.numpy as jnp
import pymc as pm
import pytensor.tensor as pt
from jax.nn import log_softmax, softplus

from pyfcirt.models import categorical
from pyfcirt.models.graph import response_rv


def _zero_baseline_constraint(value, name):
    if value.ndim < 1 or value.type.shape[-1] < 2:
        raise ValueError(f"{name} requires a final category axis of length >= 2")
    return (pt.eq(value[..., 0], 0),), f"{name} must start at zero"


class _ItemDistribution(pm.Distribution):
    """Share node construction and coordinates, without branching on model names."""

    @classmethod
    def bind(cls, spec, batch, *, ability, values):
        arguments = (ability, *(values[key] for key in cls.parameter_keys))
        return response_rv(cls.kernel, arguments, batch=batch)

    @classmethod
    def _dist(cls, *parameters, size=None, shape=None):
        size = categorical.response_size(shape=shape, size=size)
        parameters = categorical.static_tensors(*parameters)
        conditions, message = cls._constraints(*parameters)
        return response_rv(cls.kernel, parameters, size=size, checks=conditions, message=message)


class DichotomousIRTDistribution(_ItemDistribution):
    """One 1--4PL law; the prepared layout fixes unused loading/asymptote entries."""

    parameter_keys = ("loading_magnitude", "intercept", "lower_asymptote", "upper_asymptote")

    @classmethod
    def dist(cls, theta, loading, intercept, *, lower=0.0, upper=1.0, size=None, shape=None):
        """Intercept is subtracted from the trait dot product; it is not difficulty."""
        return cls._dist(theta, loading, intercept, lower, upper, size=size, shape=shape)

    @staticmethod
    def kernel(theta, loading, intercept, lower, upper):
        eta = jnp.sum(jnp.asarray(theta) * jnp.asarray(loading), axis=-1) - intercept
        lower, upper = jnp.asarray(lower), jnp.asarray(upper)

        def log_probability(base, limit, logit):
            # P = base * sigmoid(-logit) + limit * sigmoid(logit). Factor
            # out the latter sigmoid at zero to retain the one-sided derivative.
            boundary = base == 0
            interior = jnp.logaddexp(
                jnp.log(jnp.where(boundary, 1.0, base)) - softplus(logit),
                jnp.log(limit) - softplus(-logit),
            )
            # At extreme fixed endpoints the odds can overflow even though
            # the log probability and its ability derivative remain finite.
            finite_odds = -logit < jnp.log(jnp.finfo(jnp.result_type(logit, 0.0)).max)
            odds = jnp.exp(jnp.where(boundary & finite_odds, -logit, 0.0))
            endpoint = jnp.log(jnp.where(finite_odds, limit + base * odds, limit))
            return jnp.where(boundary, endpoint - softplus(-logit), interior)

        no = log_probability(1 - upper, 1 - lower, -eta)
        yes = log_probability(lower, upper, eta)
        return jnp.stack((no, yes), axis=-1)

    @staticmethod
    def _constraints(theta, loading, intercept, lower, upper):
        return (lower >= 0, lower < upper, upper <= 1), "0 <= lower < upper <= 1"


class GPCMDistribution(_ItemDistribution):
    """Unordered category intercepts with an exact zero baseline."""

    parameter_keys = ("loading_magnitude", "category_intercept")

    @classmethod
    def dist(cls, theta, loading, category_intercept, *, size=None, shape=None):
        return cls._dist(theta, loading, category_intercept, size=size, shape=shape)

    @staticmethod
    def kernel(theta, loading, category_intercept):
        eta = jnp.sum(jnp.asarray(theta) * jnp.asarray(loading), axis=-1)
        category_intercept = jnp.asarray(category_intercept)
        logits = eta[..., None] * jnp.arange(category_intercept.shape[-1]) + category_intercept
        return log_softmax(logits, axis=-1)

    @staticmethod
    def _constraints(theta, loading, intercept):
        return _zero_baseline_constraint(intercept, "category_intercept")


class GGUMDistribution(_ItemDistribution):
    """Distance GGUM with signed locations and freely estimated step parameters."""

    parameter_keys = ("loading_magnitude", "location", "threshold")

    @classmethod
    def dist(cls, theta, loading, location, threshold, *, size=None, shape=None):
        return cls._dist(theta, loading, location, threshold, size=size, shape=shape)

    @classmethod
    def kernel(cls, theta, loading, location, threshold):
        theta, loading = jnp.asarray(theta), jnp.asarray(loading)
        location, threshold = jnp.asarray(location), jnp.asarray(threshold)
        distance_squared = jnp.sum((loading * (theta - location)) ** 2, axis=-1)
        count = threshold.shape[-1]
        coefficients = (2 * count - 1) / 2 - jnp.arange(count)
        cumulative = jnp.sum(loading, axis=-1)[..., None] * jnp.cumsum(threshold, axis=-1)
        logits = cls._logcosh_sqrt(distance_squared[..., None] * coefficients**2) - cumulative
        return log_softmax(logits, axis=-1)

    @staticmethod
    def _constraints(theta, loading, location, threshold):
        return _zero_baseline_constraint(threshold, "threshold")

    @staticmethod
    def _logcosh_sqrt(squared):
        """Use the analytic series near zero; keep the unused sqrt branch finite."""
        squared = jnp.asarray(squared)
        series = squared * (0.5 + squared * (-1 / 12 + squared * (1 / 45 - 17 * squared / 2520)))
        small = squared < 1e-4
        root = jnp.sqrt(jnp.where(small, 1e-4, squared))
        # Near the switch the softplus form subtracts nearly equal slopes.
        # The half-angle identity preserves curvature there, but sinh can
        # overflow at large distances, where the softplus form is stable.
        near = root < 1.0
        half = jnp.where(near, root / 2, 0.0)
        exact = jnp.where(
            near,
            jnp.log1p(2 * jnp.sinh(half) ** 2),
            root + softplus(-2 * root) - jnp.log(2.0),
        )
        return jnp.where(small, series, exact)
