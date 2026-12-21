"""Two distribution classes sharing one successive-choice ranking calculation."""

import jax.numpy as jnp
import pymc as pm
from jax import lax

from pyfcirt.models import categorical
from pyfcirt.models.graph import keyed_loading, response_rv


def sequential_log_probs(utility, orders, membership=None):
    """Sum successive choices, then aggregate complete orders into observed events."""
    utility = jnp.asarray(utility)
    ordered = jnp.take(utility.astype(jnp.result_type(utility, 0.0)), jnp.asarray(orders), axis=-1)

    # Combine suffixes as (maximum, sum of exponentials relative to that maximum).
    # A single global shift loses small ties after an earlier winner is removed.
    def combine(left, right):
        a, total_a = left
        b, total_b = right
        peak = lax.stop_gradient(jnp.maximum(a, b))
        return peak, total_a * jnp.exp(a - peak) + total_b * jnp.exp(b - peak)

    peak, total = lax.associative_scan(
        combine, (ordered, jnp.ones_like(ordered)), axis=ordered.ndim - 1, reverse=True
    )
    # The final remaining statement is selected with probability one.
    pattern_logp = jnp.sum((ordered - peak - jnp.log(total))[..., :-1], axis=-1)
    return categorical.event_log_probs(pattern_logp, membership)


class _SequentialDistribution(pm.Distribution):
    """Share construction/binding; each concrete model supplies its endorsement law."""

    @classmethod
    def bind(cls, spec, batch, *, ability, values):
        loading = keyed_loading(values, batch) if cls.keyed else values["loading_magnitude"]
        arguments = (
            categorical.static_tensor(ability, name="theta"),
            loading,
            *(values[key] for key in cls.offset_keys),
        )
        return response_rv(
            cls.kernel,
            arguments,
            batch=batch,
            orders=batch.events.orders,
            membership=batch.events.membership,
        )

    @classmethod
    def _create(cls, *parameters, orders, membership=None, size=None, shape=None):
        size = categorical.response_size(shape=shape, size=size)
        parameters = categorical.static_tensors(*parameters)
        orders = categorical.ranking_orders(orders)
        membership = categorical.event_membership(membership, orders, name="orders")
        return response_rv(cls.kernel, parameters, orders=orders, membership=membership, size=size)

    @classmethod
    def kernel(cls, theta, *parameters, orders, membership=None):
        return sequential_log_probs(cls._utility(theta, *parameters), orders, membership)


class TwoPLRankDistribution(_SequentialDistribution):
    """Linear endorsement with successive-choice ranking events."""

    keyed = True
    offset_keys = ("intercept",)

    @classmethod
    def dist(cls, theta, loading, intercept, *, orders, membership=None, size=None, shape=None):
        return cls._create(
            theta,
            loading,
            intercept,
            orders=orders,
            membership=membership,
            size=size,
            shape=shape,
        )

    @staticmethod
    def _utility(theta, loading, intercept):
        return jnp.asarray(loading) * jnp.asarray(theta) - jnp.asarray(intercept)


class GGUMRankDistribution(_SequentialDistribution):
    """GGUM endorsement; tau retains its declared sign, without ordering or repair."""

    keyed = False
    offset_keys = ("location", "threshold")

    @classmethod
    def dist(
        cls, theta, loading, location, threshold, *, orders, membership=None, size=None, shape=None
    ):
        return cls._create(
            theta,
            loading,
            location,
            threshold,
            orders=orders,
            membership=membership,
            size=size,
            shape=shape,
        )

    @staticmethod
    def _utility(theta, loading, location, threshold):
        loading = jnp.asarray(loading)
        x = loading * (jnp.asarray(theta) - jnp.asarray(location))
        return jnp.logaddexp(x, 2 * x) - loading * threshold - jnp.logaddexp(0, 3 * x)
