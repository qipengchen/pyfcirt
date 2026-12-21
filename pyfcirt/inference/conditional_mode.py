"""Regional normal proposals and native independence-MH for explicit scalar blocks.

Arrays represent conditionally independent scalar blocks, not a general joint
Hessian. Callers establish separability, regional concavity and tail coverage.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm

_TAIL_WEIGHT = 0.1


class ModeProposal(NamedTuple):
    """A normalized, untruncated normal mixture in the actual updated coordinates."""

    centers: jax.Array
    scales: jax.Array
    log_weights: jax.Array
    breakpoints: jax.Array
    invalid_regions: jax.Array

    @classmethod
    def from_target(
        cls,
        logdensity,
        *,
        breakpoints,
        search_bounds,
        tail_location,
        tail_scale,
        iterations: int = 31,
    ):
        """Reuse regional mode/curvature search and explicit normal tail defense.

        The target returns one scalar log density per independent block. Its
        current coordinate is not an input to this construction. Runtime arrays
        must obey the caller's validated search and defense contracts.
        """
        dtype = jnp.result_type(tail_location, tail_scale, *search_bounds, breakpoints, 1.0)
        mean, sigma, lower, upper = jnp.broadcast_arrays(
            *(
                jnp.asarray(value, dtype=dtype)
                for value in (tail_location, tail_scale, *search_bounds)
            )
        )
        mean_col = mean[..., None]
        breakpoints = jnp.asarray(breakpoints, dtype=dtype)
        knots = jnp.sort(jnp.broadcast_to(breakpoints, (*mean.shape, breakpoints.shape[-1])))
        low = jnp.concatenate([jnp.full_like(mean_col, -jnp.inf), knots], axis=-1)
        high = jnp.concatenate([knots, jnp.full_like(mean_col, jnp.inf)], axis=-1)
        left, right = jnp.maximum(low, lower[..., None]), jnp.minimum(high, upper[..., None])
        nonempty = (left < right) & jnp.isfinite(left) & jnp.isfinite(right)
        left, right = (
            jnp.where(nonempty, left, mean_col),
            jnp.where(nonempty, right, mean_col),
        )
        # Probe inside each region: derivatives at an absolute-value knot may
        # use the other side's convention. Empty regions never contribute mass.
        left, right = jnp.nextafter(left, right), jnp.nextafter(right, left)
        gradient = jax.grad(lambda value: jnp.sum(logdensity(value)))
        derivative = jax.vmap(gradient, in_axes=-1, out_axes=-1)

        def curvature(value):
            # For separable blocks Hessian-times-ones is the diagonal. This
            # avoids allocating a block-count by block-count Hessian.
            return -jax.jvp(gradient, (value,), (jnp.ones_like(value),))[1]

        def bisect(bounds, unused):
            lo, hi = bounds
            middle = (lo + hi) / 2
            positive = derivative(middle) > 0
            return (jnp.where(positive, middle, lo), jnp.where(positive, hi, middle)), None

        (lo, hi), _ = jax.lax.scan(bisect, (left, right), xs=None, length=iterations)
        center = jnp.where(
            derivative(left) <= 0,
            left,
            jnp.where(derivative(right) >= 0, right, (lo + hi) / 2),
        )
        value = jax.vmap(logdensity, in_axes=-1, out_axes=-1)(center)
        precision = jax.vmap(curvature, in_axes=-1, out_axes=-1)(center)
        valid = nonempty & jnp.isfinite(value) & jnp.isfinite(precision) & (precision > 0)
        scales = 1 / jnp.sqrt(jnp.where(valid, precision, 1))
        raw_weights = jnp.where(valid, value + jnp.log(scales), -jnp.inf)
        has_regions = jnp.any(valid, axis=-1)
        normalization = jnp.where(has_regions, logsumexp(raw_weights, axis=-1), 0)
        weights = raw_weights - normalization[..., None] + jnp.log(1 - _TAIL_WEIGHT)
        tail_weight = jnp.where(has_regions, jnp.log(_TAIL_WEIGHT), 0)[..., None]
        return cls(
            jnp.concatenate([mean_col, center], axis=-1),
            jnp.concatenate([sigma[..., None], scales], axis=-1),
            jnp.concatenate([tail_weight, weights], axis=-1),
            knots,
            nonempty & ~valid,
        )

    def sample(self, key):
        """Draw one value per explicitly independent scalar block."""
        selection, noise = jax.random.split(key)
        component = jax.random.categorical(selection, self.log_weights, axis=-1)[..., None]
        center = jnp.take_along_axis(self.centers, component, axis=-1)[..., 0]
        scale = jnp.take_along_axis(self.scales, component, axis=-1)[..., 0]
        return center + scale * jax.random.normal(noise, center.shape, dtype=center.dtype)

    def logdensity(self, value):
        """Evaluate all mixture weights and scales, without truncation or floors."""
        return logsumexp(
            self.log_weights
            + norm.logpdf(jnp.asarray(value)[..., None], self.centers, self.scales),
            axis=-1,
        )


class ModeInfo(NamedTuple):
    """Per-block correction and proposal-geometry diagnostics."""

    is_accepted: jax.Array
    acceptance_rate: jax.Array
    crossed_region: jax.Array
    invalid_proposal: jax.Array
    invalid_regions: jax.Array


def independence_step(key, value, *, logdensity, proposal: ModeProposal):
    """Correct a fixed proposal against the actual scalar/separable graph target.

    Reuse the acceptance calculation inside BlackJAX's independent MH. Evaluate
    separable targets once as vectors, then vmap only the native accept/reject
    primitive; do not replicate the whole observation graph for every block.
    """
    # Importing BlackJAX selects a device, so defer it until the transition is used.
    from blackjax.mcmc.proposal import safe_energy_diff, static_binomial_sampling

    sample_key, accept_key = jax.random.split(key)
    value = jnp.asarray(value, dtype=proposal.centers.dtype)
    candidate = proposal.sample(sample_key)
    previous_logp = logdensity(value)
    candidate_logp = logdensity(candidate)

    previous_proposal = proposal.logdensity(value)
    candidate_proposal = proposal.logdensity(candidate)
    # A target of -inf is an ordinary support rejection. A nonfinite current
    # state or proposal density invalidates the correction for this block.
    invalid = (
        ~jnp.isfinite(value)
        | ~jnp.isfinite(previous_logp)
        | ~jnp.isfinite(previous_proposal)
        | ~jnp.isfinite(candidate)
        | ~jnp.isfinite(candidate_proposal)
        | jnp.isnan(candidate_logp)
        | jnp.isposinf(candidate_logp)
    )
    ratio = safe_energy_diff(
        -previous_logp - candidate_proposal,
        -candidate_logp - previous_proposal,
    )
    updated, (accepted, probability, _) = jax.vmap(static_binomial_sampling)(
        jax.random.split(accept_key, value.size),
        jnp.where(invalid, -jnp.inf, ratio).reshape(-1),
        value.reshape(-1),
        candidate.reshape(-1),
    )
    accepted, probability = accepted.reshape(value.shape), probability.reshape(value.shape)
    crossed = jnp.sum(value[..., None] >= proposal.breakpoints, axis=-1) != jnp.sum(
        candidate[..., None] >= proposal.breakpoints, axis=-1
    )
    return updated.reshape(value.shape), ModeInfo(
        accepted,
        probability,
        accepted & crossed,
        invalid,
        jnp.sum(proposal.invalid_regions, axis=-1),
    )
