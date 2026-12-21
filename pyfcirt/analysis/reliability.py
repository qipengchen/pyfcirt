"""Empirical score reliability and common-form Fisher integration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import xarray as xr

from pyfcirt.analysis.information import (
    FISHER_BATCH_SIZE,
    parameter_point_for_information,
    response_fisher,
)
from pyfcirt.analysis.samples import APPROXIMATE_METHODS, inference_method, posterior_samples
from pyfcirt.common.validation import has_labelled_axes, identifier, validate_seed
from pyfcirt.runtime import RuntimeOwner, model_runtime

if TYPE_CHECKING:
    from jax import Array

    from pyfcirt.data.encoding import PreparedBatch
    from pyfcirt.models.graph import ResponseBinding

_SOURCE_FIELDS = (
    "inference_method",
    "source",
    "approximate",
    "uncertainty_source",
    "parameterization",
)


def empirical_reliability(
    mean: xr.DataArray, variance: xr.DataArray, *, method="ratio"
) -> xr.Dataset:
    """Use V/(V+U) or 1-U/V with score sample variance V and mean posterior variance U."""
    if method not in {"ratio", "subtraction"}:
        raise ValueError("method must be 'ratio' or 'subtraction'")
    for name, value in (("mean", mean), ("variance", variance)):
        if not isinstance(value, xr.DataArray) or set(value.dims) not in (
            {"person"},
            {"person", "trait"},
        ):
            raise ValueError(f"{name} requires person and optionally trait dimensions")
        if not has_labelled_axes(value, value.dims):
            raise ValueError(f"{name} requires nonempty unique coordinates")
        if value.dtype.kind not in "iuf" or not np.isfinite(value.values).all():
            raise ValueError(f"{name} must contain finite real, non-boolean values")
    if set(mean.dims) != set(variance.dims):
        raise ValueError("mean and variance must have identical dimensions and labels")
    for dim in mean.dims:
        if (
            len(mean[dim]) != len(variance[dim])
            or not mean.get_index(dim).isin(variance.get_index(dim)).all()
        ):
            raise ValueError(f"mean and variance have different {dim} labels")
    variance = variance.sel({dim: mean[dim] for dim in mean.dims}).transpose(*mean.dims)
    if mean.sizes["person"] < 2 or bool((variance < 0).any()):
        raise ValueError("Reliability requires at least two persons and nonnegative variances")
    score_variance = mean.var("person", ddof=1, keep_attrs=False)
    uncertainty = variance.mean("person", keep_attrs=False)
    denominator = score_variance + uncertainty if method == "ratio" else score_variance
    if not np.isfinite(denominator.values).all() or bool((denominator <= 0).any()):
        raise ValueError(f"{method} reliability has an undefined denominator")
    coefficient = (
        score_variance / denominator if method == "ratio" else 1 - uncertainty / denominator
    )
    source = {}
    for field in _SOURCE_FIELDS:
        if (
            field in mean.attrs
            and field in variance.attrs
            and mean.attrs[field] != variance.attrs[field]
        ):
            raise ValueError(f"mean and variance have conflicting {field} metadata")
        if field in variance.attrs or field in mean.attrs:
            source[field] = variance.attrs.get(field, mean.attrs.get(field))
    if "approximate" in source:
        if source["approximate"] not in (False, True):
            raise ValueError("approximate metadata must be a boolean or 0/1 flag")
        source["approximate"] = int(source["approximate"])
    return xr.Dataset(
        dict(
            reliability=coefficient.variable,
            score_variance=score_variance.variable,
            mean_posterior_variance=uncertainty.variable,
            n_person=xr.DataArray(mean.sizes["person"]),
        ),
        coords={name: value for name, value in mean.coords.items() if "person" not in value.dims},
        attrs={
            **source,
            "method": method,
            "formula": "V/(V+U)" if method == "ratio" else "1-U/V",
            "ddof": 1,
            "weighting": "unweighted",
        },
    )


def reliability(
    model: RuntimeOwner, *, method="ratio", person_ids: Sequence | None = None
) -> xr.Dataset:
    """Summarize genuine theta samples, including explicitly sourced approximate samples."""
    posterior = posterior_samples(model.idata)
    provenance = inference_method(model.idata)
    if "theta" not in posterior or set(posterior.theta.dims) != {
        "chain",
        "draw",
        "person",
        "trait",
    }:
        raise ValueError("posterior must contain final theta(chain,draw,person,trait)")
    theta = posterior.theta
    if person_ids is not None:
        if isinstance(person_ids, (str, bytes)) or not isinstance(
            person_ids, Sequence | np.ndarray
        ):
            raise TypeError("person_ids must be an ordered sequence")
        labels = tuple(identifier(value, "person_ids") for value in person_ids)
        positions = theta.get_index("person").get_indexer(labels)
        if len(set(labels)) != len(labels) or (positions < 0).any():
            raise ValueError("person_ids contains duplicate or unknown persons")
        theta = theta.isel(person=positions)
    if theta.sizes["chain"] * theta.sizes["draw"] < 2:
        raise ValueError("Reliability requires at least two posterior states")
    if theta.dtype.kind not in "iuf" or not np.isfinite(theta.values).all():
        raise ValueError("Final theta samples must be finite real values")
    mean = theta.mean(("chain", "draw"))
    variance = theta.var(("chain", "draw"), ddof=1)
    source = {
        field: posterior.attrs.get(field, model.idata.attrs.get(field))
        for field in _SOURCE_FIELDS
        if field not in {"inference_method", "approximate"}
        and (field in posterior.attrs or field in model.idata.attrs)
    }
    source["inference_method"] = provenance
    source["approximate"] = provenance in APPROXIMATE_METHODS
    mean.attrs, variance.attrs = source, source.copy()
    return empirical_reliability(mean, variance, method=method)


@dataclass(frozen=True, slots=True)
class _SobolRule:
    """Validated settings shared by the nested integration and its reported provenance."""

    points: int
    refine_points: int
    scrambles: int
    random_seed: int
    chunk_size: int

    @classmethod
    def validated(cls, points, refine_points, scrambles, random_seed, chunk_size) -> _SobolRule:
        for name, value in (("points", points), ("refine_points", refine_points)):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 2
                or value & (value - 1)
            ):
                raise ValueError(f"{name} must be a power of two >=2")
        if refine_points <= points:
            raise ValueError("refine_points must exceed points")
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (scrambles, chunk_size)):
            raise TypeError("scrambles and chunk_size must be integers")
        if scrambles < 2 or chunk_size < 1:
            raise ValueError("Use at least two scrambles and a positive chunk_size")
        return cls(
            int(points),
            int(refine_points),
            int(scrambles),
            validate_seed(random_seed, allow_none=False),
            int(chunk_size),
        )


def _eligible_population(prepared, point):
    population = prepared.parameters.population
    if population.regression_name is not None or len(population.groups) > 1:
        raise NotImplementedError(
            "Information reliability does not integrate covariate/group populations"
        )
    # Slots already exclude anchored entries and effects outside the answered form.
    if any(slot.effects for batch in prepared.batches for slot in batch.slots):
        raise NotImplementedError(
            "Information reliability does not integrate respondent-level DIF effects"
        )
    if any("person" in block.dims for block in prepared.parameters.blocks):
        raise NotImplementedError("Use posterior reliability for individual nuisance effects")
    if prepared.has_composite_rank:
        raise NotImplementedError(
            "Pairwise composite information is not joint ranking Fisher information"
        )
    theta_hat = jnp.asarray(point.theta.values)
    n_persons, n_traits = theta_hat.shape
    if n_persons < 2:
        raise ValueError("Information reliability requires at least two persons")
    covariance = jnp.asarray(point["covariance"].values).reshape(n_traits, n_traits)
    if bool(jnp.any(point["population_mean"].values != 0)):
        raise NotImplementedError(
            "Information reliability currently requires a zero-mean population"
        )
    return theta_hat, covariance


@dataclass(frozen=True, slots=True)
class AnsweredForm:
    """Observed information and one aligned set of common rows for population integration."""

    empirical_information: Array
    components: tuple[tuple[ResponseBinding[PreparedBatch], np.ndarray, tuple[Array, ...]], ...]

    @classmethod
    def align(cls, bindings, point, theta_hat, chunk_size) -> AnsweredForm:
        n_persons, n_traits = theta_hat.shape
        components, empirical_information = [], jnp.zeros((n_persons, n_traits, n_traits))
        for response, parameters in bindings.iter_response_parameters(point):
            batch = response.batch
            # Each batch uses one unit. Match its statement rows within each person's form.
            order = np.lexsort((*batch.statement.T[::-1], batch.person))
            counts = np.bincount(batch.person, minlength=n_persons)
            selections = np.split(order, np.cumsum(counts[:-1]))
            first = selections[0]
            # The existing batch defines support. Compare actual prepared rows, without
            # inventing a common form or filling comparisons absent for any person.
            if not len(first) or any(
                len(indices) != len(first)
                or not np.array_equal(batch.statement[indices], batch.statement[first])
                for indices in selections[1:]
            ):
                raise ValueError("All persons must have the same actual answered form")
            ability = theta_hat[jnp.asarray(batch.person[:, None]), jnp.asarray(batch.trait)]
            matrices, _, _ = response_fisher(
                response, ability, parameters, n_traits=n_traits, chunk_size=chunk_size
            )
            empirical_information = empirical_information.at[batch.person].add(matrices)
            selected = tuple(
                value[jnp.asarray(first)] if value.ndim else value for value in parameters
            )
            components.append((response, batch.trait[first], selected))
        if not components:
            raise ValueError("Information reliability requires an answered form")

        return cls(empirical_information, tuple(components))

    def information(self, ability, chunk_size):
        """Evaluate the same heterogeneous response components at every population point."""
        n_traits = ability.shape[1]
        count = len(ability)
        total = jnp.zeros((count, n_traits, n_traits))
        for response, traits, parameters in self.components:
            rows = len(traits)
            aligned = tuple(
                jnp.broadcast_to(value, (count, *value.shape)).reshape(
                    count * rows, *value.shape[1:]
                )
                if value.ndim
                else value
                for value in parameters
            )
            indices = jnp.tile(jnp.asarray(traits), (count, 1))
            grid = ability[:, traits].reshape(count * rows, traits.shape[-1])
            matrices, _, _ = response_fisher(
                response,
                grid,
                aligned,
                n_traits=n_traits,
                trait_index=indices,
                chunk_size=chunk_size,
            )
            total += matrices.reshape(count, rows, n_traits, n_traits).sum(axis=1)
        return total


def _conditional_variances(information, precision):
    # Invert the full precision matrix before taking trait-specific variances.
    variance = jnp.diagonal(jnp.linalg.inv(information + precision), axis1=-2, axis2=-1)
    if not bool(jnp.isfinite(variance).all()) or bool(jnp.any(variance < 0)):
        raise ArithmeticError("Information covariance is nonfinite or has a negative variance")
    return variance


def _sobol_variances(form: AnsweredForm, covariance, precision, rule: _SobolRule):
    """Share each scrambled rule's prefix across both resolutions, even across chunks."""
    from jax.scipy.special import ndtri
    from scipy.stats import qmc

    n_traits = covariance.shape[0]
    high, low = jnp.zeros((rule.scrambles, n_traits)), jnp.zeros((rule.scrambles, n_traits))
    factor = jnp.linalg.cholesky(covariance)
    for scramble in range(rule.scrambles):
        uniforms = qmc.Sobol(
            n_traits, scramble=True, seed=rule.random_seed + scramble
        ).random_base2(rule.refine_points.bit_length() - 1)
        population = ndtri(jnp.asarray(uniforms)) @ factor.T
        for start in range(0, rule.refine_points, rule.chunk_size):
            ability = population[start : start + rule.chunk_size]
            variance = _conditional_variances(form.information(ability, rule.chunk_size), precision)
            high = high.at[scramble].add(variance.sum(axis=0))
            if start < rule.points:
                low = low.at[scramble].add(variance[: rule.points - start].sum(axis=0))
    return high / rule.refine_points, low / rule.points


def information_reliability(
    model: RuntimeOwner,
    *,
    draw=None,
    points=4096,
    refine_points=8192,
    scrambles=2,
    random_seed=42,
    chunk_size=FISHER_BATCH_SIZE,
) -> xr.Dataset:
    """Approximate fixed-calibration reliability from full Fisher matrices.

    This experimental calculation uses one answered form and a zero-mean normal
    population shared by all respondents. Integration reuses the measurement kernels.

    Args:
        model: Model with MCMC posterior draws.
        draw: Optional (chain label, draw label) pair. Defaults to the posterior mean.
        points: Initial number of Sobol points per scramble, a power of two.
        refine_points: Larger power-of-two point count for refinement.
        scrambles: Number of independent Sobol scrambles, at least two.
        random_seed: Nonnegative integer seed for the scrambles.
        chunk_size: Maximum batch size for Fisher evaluation and population integration.

    Returns:
        A dataset with empirical and marginal reliability by trait and integration diagnostics.

    Raises:
        TypeError: If scrambles or chunk_size is not an integer.
        ValueError: If settings, posterior samples, or answered forms are invalid.
        NotImplementedError: If the posterior or model structure is unsupported, including
            covariate populations, multiple groups, respondent DIF, individual effects,
            and composite ranks.
        ArithmeticError: If the computed information covariance has invalid variances.
    """
    rule = _SobolRule.validated(points, refine_points, scrambles, random_seed, chunk_size)
    runtime = model_runtime(model)
    point = parameter_point_for_information(model, runtime, None, draw, None, mcmc=True)
    prepared = model.prepared
    theta_hat, covariance = _eligible_population(prepared, point)
    form = AnsweredForm.align(runtime.bindings, point, theta_hat, rule.chunk_size)
    precision = jnp.linalg.inv(covariance)
    empirical_variance = _conditional_variances(form.empirical_information, precision).mean(axis=0)
    score_variance = theta_hat.var(axis=0, ddof=1)
    if bool(jnp.any(score_variance + empirical_variance <= 0)):
        raise ValueError("Information reliability has an undefined denominator")
    high, low = _sobol_variances(form, covariance, precision, rule)
    prior_variance = jnp.diag(covariance)
    marginal_by_scramble = 1 - high / prior_variance
    marginal = marginal_by_scramble.mean(axis=0)
    marginal_low = 1 - low.mean(axis=0) / prior_variance
    values = dict(
        empirical=score_variance / (score_variance + empirical_variance),
        marginal=marginal,
        score_variance=score_variance,
        empirical_information_variance=empirical_variance,
        marginal_information_variance=high.mean(axis=0),
        prior_variance=prior_variance,
        marginal_low=marginal_low,
        refinement_delta=marginal - marginal_low,
        scramble_sd=marginal_by_scramble.std(axis=0, ddof=1),
    )
    return xr.Dataset(
        {
            **{name: ("trait", np.asarray(value)) for name, value in values.items()},
            "marginal_by_scramble": (("scramble", "trait"), np.asarray(marginal_by_scramble)),
        },
        coords={"trait": prepared.coords["trait"], "scramble": np.arange(rule.scrambles)},
        attrs=dict(
            method="experimental_information_based_reliability",
            inference_method="mcmc",
            covariance_formula="inverse(full_information+inverse(population_covariance))",
            marginal_formula="1-E_Normal(0,R)[V_dd(theta)]/R_dd",
            empirical_formula="Var(theta_hat,ddof=1)/(Var(theta_hat,ddof=1)+mean(V_dd))",
            parameter_point="posterior_mean" if draw is None else list(draw),
            points_per_scramble=rule.points,
            refine_points_per_scramble=rule.refine_points,
            scrambles=rule.scrambles,
            random_seed=rule.random_seed,
            chunk_size=rule.chunk_size,
            calibration_uncertainty="excluded",
            ddof=1,
            integration="nested scrambled Sobol; refinement is not a guaranteed error bound",
            common_form_units=sum(len(traits) for _, traits, _ in form.components),
        ),
    )
