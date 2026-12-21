"""Marginal population moments from saved final nodes and frozen current-person designs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from pyfcirt.analysis.inputs import resolve_runtime, summary_source
from pyfcirt.analysis.samples import SAMPLE_AXES, SampleSource, fixed_entries
from pyfcirt.analysis.summary import SummarySpec
from pyfcirt.covariates.model import indexed_mean
from pyfcirt.models.population import PopulationFactory

if TYPE_CHECKING:
    from pyfcirt.model import Model


def _fixed_moments(prepared, nodes, selected):
    """Propagate known constraints, including cancellation of common person means."""
    groups = prepared.cohort.person_group[selected]
    present = np.unique(groups)
    means, mean_known = nodes["population_mean"]
    covariance, covariance_known = nodes["covariance"]
    trait_count = len(prepared.coords["trait"])
    person_mean = means[groups].copy()
    mean_fixed = mean_known[present].all(axis=0)
    centered_fixed = mean_fixed.copy() if len(present) > 1 else np.ones(trait_count, dtype=bool)
    if (plan := prepared.parameters.theta_regression) is not None:
        (binding,) = plan.targets
        matrix = plan.design.X.values
        rows, pools = binding.row_index[selected], binding.pool_index[selected]
        coefficients, coefficient_known = nodes["regression_coefficient"]
        for trait in range(trait_count):
            x = matrix[rows[:, trait]]
            indices = pools[:, trait]
            person_mean[:, trait] += (x * coefficients[indices]).sum(axis=-1)
            for pool in np.unique(indices):
                unknown = ~coefficient_known[pool]
                if not unknown.any():
                    continue
                weights = x * (indices == pool)[:, None]
                unknown_weights = weights[:, unknown]
                mean_fixed[trait] &= np.all(weights.mean(axis=0)[unknown] == 0)
                # A mean can round away from identical rows. Even one ULP of real
                # variation must still count as a stochastic contribution.
                centered_fixed[trait] &= np.all(unknown_weights == unknown_weights[0])
    zero = centered_fixed & np.all(person_mean == person_mean[0], axis=0)
    residual_fixed = (
        covariance_known[present].all(axis=0) if covariance.ndim == 3 else covariance_known.copy()
    )
    spread_fixed = (
        (centered_fixed[:, None] & centered_fixed[None, :]) | zero[:, None] | zero[None, :]
    )
    total_fixed = residual_fixed & spread_fixed
    sd_fixed = np.diag(total_fixed).copy()
    correlation_fixed = total_fixed & sd_fixed[:, None] & sd_fixed[None, :]
    np.fill_diagonal(correlation_fixed, True)
    return mean_fixed, sd_fixed, correlation_fixed


_MOMENT_DIMS = {
    "trait_mean": ("trait",),
    "trait_sd": ("trait",),
    "trait_correlation": ("trait", "trait_aux"),
}


def _population_nodes(source: SampleSource):
    """Restrict coefficient rows to the population plan and resolve fixed templates."""
    parameters = source.prepared.parameters
    nodes = {}
    for name in ("population_mean", "covariance", "regression_coefficient"):
        if name == "regression_coefficient" and parameters.theta_regression is None:
            continue
        value, known = fixed_entries(parameters.layouts[name], source.fixed)
        if name == "regression_coefficient":
            entries = parameters.theta_regression.coefficient_entries
            value, known = value.ravel()[entries], known.ravel()[entries]
        # Unknown reference values are zero only for evaluating invariant outputs.
        nodes[name] = np.where(known, value, 0), known
    return nodes


def _select_moments(prepared, nodes, spec: SummarySpec, grouped):
    """Label output positions and their analytical fixed masks before expanding draws."""
    indices = (
        [
            np.flatnonzero(prepared.cohort.person_group == index)
            for index in range(len(prepared.coords["population_group"]))
        ]
        if grouped
        else [np.arange(len(prepared.coords["person"]))]
    )
    for index, selected in enumerate(indices):
        if not len(selected):
            raise ValueError(
                f"Population group {prepared.coords['population_group'][index]!r} has no people"
            )
    known = [_fixed_moments(prepared, nodes, selected) for selected in indices]
    group_dims = ("population_group",) if grouped else ()
    coordinates = {dim: prepared.coords[dim] for dim in (*group_dims, "trait", "trait_aux")}
    variables = {}
    for index, (name, dims) in enumerate(_MOMENT_DIMS.items()):
        axes = (*group_dims, *dims)
        fixed = np.stack([flags[index] for flags in known]) if grouped else known[0][index]
        variables[name] = xr.DataArray(
            np.arange(fixed.size).reshape(fixed.shape),
            dims=axes,
            coords={f"{name}_fixed": (axes, fixed)},
        )
    selectors = spec.select_variables(xr.Dataset(variables, coords=coordinates)).sel(spec.coords)
    return indices, selectors


def _evaluate_moments(source: SampleSource, nodes, indices, selectors):
    """Evaluate invariant entries once and retain only requested stochastic draws."""
    prepared, posterior = source.prepared, source.posterior
    layouts = prepared.parameters.layouts
    plan = prepared.parameters.theta_regression
    fixed_positions, free_positions = {}, {}
    for name, selector in selectors.data_vars.items():
        positions = selector.values.ravel()
        mask = selector[f"{name}_fixed"].values.ravel()
        if mask.any():
            fixed_positions[name] = positions[mask]
        if not mask.all():
            free_positions[name] = positions[~mask]
    stochastic = [
        key
        for key in nodes
        if free_positions
        and not nodes[key][1].all()
        and (key != "covariance" or free_positions.keys() != {"trait_mean"})
    ]
    if stochastic and source.inference_method != "mcmc":
        raise NotImplementedError("Trait summaries require MCMC posterior samples")
    for key in stochastic:
        if key not in posterior:
            raise ValueError(f"Missing required final posterior node: {key}")
    group_index = jnp.asarray(prepared.cohort.person_group)
    if plan is not None:
        (binding,) = plan.targets
        matrix = plan.design.X.values

    def moments(positions, *values):
        final = dict(zip(nodes, values, strict=True))
        regression_mean = None
        if plan is not None:
            regression_mean = indexed_mean(
                matrix, final["regression_coefficient"], binding.row_index, binding.pool_index
            )
        person_mean, person_covariance = PopulationFactory.moments(
            group_index,
            final["population_mean"],
            final["covariance"],
            regression_mean=regression_mean,
        )
        group_moments = [
            PopulationFactory.marginal_moments(person_mean[selected], person_covariance[selected])
            for selected in indices
        ]
        grouped = dict(zip(_MOMENT_DIMS, zip(*group_moments, strict=True), strict=True))
        return tuple(jnp.stack(grouped[name]).ravel()[index] for name, index in positions.items())

    fixed_values = {}
    if fixed_positions:
        with jax.enable_x64():
            known = jax.jit(lambda *values: moments(fixed_positions, *values))(
                *(nodes[key][0] for key in nodes)
            )
        fixed_values = dict(zip(fixed_positions, known, strict=True))
    if not free_positions:
        return fixed_values, xr.Dataset()
    chain_count, draw_count = (posterior.sizes[axis] for axis in SAMPLE_AXES)
    output = {
        name: np.empty((chain_count, draw_count, len(positions)))
        for name, positions in free_positions.items()
    }
    transform = jax.jit(jax.vmap(lambda *values: moments(free_positions, *values)))
    # Keep person-by-trait/matrix intermediates bounded; retain only selected free draws.
    predictor_count = 0 if plan is None else matrix.shape[1]
    trait_count = len(prepared.coords["trait"])
    cells_per_draw = len(prepared.coords["person"]) * trait_count * (trait_count + predictor_count)
    batch_size = max(1, min(32, 262144 // cells_per_draw))
    for chain in range(chain_count):
        for start in range(0, draw_count, batch_size):
            stop = min(start + batch_size, draw_count)
            inputs = []
            for key, (value, mask) in nodes.items():
                if key in stochastic:
                    draws = posterior[key].isel(chain=chain, draw=slice(start, stop))
                    if key == "regression_coefficient":
                        (axis,) = layouts[key].dims
                        draws = draws.isel({axis: plan.coefficient_entries.ravel()})
                    batch = draws.transpose("draw", *layouts[key].dims).values
                    inputs.append(np.where(mask, value, batch.reshape(stop - start, *value.shape)))
                else:
                    inputs.append(np.broadcast_to(value, (stop - start, *value.shape)))
            with jax.enable_x64():
                transformed = transform(*inputs)
            for name, values in zip(output, transformed, strict=True):
                output[name][chain, start:stop] = np.asarray(values)
    return fixed_values, xr.Dataset(
        {name: ((*SAMPLE_AXES, f"{name}_entry"), draws) for name, draws in output.items()},
        coords={dim: posterior[dim] for dim in SAMPLE_AXES},
    )


def _summarize_moments(spec: SummarySpec, selectors, fixed_values, draws):
    columns = spec.columns(fixed=bool(fixed_values))
    if draws:
        native = spec.summarize(draws).reindex(summary=columns)
    result = {}
    for name, selector in selectors.data_vars.items():
        mask = selector[f"{name}_fixed"].values.ravel()
        table = np.full((selector.size, len(columns)), np.nan)
        if name in draws:
            table[~mask] = native[name].transpose(f"{name}_entry", "summary").values
        if name in fixed_values:
            table[mask, columns.index("mean")] = fixed_values[name]
        result[name] = xr.DataArray(
            table.reshape((*selector.shape, len(columns))),
            dims=(*selector.dims, "summary"),
            coords={**{dim: selector[dim].variable for dim in selector.dims}, "summary": columns},
        )
    return xr.Dataset(
        result, attrs=dict(target="marginal_population", reference_distribution="current_persons")
    )


def trait_summary(
    data: Model,
    *,
    idata: xr.DataTree | None = None,
    by_group: bool = False,
    ci_prob: float = 0.95,
    ci_kind: Literal["hdi", "eti"] = "hdi",
    **summary_kwargs,
) -> xr.Dataset:
    """Summarize per-draw marginal mean, SD and correlation for current people.

    The reference distribution is the current person's frozen group and covariate
    distribution. Posterior transformations precede native ArviZ statistics.
    Sample coordinates select original posterior labels before transformation.

    Args:
        data: Model supplying the current people and prepared population.
        idata: Optional sample DataTree compatible with the model.
        by_group: Compute separate marginal moments for each prepared population group.
        ci_prob: Credible interval probability.
        ci_kind: Interval type, either highest density ("hdi") or equal-tailed ("eti").
        **summary_kwargs: ArviZ options such as variable and coordinate selection.

    Returns:
        A labelled dataset with trait_mean, trait_sd and trait_correlation.

    Raises:
        TypeError: If data is not a Model, by_group is not boolean, or options have invalid types.
        ValueError: If a requested population is empty or samples or summary settings are invalid.
    """
    if type(by_group) is not bool:
        raise TypeError("by_group must be a bool")
    source = summary_source(data, resolve_runtime(data), idata)
    prepared = source.prepared
    if not len(prepared.coords["person"]):
        raise ValueError("Marginal moments require at least one current person")
    source, spec = SummarySpec.prepare(
        source, dict(summary_kwargs, ci_prob=ci_prob, ci_kind=ci_kind), fmt="xarray"
    )
    nodes = _population_nodes(source)
    grouped = by_group and bool(prepared.design.population.groups)
    indices, selectors = _select_moments(prepared, nodes, spec, grouped)
    fixed, draws = _evaluate_moments(source, nodes, indices, selectors)
    return _summarize_moments(spec, selectors, fixed, draws)
