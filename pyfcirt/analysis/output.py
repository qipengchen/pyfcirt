"""Read labelled samples and publish results against the prepared coordinates."""

from __future__ import annotations

import json
from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.common.validation import fixed_values_match, has_labelled_axes, identifiers
from pyfcirt.data.coordinates import select_units
from pyfcirt.data.prepare import PreparedInputs
from pyfcirt.data.validation import (
    _require_finite_real,
    align_ability,
    align_point_axes,
    validate_parameter_support,
)

if TYPE_CHECKING:
    from pyfcirt.model import Model

APPROXIMATE_METHODS = {"advi", "fullrank_advi", "map_laplace"}
SOURCE_COORDS = ("source_chain", "source_draw")
POSTERIOR_DEPENDENT_GROUPS = (
    "posterior_predictive",
    "response_probabilities",
    "response_parameters",
    "log_likelihood",
    "posterior_predictive_checks",
    "discrepancy",
    "information",
)


def prepare_output(prepared, dataset, name, *, attached=False):
    """Validate result labels and attach their prepared identities."""
    if not isinstance(dataset, xr.Dataset):
        raise TypeError(f"{name}: output must be an xarray.Dataset")
    positions = {}
    for dim in dataset.dims:
        if dim not in prepared.coords:
            continue
        message = (
            f"{dim}: sample coordinates differ from the current model"
            if attached
            else f"{name}: output coordinate {dim!r} differs from this analysis"
        )
        if dim not in dataset.coords:
            raise ValueError(message)
        if attached:
            identifiers(dataset[dim].values, f"{name}.{dim}")
        subset = (name == "log_likelihood" and dim == "obs") or (
            name in {"posterior_predictive_checks", "discrepancy"}
            and dim in {"person", "block", "item", "pair", "unit", "obs"}
        )
        if subset:
            labels = dataset.get_index(dim)
            expected = prepared.constant_data.get_index(dim)
            matches = expected.equals(labels)
            if not matches:
                positions[dim] = expected.get_indexer(labels)
                matches = labels.is_unique and np.all(positions[dim] >= 0)
        else:
            matches = np.array_equal(dataset[dim], prepared.coords[dim])
        if not matches:
            raise ValueError(message)
    return prepared.annotate_coordinates(dataset, positions=positions, require=attached)


def fixed_reference(prepared, idata=None):
    """Read the prepared fixed point, then the result tree's fixed group."""
    if (fixed := prepared.fixed_parameters) is not None:
        return fixed
    if idata is not None and (group := idata.get("fixed_parameters")) is not None:
        return group.dataset
    return None


def final_parameter_sources(prepared, layouts, fixed, posterior, sample_dims):
    """Yield final node sources in precedence order, retaining lazy labelled arrays."""
    pending = dict(layouts)
    for source, dimensions in ((fixed, ()), (posterior, sample_dims)):
        if source is None:
            continue
        selected = {name: pending.pop(name) for name in tuple(pending) if name in source}
        if selected:
            yield source, selected, dimensions
    if unresolved := sorted(
        name for name, layout in pending.items() if layout is None or len(layout.free_flat)
    ):
        raise ValueError(f"Missing required final posterior nodes: {unresolved}")
    if pending:
        yield (
            xr.Dataset(
                {
                    name: xr.DataArray(
                        layout.fixed,
                        dims=layout.dims,
                        coords={dim: prepared.coords[dim] for dim in layout.dims},
                    )
                    for name, layout in pending.items()
                }
            ),
            pending,
            (),
        )


def posterior_samples(idata, *, mcmc=False):
    """Read the posterior with its original, unique chain and draw labels."""
    if not isinstance(idata, xr.DataTree):
        raise TypeError("idata must be a DataTree")
    if "posterior" not in idata:
        raise ValueError("This operation requires standard posterior samples")
    if mcmc and idata.attrs.get("inference_method") != "mcmc":
        raise NotImplementedError("This predictive operation currently supports MCMC samples")
    posterior = idata["posterior"].to_dataset()
    if not has_labelled_axes(posterior, ("chain", "draw")):
        raise ValueError("posterior requires nonempty unique chain/draw sample labels")
    return posterior


def source_coords(values):
    return {name: values[name] for name in SOURCE_COORDS if name in values.coords}


def matches_cached_samples(values, posterior, run, cached_run):
    """Check full sample labels and provenance before reusing an output."""
    axes = ("chain", "draw")
    return (
        run is not None
        and run == cached_run
        and has_labelled_axes(values, axes)
        and all(values.indexes[axis].equals(posterior.indexes[axis]) for axis in axes)
    )


def compact_indexer(positions):
    if len(positions) and np.all(np.diff(positions) == 1):
        return slice(positions[0], positions[-1] + 1)
    return positions


def entries_by_kind(relations):
    return relations.index.to_frame(index=False).groupby("kind", sort=False).entry_index.unique()


def fixed_entries(layout, fixed):
    """Read the sole constraint template, overridden by an explicit conditioning point."""
    if fixed is not None and layout.kind in fixed:
        values = fixed[layout.kind].transpose(*layout.dims).values
        return values.astype(layout.fixed.dtype, copy=False), np.ones(layout.shape, dtype=bool)
    return layout.fixed, ~np.isnan(layout.fixed)


def response_label(value, *, separator=" > "):
    """Format a display label while keeping ambiguous typed IDs distinguishable."""
    if not isinstance(value, tuple):
        return str(value)
    parts = [part for part in value if part is not None]
    names = list(map(str, parts))
    if len(set(names)) != len(set(parts)) or any(
        operator in name for name in names for operator in (" > ", " < ")
    ):
        names = list(map(repr, parts))
    if None in value:
        best = [f"{names[0]} (best)"] if value[0] is not None else []
        worst = [f"{names[-1]} (worst)"] if value[-1] is not None else []
        return " / ".join(best + worst)
    return separator.join(names)


def response_labels(values, formatter=str):
    """Create display aliases once, preserving different values with identical text."""
    unique = values.dropna().drop_duplicates().astype(object)
    labels = unique.map(formatter)
    if not labels.is_unique:
        labels = unique.map(repr)
    return values.map(dict(zip(unique, labels, strict=True)))


def comparison_labels(values, scale):
    """Name the declared scale direction, not each respondent's observed winner."""
    separator = " > " if scale["higher_prefers"] == "first" else " < "
    return response_labels(values, lambda pair: response_label(pair, separator=separator))


def measurement_pair_labels(constant, pair_index, unit_index):
    """Use the declared comparison direction for each pair label."""
    result = np.full(len(pair_index), pd.NA, dtype=object)
    positions = np.flatnonzero(pair_index >= 0)
    paired_units = pd.Series(unit_index[positions], index=positions)
    names = constant.statement_label.values
    units = constant.attrs["units"]
    for unit, rows in paired_units.groupby(paired_units, sort=False):
        pairs, inverse = np.unique(pair_index[rows.index], return_inverse=True)
        first = constant.pair_statement_1.values[pairs]
        second = constant.pair_statement_2.values[pairs]
        labels = pd.Series(list(zip(names[first], names[second], strict=True)))
        formatted = comparison_labels(labels, units[unit]["scale"])
        result[rows.index] = formatted.to_numpy()[inverse]
    return result


def _integer_labels(values):
    return values.dtype.kind in "iu" or (
        values.dtype.kind == "O" and pd.api.types.infer_dtype(values.ravel()) == "integer"
    )


def _draw_label_choices(values, choices):
    tagged = [isinstance(value, str) and value.startswith("integer:") for value in choices]
    if any(tagged) and _integer_labels(values):
        choices = [
            int(value.removeprefix("integer:")) if large else value
            for value, large in zip(choices, tagged, strict=True)
        ]
    if not pd.Index(choices).is_unique:
        raise ValueError("Draw selections require unique coordinate labels")
    return choices


def draw_labels(coordinate: xr.DataArray, *, format_names: bool = False) -> np.ndarray | list[str]:
    """Transfer precise identities even when R cannot represent an integer directly."""
    values = coordinate.values
    if format_names:
        return [
            json.dumps(str(value), ensure_ascii=False) if isinstance(value, str) else str(value)
            for value in values
        ]
    if _integer_labels(values):
        large = (values < -(2**53 - 1)) | (values > 2**53 - 1)
        if large.any():
            values = values.astype(object)
            values[large] = [f"integer:{value}" for value in values[large]]
    return values


def select_posterior_draws(
    model: Model, variables: Sequence[str] | None, coords: Mapping[str, Sequence[Hashable]]
) -> xr.Dataset:
    """Select labelled posterior entries for clients that materialize draws."""
    samples = posterior_samples(model.idata)
    variables = list(samples.data_vars) if variables is None else variables
    if not variables or set(variables) - samples.data_vars.keys():
        raise ValueError("Select at least one known posterior variable")
    entity_axes = {"block", "item", "statement", "pair", "trait"}
    unknown = coords.keys() - (entity_axes | samples.coords.keys())
    if unknown:
        raise ValueError(f"Unknown draw coordinates: {sorted(unknown)}")

    sample_coords = {
        axis: _draw_label_choices(samples[axis].values, coords[axis])
        for axis in ("chain", "draw")
        if axis in coords
    }
    samples = samples[variables].sel(sample_coords)
    selectors = {key: labels for key, labels in coords.items() if key not in sample_coords}
    if not selectors:
        return samples

    prepared = model.prepared
    constant = prepared.constant_data
    memberships = {
        axis: entries_by_kind(
            prepared.parameter_unit_table(
                select_units(
                    constant,
                    **{f"{axis}s": _draw_label_choices(constant[axis].values, selectors[axis])},
                )
            )
        )
        for axis in ("block", "item")
        if axis in selectors
    }
    labels = {
        "statement": constant.statement_label.values,
        "trait": constant.trait.values,
    }
    if "pair" in selectors:
        labels["pair"] = measurement_pair_labels(
            constant, np.arange(constant.sizes["pair"]), constant.pair_unit.values
        )

    selected = {}
    for name, value in samples.data_vars.items():
        for axis, choices in selectors.items():
            identity = f"{name}_{axis}_index"
            if axis in value.dims:
                value = value.sel({axis: _draw_label_choices(value[axis].values, choices)})
            elif axis in memberships and f"{name}_id" in value.dims:
                entry_axis = f"{name}_id"
                members = memberships[axis].get(name, [])
                if not len(members):
                    break
                ids = np.asarray(prepared.coords[entry_axis])[members]
                value = value.isel({entry_axis: value[entry_axis].isin(ids)})
            elif axis in labels and identity in value.coords:
                position = value[identity]
                choices = _draw_label_choices(labels[axis], choices)
                order = np.flatnonzero(np.isin(labels[axis], np.asarray(choices, dtype=object)))
                value = value.isel({position.dims[0]: position.isin(order)})
            elif axis in value.coords and value[axis].ndim == 1:
                choices = _draw_label_choices(value[axis].values, choices)
                value = value.isel({value[axis].dims[0]: value[axis].isin(choices)})
            else:
                break
        else:
            if value.size:
                selected[name] = value
    if not selected:
        raise ValueError("No posterior entries match the requested coordinates")
    return xr.Dataset(selected)


def entity_labels(indices, labels):
    """Resolve typed entity references without coercing integer IDs through floats."""
    indices = np.asarray(indices, dtype=int)
    result = np.full(indices.shape, pd.NA, dtype=object)
    active = indices >= 0
    result[active] = np.asarray(labels, dtype=object)[indices[active]]
    return result


def measurement_entry_labels(constant, entries):
    """Project canonical entry references into display labels and one-based positions."""
    return {
        "statement": entity_labels(entries.statement_index, constant.statement_label.values),
        "pair": measurement_pair_labels(
            constant, np.asarray(entries.pair_index), np.asarray(entries.unit_index)
        ),
        "trait": entity_labels(entries.trait_index, constant.trait.values),
        "position": np.asarray(entries.threshold_position) + 1,
    }


def parameter_point(
    model: Model, *, draw: tuple[Hashable, Hashable] | None = None, include_person: bool = True
) -> xr.Dataset:
    """Read canonical final parameter values.

    Args:
        model: Prepared model with posterior samples.
        draw: Chain and draw labels for a joint sample. None selects posterior means.
        include_person: Include respondent-specific parameters and abilities.

    Returns:
        A labelled dataset of final values, including any fixed values.

    Raises:
        KeyError: A requested chain or draw label is absent.
        TypeError: include_person is not boolean.
        ValueError: Required posterior values are missing or invalid.
    """
    if not isinstance(include_person, bool):
        raise TypeError("include_person must be boolean")
    return read_parameter_point(model, draw=draw, include_person=include_person)


def read_parameter_point(
    model, *, posterior=None, names=None, draw=None, include_person=True, theta=None
):
    """Project the requested final variables from fixed values and labelled draws."""
    if posterior is None:
        posterior = posterior_samples(model.idata)
    prepared = model.prepared
    if names is None:
        layouts = {
            name: layout
            for name, layout in prepared.point_layouts.items()
            if include_person or layout.fixed_for_scoring
        }
        if include_person and theta is None:
            layouts["theta"] = None
    else:
        layouts = {name: prepared.parameter_layouts[name] for name in names}
    if draw is not None:
        if not isinstance(draw, tuple) or len(draw) != 2:
            raise ValueError("draw must be a (chain_label, draw_label) pair")
        posterior = posterior.sel(chain=draw[0], draw=draw[1], drop=True)
        if {"chain", "draw"}.intersection(posterior.sizes):
            raise ValueError("draw must select one posterior state")

    shapes = {
        name: layout.dims if layout else ("person", "trait") for name, layout in layouts.items()
    }
    result = {}
    for source, selected, sample_dims in final_parameter_sources(
        prepared,
        layouts,
        model._fixed_reference,
        posterior,
        ("chain", "draw") if draw is None else (),
    ):
        align_point_axes(
            prepared.constant_data,
            source,
            {name: shapes[name] for name in selected},
            sample_dims=sample_dims,
            exact=True,
        )
        for name in selected:
            value, layout = source[name], layouts[name]
            fixed_entries = layout is not None and len(layout.fixed_flat)
            if value.dtype.kind not in "iuf":
                raise ValueError(f"{name}: final values must be finite real numbers")
            if fixed_entries and not fixed_values_match(
                value.data, layout.fixed, layout.fixed_flat
            ):
                raise ValueError(f"{name}: final values conflict with fixed entries")
            if sample_dims:
                value = value.mean(sample_dims, skipna=False)
                if fixed_entries:
                    value = value.where(np.isnan(layout.fixed), layout.fixed.astype(value.dtype))
            _require_finite_real(value, f"{name}: final values must be finite real numbers")
            result[name] = value

    result = {name: result[name] for name in layouts}
    if theta is not None:
        result["theta"] = align_ability(prepared.constant_data, theta)
    method = model.idata.attrs.get("inference_method", posterior.attrs.get("inference_method"))
    point = xr.Dataset(
        result,
        attrs={
            "inference_method": method or "unspecified",
            "point": "final-node mean" if draw is None else "joint sample",
            "approximate": int(method in APPROXIMATE_METHODS),
        },
    )
    return prepared.annotate_coordinates(point, positions={})


def validate_attached_samples(prepared, idata, *, fixed=None):
    """Validate and annotate externally supplied posterior arrays once."""
    posterior = posterior_samples(idata)
    layouts = prepared.parameter_layouts
    dimensions = {name: layout.dims for name, layout in layouts.items()}
    dimensions["theta"] = ("person", "trait")
    for name, dims in dimensions.items():
        if (
            dims == (f"{name}_id",)
            and dims[0] in posterior.dims
            and name not in posterior.data_vars
        ):
            raise ValueError(f"{dims[0]} requires its canonical parameter variable {name!r}")
    for name, value in posterior.data_vars.items():
        canonical = name in dimensions
        if canonical and value.dims != ("chain", "draw", *dimensions[name]):
            raise ValueError(f"{name}: sample dimensions differ from the current model")
        kind = value.dtype.kind
        if canonical:
            _require_finite_real(
                value, f"{name}: posterior draws must contain only finite real values"
            )
        elif kind not in "biufc" or (kind in "fc" and not np.isfinite(value.data).all()):
            raise ValueError(f"{name}: posterior draws must contain only finite numeric values")
    posterior = prepare_output(prepared, posterior, "posterior", attached=True)
    for name in posterior.data_vars.keys() & layouts.keys():
        layout = layouts[name]
        if len(layout.fixed_flat) and not fixed_values_match(
            posterior[name].data, layout.fixed, layout.fixed_flat
        ):
            raise ValueError(f"{name}: sample values conflict with fixed entries")
    if fixed is not None:
        for name in sorted(posterior.data_vars.keys() & fixed.data_vars.keys()):
            if not fixed_values_match(posterior[name].data, fixed[name].data):
                raise ValueError(f"{name}: sample values conflict with fixed calibration values")
    validate_parameter_support(posterior, layouts, fixed=fixed)
    if "sample_stats" in idata:
        stats = idata["sample_stats"].to_dataset()
        for axis in ("chain", "draw"):
            if axis not in stats.coords or not stats[axis].equals(posterior[axis]):
                raise ValueError("sample_stats must use the posterior chain/draw coordinates")
    return posterior


def replace_output_groups(idata, groups, *, remove=(), attrs=None):
    """Build the final tree once, retaining local coordinates and replacing whole subtrees."""
    replacements = {f"/{name.lstrip('/')}": dataset for name, dataset in groups.items()}
    replaced = replacements.keys() | {f"/{name.lstrip('/')}" for name in remove}
    nodes = {}
    for node in idata.subtree:
        path = node.path
        # DataTree visits parents first, so excluded branches need only one lookup.
        if path in replaced or path.rpartition("/")[0] in replaced:
            replaced.add(path)
        else:
            nodes[path] = node.to_dataset(inherit=node is idata)
    if attrs is not None:
        nodes["/"].attrs = attrs
    return xr.DataTree.from_dict(nodes | replacements, name=idata.name)


def prepare_outputs(
    prepared,
    idata: xr.DataTree,
    groups: Mapping[str, xr.Dataset],
    *,
    remove: Sequence[str] = (),
    attrs: Mapping | None = None,
    posterior_batch_verified: bool = False,
    verified_posterior: xr.Dataset | None = None,
    variable_attrs: Mapping | None = None,
) -> xr.DataTree:
    """Prepare the complete next result tree before publication."""
    candidates = {} if verified_posterior is None else {"posterior": verified_posterior}
    candidates.update(
        (name, prepare_output(prepared, dataset, name)) for name, dataset in groups.items()
    )
    if variable_attrs:
        for name, candidate in candidates.items():
            candidates[name] = candidate.assign(
                {
                    variable: candidate[variable].assign_attrs(variable_attrs[variable])
                    for variable in candidate.data_vars.keys() & variable_attrs.keys()
                }
            )
    if "posterior" in candidates:
        attrs = dict(idata.attrs if attrs is None else attrs)
        if posterior_batch_verified:
            attrs["scoring_batch_identity"] = prepared.scoring_batch_identity
        else:
            attrs.pop("scoring_batch_identity", None)
    return replace_output_groups(idata, candidates, remove=remove, attrs=attrs)


def pool_log_likelihood(prepared, values, *, cached=None, positions=None):
    """Pool native batches and retained spans of the canonical observation axis."""
    arrays = []
    start = 0

    def retain(stop):
        if cached is not None and start < stop:
            arrays.append(cached.isel(obs=compact_indexer(positions[start:stop])))

    for batch in prepared.batches:
        if batch.response_name in values:
            retain(batch.obs_slice.start)
            arrays.append(values[batch.response_name].rename({batch.obs_dim: "obs"}))
            start = batch.obs_slice.stop
    size = prepared.constant_data.sizes["obs"]
    retain(size)
    if not arrays:
        return None
    result = (
        arrays[0]
        if len(arrays) == 1
        else xr.concat(arrays, dim="obs", join="exact", coords="minimal", compat="equals")
    )
    result = result.rename("response").transpose("chain", "draw", "obs")
    result.attrs = dict(
        inference_method="mcmc",
        observation_unit="prepared actual events",
        complete_observations=int(result.sizes["obs"] == size),
    )
    return result


def finalize_samples(
    prepared, idata, sampled: xr.DataTree, *, sampling_attrs: Mapping, variable_attrs=None
) -> xr.DataTree:
    """Apply one posterior replacement policy to ordinary and special samplers."""
    outputs = {
        name: child.to_dataset()
        for name, child in sampled.children.items()
        if name not in {"constant_data", "observed_data"}
    }
    if "log_likelihood" in outputs:
        pooled = pool_log_likelihood(prepared, outputs.pop("log_likelihood"))
        if pooled is not None:
            outputs["log_likelihood"] = pooled.to_dataset()
    attrs = {
        key: value
        for key, value in idata.attrs.items()
        if key != "sampling" and not key.startswith("sampling_")
    }
    # Saved predictions use this identity to reject draws from a replaced posterior.
    attrs.update(inference_method="mcmc", posterior_run_id=uuid4().hex, **sampling_attrs)
    if "log_likelihood" in outputs:
        outputs["log_likelihood"].attrs["posterior_run_id"] = attrs["posterior_run_id"]
    return prepare_outputs(
        prepared,
        idata,
        outputs,
        remove=(
            "posterior",
            "sample_stats",
            "warmup_posterior",
            "warmup_sample_stats",
            *POSTERIOR_DEPENDENT_GROUPS,
            "estimates",
            "optimizer_result",
        ),
        attrs=attrs,
        posterior_batch_verified=True,
        variable_attrs=variable_attrs,
    )


def resolve_prepared_inputs(data: Model | PreparedInputs) -> PreparedInputs:
    """Resolve prepared data from a model or an already prepared input."""
    from pyfcirt.model import Model

    prepared = data.prepared if isinstance(data, Model) else data
    if not isinstance(prepared, PreparedInputs):
        raise TypeError("Supply a Model or PreparedInputs; use native ArviZ for bare traces")
    return prepared
