"""Select posterior draws and export lossless coordinate labels for R."""

from __future__ import annotations

import json
from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.analysis import labels, samples
from pyfcirt.data.design import select_units

if TYPE_CHECKING:
    from pyfcirt.model import Model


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
    posterior = samples.posterior_samples(model.idata)
    variables = list(posterior.data_vars) if variables is None else variables
    if not variables or set(variables) - posterior.data_vars.keys():
        raise ValueError("Select at least one known posterior variable")
    entity_axes = {"block", "item", "statement", "pair", "trait"}
    unknown = coords.keys() - (entity_axes | posterior.coords.keys())
    if unknown:
        raise ValueError(f"Unknown draw coordinates: {sorted(unknown)}")

    sample_coords = {
        axis: _draw_label_choices(posterior[axis].values, coords[axis])
        for axis in ("chain", "draw")
        if axis in coords
    }
    posterior = posterior[variables].sel(sample_coords)
    selectors = {key: labels for key, labels in coords.items() if key not in sample_coords}
    if not selectors:
        return posterior

    prepared = model.prepared
    design = prepared.design
    memberships = {
        axis: samples.entries_by_kind(
            prepared.parameter_unit_table(
                select_units(
                    design,
                    **{
                        f"{axis}s": _draw_label_choices(
                            getattr(design, f"{axis}s"), selectors[axis]
                        )
                    },
                )
            )
        )
        for axis in ("block", "item")
        if axis in selectors
    }
    entities = {
        "statement": design.statement_labels,
        "trait": design.traits,
    }
    if "pair" in selectors:
        entities["pair"] = labels.measurement_pair_labels(
            design, np.arange(len(design.pair_unit)), design.pair_unit
        )

    selected = {}
    for name, value in posterior.data_vars.items():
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
            elif axis in entities and identity in value.coords:
                position = value[identity]
                choices = _draw_label_choices(entities[axis], choices)
                order = np.flatnonzero(np.isin(entities[axis], np.asarray(choices, dtype=object)))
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
