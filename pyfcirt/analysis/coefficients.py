"""Summarize canonical parameter entries before associating them with display rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.analysis.inputs import resolve_runtime, summary_source
from pyfcirt.analysis.labels import entity_labels, measurement_entry_labels, model_response_format
from pyfcirt.analysis.samples import SampleSource, compact_indexer, entries_by_kind, fixed_entries
from pyfcirt.analysis.summary import SummarySpec, format_table
from pyfcirt.data.design import select_units

if TYPE_CHECKING:
    from pyfcirt.model import Model


def _entry_positions(prepared, layout, mask, coords):
    """Select canonical flat positions by parameter dimensions and applicable auxiliary labels."""
    if coords:
        marker = xr.DataArray(
            np.arange(mask.size).reshape(layout.shape),
            dims=layout.dims,
            coords={dim: prepared.coords[dim] for dim in layout.dims},
        ).assign_coords(
            {
                key: value
                for key, value in prepared.output_coords.items()
                if key in coords and set(value.dims) <= set(layout.dims)
            }
        )
        for dim, labels in coords.items():
            if dim in marker.dims:
                marker = marker.sel({dim: labels})
            elif dim in marker.coords:
                marker = marker.where(marker[dim].isin(labels), drop=True)
        positions = marker.values.ravel()
        positions = positions[np.isfinite(positions)].astype(int)
        positions = positions[mask.ravel()[positions]]
    else:
        positions = np.flatnonzero(mask)
    return positions


def _select_entries(source: SampleSource, spec: SummarySpec, membership, *, point_scoring):
    component = "measurement" if membership is not None else "regression"
    prepared = source.prepared
    layouts = prepared.parameters.layouts
    allowed = spec.select_variables(xr.Dataset({name: 0 for name in layouts}))
    available = {dim for layout in layouts.values() for dim in layout.dims}
    available.update(prepared.output_coords)
    if set(spec.coords) - available:
        raise ValueError(
            "coords must select existing parameter dimensions or auxiliary coordinates"
        )
    fields = (
        ("statement_index", "trait_index", "pair_index", "threshold_position", "category_index")
        if component == "measurement"
        else (
            "population_group_index",
            "trait_index",
            "target_kind",
            "term",
            "parameter_set_index",
            "scale",
        )
    )
    tables = {}
    for name, layout in layouts.items():
        if name not in allowed:
            continue
        entries = layout.entry_data
        mask = entries.component.values == component
        if point_scoring:
            mask &= (entries.regression_index.values < 0) | entries.fixed_for_scoring.values
        if spec.var_names is None:
            mask &= entries.summary_default.values
        if membership is not None:
            included = np.zeros_like(mask)
            included.flat[membership.get(name, [])] = True
            mask &= included
        positions = _entry_positions(prepared, layout, mask.reshape(layout.shape), spec.coords)
        if not len(positions):
            continue
        values, known = fixed_entries(layout, source.fixed)
        values, known = values.ravel(), known.ravel()
        tables[name] = pd.DataFrame(
            {field: layout.entry_data[field].values.ravel()[positions] for field in fields},
            index=pd.Index(positions, name="entry_index"),
        ).assign(
            parameter=name,
            fixed_value=np.where(known[positions], values[positions], np.nan),
        )
    return pd.concat(tables, names=["kind", "entry_index"]) if tables else pd.DataFrame()


def _canonical_statistics(source: SampleSource, spec: SummarySpec, entries):
    """Send only free, selected canonical entries to ArviZ."""
    posterior = source.posterior
    samples = {}
    for name, free in entries_by_kind(entries[entries.fixed_value.isna()]).items():
        layout = source.prepared.parameters.layouts[name]
        if source.inference_method != "mcmc":
            raise NotImplementedError("Coefficient summaries require MCMC posterior samples")
        if name not in posterior:
            raise ValueError(f"Missing required final posterior variable: {name}")
        value = posterior[name].transpose("chain", "draw", *layout.dims)
        axis = f"{name}_summary_entry"
        # Slice contiguous entries so the native summary can reuse the draw array.
        vector = value.stack({axis: layout.dims}, create_index=False)
        vector = vector.isel({axis: compact_indexer(free)})
        samples[name] = vector.reset_coords(drop=True).assign_coords({axis: free})
    if not samples:
        return pd.DataFrame(columns=spec.statistics, index=entries.index[:0], dtype=float)
    native = spec.summarize(xr.Dataset(samples))
    return pd.concat(
        {
            name: native[name].transpose(value.dims[-1], "summary").to_pandas()
            for name, value in samples.items()
        },
        names=["kind", "entry_index"],
    ).rename_axis(columns=None)


def _measurement_rows(entries, design, units, relations):
    entries["_entry_order"] = np.arange(len(entries))
    order = relations.unit_index.map(dict(zip(units, range(len(units)), strict=True)))
    # Usage owns unit membership, including shared entries with several units.
    entries = entries.join(relations.assign(_order=order), how="inner")
    entries = entries.sort_values(["_order", "_entry_order"], kind="stable")
    indices = entries.unit_index.to_numpy(dtype=int)
    entries["channel"] = design.unit_channels[indices]
    entries["unit"] = pd.Series(design.unit_ids[indices], index=entries.index, dtype=object)
    entries["model_response_format"] = list(
        map(
            model_response_format,
            design.unit_models[indices],
            design.response_formats[indices],
        )
    )
    entries = entries.assign(**measurement_entry_labels(design, entries))
    entries["position"] = entries.position.astype(object).where(entries.position > 0, pd.NA)
    entries["category"] = pd.Series(
        [
            design.units[unit].scale.categories[category] if category >= 0 else pd.NA
            for unit, category in zip(indices, entries.category_index, strict=True)
        ],
        index=entries.index,
        dtype=object,
    )
    levels = [
        "channel",
        "unit",
        "statement",
        "trait",
        "pair",
        "position",
        "category",
        "parameter",
    ]
    return entries, levels, "model_response_format"


def _regression_rows(entries, prepared, relations):
    design = prepared.design
    entries["trait"] = entity_labels(entries.trait_index, design.traits)
    names = design.unit_models[relations.unit_index.values]
    models = (
        relations.assign(model=names)
        .groupby(level=["kind", "entry_index"], sort=False)
        .model.agg(lambda names: tuple(pd.unique(names)))
    )
    entries["model"] = (
        models.reindex(entries.index)
        .map(lambda names: names[0] if isinstance(names, tuple) and len(names) == 1 else names)
        .astype(object)
        .where(entries.target_kind != "theta", "Population")
    )
    entries["population_group"] = entity_labels(
        entries.population_group_index, prepared.coords["population_group"]
    )
    entries["target"] = entries.target_kind.replace("", pd.NA)
    entries["parameter"] = entries.term.where(entries.term != "", entries.parameter)
    levels = ["model", "population_group", "target", "trait", "parameter"]
    if entries.duplicated(subset=levels).any():
        levels.insert(1, "parameter_set_index")
    return entries, levels, "scale"


def coef(
    data: Model,
    *,
    idata: xr.DataTree | None = None,
    component: Literal["measurement", "regression"] = "measurement",
    blocks: Sequence[str | int] | np.ndarray | None = None,
    items: Sequence[str | int] | np.ndarray | None = None,
    ci_prob: float = 0.95,
    ci_kind: Literal["hdi", "eti"] = "hdi",
    var_names: Sequence[str] | None = None,
    coords: Mapping[str, Any] | None = None,
    kind: str = "all",
    **summary_kwargs: Any,
) -> pd.DataFrame:
    """Summarize canonical measurement parameters or regression coefficients.

    Args:
        data: Model that owns the prepared parameter catalogue.
        idata: Optional compatible posterior source.
        component: Measurement parameters or regression coefficients.
        blocks: Forced-choice block IDs to include in a measurement summary.
        items: Item IDs to include in a measurement summary.
        ci_prob: Credible interval probability.
        ci_kind: Highest-density or equal-tailed interval.
        var_names: Final parameter kinds to summarize.
        coords: Parameter coordinates and original chain and draw labels.
        kind: ArviZ summary statistics to include.
        **summary_kwargs: Additional options forwarded to ArviZ.

    Returns:
        A DataFrame keyed by unit or regression context and parameter.

    Raises:
        TypeError: data or the supplied posterior has an invalid type.
        ValueError: The requested component, selections or samples are invalid.
    """
    runtime = resolve_runtime(data)
    if component not in {"measurement", "regression"}:
        raise ValueError("component must be measurement or regression")
    if component == "regression" and (blocks is not None or items is not None):
        raise ValueError("blocks/items do not select regression coefficients")
    source = summary_source(data, runtime, idata)
    source, spec = SummarySpec.prepare(
        source,
        dict(
            summary_kwargs,
            var_names=var_names,
            coords=coords,
            kind=kind,
            ci_prob=ci_prob,
            ci_kind=ci_kind,
        ),
        fmt="wide",
    )
    prepared = source.prepared
    units = select_units(prepared.design, blocks, items) if component == "measurement" else None
    relations = prepared.parameter_unit_table(units)
    membership = entries_by_kind(relations) if units is not None else None
    entries = _select_entries(source, spec, membership, point_scoring=runtime.point_calibrated)
    if entries.empty:
        return pd.DataFrame(
            columns=spec.statistics,
            index=pd.MultiIndex.from_tuples([], names=["unit", "parameter"]),
        )
    stats = _canonical_statistics(source, spec, entries)
    formatting = spec.formatting(stats)
    entries = entries.join(stats)
    fixed = entries.fixed_value.notna()
    columns = spec.columns(fixed=fixed.any())
    if fixed.any():
        entries.loc[fixed, "mean"] = entries.loc[fixed, "fixed_value"]
    if component == "measurement":
        entries, levels, extra = _measurement_rows(entries, prepared.design, units, relations)
    else:
        entries, levels, extra = _regression_rows(entries, prepared, relations)
    levels = [name for name in levels if name == "parameter" or entries[name].notna().any()]
    context = {
        name: entries[name].iloc[0]
        for name in (extra, *levels)
        if name not in {"unit", "parameter"}
        and name in entries
        and entries[name].nunique(dropna=False) == 1
    }
    levels = [name for name in levels if name not in context]
    extras = [] if extra in context else [extra]
    result = format_table(entries[[*levels, *columns, *extras]], levels, formatting)
    result.attrs = context
    return result
