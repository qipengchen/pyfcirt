"""Read frozen specifications and summarize existing final samples without a graph."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.analysis.description import (
    MEASUREMENT_GROUP,
    measurement_table,
    model_response_format,
)
from pyfcirt.analysis.description import (
    model_summary as model_summary,
)
from pyfcirt.analysis.output import (
    comparison_labels,
    entity_labels,
    fixed_entries,
    measurement_pair_labels,
    posterior_samples,
    response_label,
    response_labels,
)
from pyfcirt.data.coordinates import select_units
from pyfcirt.data.prepare import resolve_prepared_inputs

if TYPE_CHECKING:
    from pyfcirt.data.prepare import PreparedInputs
    from pyfcirt.model import Model


def data_coverage(
    data: Model | PreparedInputs,
    *,
    by: Literal["model", "block", "item"] = "model",
    details: bool = False,
) -> pd.DataFrame:
    """Summarize recorded administrations.

    Args:
        data: A model or prepared inputs.
        by: Group rows by model, block or item.
        details: Include response statuses and counts of likelihood events.

    Returns:
        A coverage table with people deduplicated within each row's group.

    Raises:
        TypeError: data is neither a Model nor PreparedInputs.
        ValueError: by is not a supported grouping.
    """
    if by not in {"model", "block", "item"}:
        raise ValueError("by must be 'model', 'block' or 'item'")
    prepared = resolve_prepared_inputs(data)
    constant = prepared.constant_data
    administration = prepared.observed_data
    table = measurement_table(prepared)
    group_index = table.index.to_numpy()
    if by == "model":
        groups = table.groupby(list(MEASUREMENT_GROUP), sort=False, dropna=False)
        group_index = groups.ngroup().to_numpy()
        result = groups.head(1).reset_index(drop=True)
        size = groups.size().to_numpy()
        result["n_blocks"] = size * result.channel.eq("fc")
        result["n_items"] = size * result.channel.eq("items")
        columns = [name for name in ("n_blocks", "n_items") if result[name].any()] + ["size"]
    else:
        channel = "fc" if by == "block" else "items"
        result = table.loc[table.channel == channel].copy()
        columns = ["model_response_format", *(["size"] if by == "block" else [])]
    admin_group = group_index[administration.administration_unit.values]
    people = pd.Series(administration.administration_person.values).groupby(admin_group, sort=False)
    result["n_persons"] = people.nunique().reindex(result.index, fill_value=0)
    statuses = ["answered", "missing", "refused", "not_administered"]
    status_columns = [f"n_{status}" for status in statuses]
    if prepared.data.attrs["purpose"] == "generate":
        result[status_columns] = pd.NA
        result["n_obs"] = 0
    else:
        counts = pd.Series(admin_group).groupby(
            [admin_group, administration.administration_status.values], sort=False
        )
        result[status_columns] = (
            counts.size()
            .unstack(fill_value=0)
            .reindex(index=result.index, columns=statuses, fill_value=0)
            .to_numpy()
        )
        events = pd.Series(group_index[constant.obs_unit.values]).value_counts()
        result["n_obs"] = events.reindex(result.index, fill_value=0)
    columns += ["n_persons", "n_answered", "n_missing"]
    result = result.set_index("model_response_format" if by == "model" else "unit")
    if by != "model":
        result = result.rename_axis(by)

    # Show response-law columns when they distinguish otherwise identical overview
    # groups. The complete schema remains available explicitly through details=True.
    identity = result.reset_index()
    descriptors = ("link", "n_categories")
    distinct = identity.groupby(["model_response_format", "size"], sort=False, dropna=False)
    for name in descriptors:
        if details or distinct[name].nunique(dropna=False).gt(1).any():
            columns.insert(columns.index("size") if "size" in columns else 1, name)
    if details:
        columns.insert(columns.index("n_categories") + 1, "n_response_categories")
        columns += ["n_refused", "n_not_administered", "n_obs"]
    return result.loc[:, columns]


type ResponseRepresentation = Literal["auto", "categories", "pairwise"]


def response_data(
    data: Model | PreparedInputs,
    *,
    blocks: Sequence[str | int] | np.ndarray | None = None,
    items: Sequence[str | int] | np.ndarray | None = None,
    representation: ResponseRepresentation | Mapping[str | int, ResponseRepresentation] = "auto",
    groups: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Arrange observed responses as a labelled long table.

    Args:
        data: A model or prepared inputs.
        blocks: Forced-choice block IDs to include.
        items: Item IDs to include.
        representation: Response encoding, optionally specified per block.
        groups: Additional respondent labels, indexed by person.

    Returns:
        A DataFrame with response values, identities and display labels.

    Raises:
        TypeError: data or its selection inputs have invalid types.
        ValueError: A selection, representation or group table is invalid.
    """
    from pyfcirt.common.validation import identifiers
    from pyfcirt.data.encoding import ResponseEncoding, observed_response_view

    prepared = resolve_prepared_inputs(data)
    constant = prepared.constant_data
    selected = select_units(constant, blocks, items)
    modes = representation if isinstance(representation, Mapping) else {}
    options = modes.values() if isinstance(representation, Mapping) else [representation]
    if set(modes) - set(constant.block.values) or any(
        mode not in {"auto", "categories", "pairwise"} for mode in options
    ):
        raise ValueError("representation must be auto, categories, pairwise, or a block mapping")
    people = pd.DataFrame(
        {name: coord.values for name, coord in constant.coords.items() if coord.dims == ("person",)}
    )
    people["population_group"] = constant.population_group.values[constant.person_group.values]
    if groups is not None:
        identifiers(groups.index, "groups.person")
        if groups.index.name != "person":
            raise ValueError("groups must be a DataFrame indexed by person")
        if set(groups).intersection(
            {
                "block",
                "item",
                "pair",
                "category",
                "model_response_format",
                "representation",
                "count",
                "n_valid",
                "proportion",
            }
        ) or any(name.endswith("_label") for name in groups):
            raise ValueError("Group names must not replace response fields or display labels")
        people = people.join(groups, on="person", validate="many_to_one")
    tables = []
    encoding = ResponseEncoding()
    models = constant.unit_model.values.tolist()
    for index in selected:
        unit, label = constant.attrs["units"][index], constant.unit_id.values[index]
        axis = "block" if unit["channel"] == "fc" else "item"
        if unit["scale"]["kind"] == "unit_interval":
            raise ValueError(
                f"{axis.title()} {label!r}: continuous Beta responses have no categories"
            )
        mode = modes.get(label, "auto") if isinstance(representation, Mapping) else representation
        if axis == "item" and isinstance(representation, Mapping):
            mode = "auto"
        if mode == "auto":
            spec = prepared.measurement_specs[index]
            mode = "pairwise" if spec.comparison_based else "categories"
        if axis == "item" and mode == "pairwise":
            raise ValueError(f"Item {label!r}: pairwise representation is unavailable")
        rows = observed_response_view(prepared, unit, mode, encoding)
        declared = unit["scale"].get("labels")
        formatter = (
            dict(zip(unit["scale"]["categories"], declared, strict=True))
            if declared and (mode == "pairwise" or unit["response_format"] is None)
            else response_label
        )
        rows["category_label"] = response_labels(rows.category, formatter)
        rows["pair_label"] = comparison_labels(rows.pair, unit["scale"])
        # Missing entries from the other channel must not promote integer IDs to floats.
        tables.append(
            rows.assign(
                **{axis: pd.Series(label, index=rows.index, dtype=object)},
                model_response_format=model_response_format(models[index], unit["response_format"]),
                representation=mode,
            )
        )
    metadata = ["model_response_format", "representation"]
    rows = (
        pd.concat(tables, ignore_index=True)
        if tables
        else pd.DataFrame(
            columns=[
                "person",
                "block",
                "item",
                "pair",
                "pair_label",
                "category",
                "category_label",
                *metadata,
            ]
        )
    )
    rows = rows.merge(people, on="person", how="left", validate="many_to_one")
    if rows.pair.isna().all():
        rows = rows.drop(columns=["pair", "pair_label"])
    indices = [
        name for name in rows if name not in {"category", "category_label", "pair_label", *metadata}
    ]
    for name in indices:
        if name != "pair":
            rows[f"{name}_label"] = response_labels(rows[name], response_label)
    return rows[
        [*indices, "category", "category_label", *[f"{name}_label" for name in indices], *metadata]
    ]


def response_counts(
    data: pd.DataFrame, *, groupby: str | Iterable[str] | None = None
) -> pd.DataFrame:
    """Count and normalize a response_data table; reuse its encoding and labels."""
    rows = data
    grouping = [groupby] if isinstance(groupby, str) else [] if groupby is None else list(groupby)
    if any(
        name
        in {"category", "model_response_format", "representation", "count", "n_valid", "proportion"}
        or name.endswith("_label")
        for name in grouping
    ):
        raise ValueError("groupby must name index or group columns")
    fields = [name for name in grouping if name not in {"person", "block", "item", "pair"}]
    if rows[fields].isna().any().any():
        raise ValueError("Selected grouping labels must not be missing")
    keys = list(
        dict.fromkeys([*[name for name in ("block", "item", "pair") if name in rows], *grouping])
    )
    metadata = [
        "model_response_format",
        "representation",
        "category_label",
        *[f"{name}_label" for name in keys],
    ]
    # Categoricals keep integer group keys exact alongside the other channel's NA.
    groupers = [rows[name].astype("category") for name in keys]
    result = (
        rows.groupby([*groupers, "category"], observed=True, sort=False, dropna=False)
        .agg(count=("person", "size"), **{name: (name, "first") for name in metadata})
        .reset_index()
    )
    result["n_valid"] = result.groupby(keys, observed=True, sort=False, dropna=False)[
        "count"
    ].transform("sum")
    result["proportion"] = result["count"] / result.n_valid
    return result


def summary_options(summary_kwargs, *, fmt, ci_prob, ci_kind):
    from inspect import signature

    from arviz_stats import summary

    options = dict(summary_kwargs)
    if options.pop("fmt", fmt) != fmt or options.pop("group", "posterior") != "posterior":
        raise ValueError(f"This entrance returns a {fmt} posterior summary")
    dims = options.pop("sample_dims", None)
    if dims is not None and tuple(dims) != ("chain", "draw"):
        raise ValueError("Summaries require sample_dims=['chain', 'draw']")
    options.update(ci_prob=ci_prob, ci_kind=ci_kind)
    options.setdefault("round_to", "none")
    signature(summary).bind(None, fmt=fmt, sample_dims=["chain", "draw"], **options)
    return options, _empty_statistics(options)


def _empty_statistics(options):
    """Provide native column names when selected entries are all fixed or empty."""
    from arviz_base import rcParams

    kind = options.get("kind", "all")
    ci = options.get("ci_kind") or rcParams["stats.ci_kind"]
    probability = options.get("ci_prob")
    probability = rcParams["stats.ci_prob"] if probability is None else probability
    if ci not in {"hdi", "eti"} or not 0 < probability < 1:
        raise ValueError("Invalid credible interval settings")
    percent = int(100 * probability)
    columns = {
        "stats": ["mean", "sd", f"{ci}{percent}_lb", f"{ci}{percent}_ub"],
        "diagnostics": ["ess_bulk", "ess_tail", "r_hat", "mcse_mean", "mcse_sd"],
        "stats_median": ["median", "mad", f"eti{percent}_lb", f"eti{percent}_ub"],
        "diagnostics_median": ["ess_median", "ess_tail", "r_hat", "mcse_median"],
        "mc_diagnostics": ["mcse_mean", "ess_mean", "min_ss"],
    }
    columns["all"] = columns["stats"] + columns["diagnostics"]
    columns["all_median"] = columns["stats_median"] + columns["diagnostics_median"]
    if kind not in columns:
        raise ValueError("Invalid summary kind")
    return columns[kind]


def summary_samples(model, idata):
    """Select the saved samples or validate an external trace against this model."""
    if idata is not None:
        posterior = model._checked_samples(idata)
    else:
        idata = model.idata
        posterior = posterior_samples(idata) if "posterior" in idata else xr.Dataset()
    return posterior, idata.attrs.get("inference_method", "mcmc")


def _entry_tables(prepared, layouts, masks, fields, options, columns, posterior, method, fixed):
    """Summarize canonical entries once; labels and usage never identify sample values."""
    from arviz_base import extract
    from arviz_stats import summary

    options = dict(options)
    selection = {key: options.pop(key, None) for key in ("var_names", "filter_vars", "coords")}
    allowed = extract(
        xr.Dataset({name: 0 for name in layouts}),
        var_names=selection["var_names"],
        filter_vars=selection["filter_vars"],
        sample_dims=[],
        combined=False,
        keep_dataset=True,
    ).data_vars
    coords = selection["coords"] or {}
    available = {dim for layout in layouts.values() for dim in layout.dims}
    available.update(prepared.output_coords)
    if set(coords) - available:
        raise ValueError(
            "coords must select existing parameter dimensions or auxiliary coordinates"
        )
    auto = options["round_to"] == "auto"
    if auto:
        options["round_to"] = "none"
    tables, samples = {}, {}
    for name, layout in layouts.items():
        if name not in allowed:
            continue
        mask = masks[name]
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
        if not len(positions):
            continue
        values, known = fixed_entries(layout, fixed)
        values, known = values.ravel(), known.ravel()
        tables[name] = pd.DataFrame(
            {field: layout.entry_data[field].values.ravel()[positions] for field in fields},
            index=pd.Index(positions, name="entry_index"),
        ).assign(
            parameter=name,
            fixed_value=np.where(known[positions], values[positions], np.nan),
        )
        free = positions[~known[positions]]
        if not len(free):
            continue
        if method != "mcmc":
            raise NotImplementedError("Coefficient summaries require MCMC posterior samples")
        if name not in posterior:
            raise ValueError(f"Missing required final posterior variable: {name}")
        value = posterior[name].transpose("chain", "draw", *layout.dims)
        axis = f"{name}_summary_entry"
        # Slice contiguous entries so the native summary can reuse the draw array.
        selection = slice(free[0], free[-1] + 1) if np.all(np.diff(free) == 1) else free
        vector = value.stack({axis: layout.dims}, create_index=False).isel({axis: selection})
        samples[name] = vector.reset_coords(drop=True).assign_coords({axis: free})
    if not tables:
        return pd.DataFrame(), None
    entry_axes = ["kind", "entry_index"]
    entries = pd.concat(tables, names=entry_axes)
    if not samples:
        return entries.assign(**dict.fromkeys(columns, np.nan)), {} if auto else None
    native = summary(xr.Dataset(samples), fmt="xarray", sample_dims=["chain", "draw"], **options)
    stats = pd.concat(
        {
            name: native[name].transpose(value.dims[-1], "summary").to_pandas()
            for name, value in samples.items()
        },
        names=entry_axes,
    ).rename_axis(columns=None)
    formatting = None
    if auto:
        from arviz_base import rcParams
        from arviz_stats.summary import _build_fmt_map

        # Format each canonical estimated entry once before expanding shared memberships.
        formatting = _build_fmt_map(stats, rcParams["stats.round_to"])
    return entries.join(stats), formatting


def _coefficient_result(entries, levels, context, formatting):
    """Associate native display formatting with the final table index."""
    result = entries.set_index(levels)
    if formatting is not None:
        from arviz_stats.summary import SummaryDataFrame

        mapped = {}
        for column, labels in formatting.items():
            values = pd.Series(labels).reindex(entries.index)
            values.index = result.index
            mapped[column] = values.dropna().to_dict()
        result = SummaryDataFrame(result, fmt_map=mapped)
    result.attrs = context
    return result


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
        coords: Coordinate selections passed to ArviZ.
        kind: ArviZ summary statistics to include.
        **summary_kwargs: Additional options forwarded to ArviZ.

    Returns:
        A DataFrame keyed by unit or regression context and parameter.

    Raises:
        TypeError: data or the supplied posterior has an invalid type.
        ValueError: The requested component, selections or samples are invalid.
    """
    from pyfcirt.model import Model

    if not isinstance(data, Model):
        raise TypeError("coef requires the matching Model and its prepared parameter catalogue")
    if component not in {"measurement", "regression"}:
        raise ValueError("component must be measurement or regression")
    if component == "regression" and (blocks is not None or items is not None):
        raise ValueError("blocks/items do not select regression coefficients")
    posterior, method = summary_samples(data, idata)
    prepared, constant = data.prepared, data.prepared.constant_data
    options, columns = summary_options(
        dict(summary_kwargs, var_names=var_names, coords=coords, kind=kind),
        fmt="wide",
        ci_prob=ci_prob,
        ci_kind=ci_kind,
    )
    layouts = prepared.parameter_layouts
    point_scoring = data._point_calibrated
    masks = {}
    for name, layout in layouts.items():
        entries = layout.entry_data
        mask = entries.component.values == component
        if point_scoring:
            mask &= (entries.regression_index.values < 0) | entries.fixed_for_scoring.values
        if var_names is None:
            mask &= entries.summary_default.values
        masks[name] = mask.reshape(layout.shape)
    units = select_units(constant, blocks, items) if component == "measurement" else None
    relations = (
        prepared.parameter_units
        if blocks is None and items is None
        else prepared.parameter_unit_table(units)
    )
    if units is not None:
        selected = relations.index.to_frame(index=False).groupby("kind", sort=False)
        selected = selected.entry_index.unique()
        for name, mask in masks.items():
            included = np.zeros_like(mask)
            included.flat[selected.get(name, [])] = True
            mask &= included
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
    entries, formatting = _entry_tables(
        prepared, layouts, masks, fields, options, columns, posterior, method, data._fixed_reference
    )
    if entries.empty:
        return pd.DataFrame(
            columns=columns,
            index=pd.MultiIndex.from_tuples([], names=["unit", "parameter"]),
        )
    entries["trait"] = entity_labels(entries.trait_index, constant.trait.values)
    unit_records = constant.attrs["units"]
    if component == "measurement":
        entries["_entry_order"] = np.arange(len(entries))
        order = relations.unit_index.map(dict(zip(units, range(len(units)), strict=True)))
        # Usage owns unit membership, including shared entries with several units.
        entries = entries.join(relations.assign(_order=order), how="inner")
        entries = entries.sort_values(["_order", "_entry_order"], kind="stable")
        indices = entries.unit_index.to_numpy(dtype=int)
        entries["channel"] = constant.unit_channel.values[indices]
        entries["unit"] = pd.Series(
            constant.unit_id.values[indices], index=entries.index, dtype=object
        )
        entries["model_response_format"] = list(
            map(
                model_response_format,
                constant.unit_model.values[indices],
                constant.unit_response_format.values[indices],
            )
        )
        entries["statement"] = entity_labels(
            entries.statement_index, constant.statement_label.values
        )
        entries["pair"] = measurement_pair_labels(
            constant, entries.pair_index.to_numpy(dtype=int), indices
        )
        entries["position"] = pd.Series(
            np.where(entries.threshold_position >= 0, entries.threshold_position + 1, pd.NA),
            index=entries.index,
            dtype=object,
        )
        entries["category"] = pd.Series(
            [
                unit_records[unit]["scale"]["categories"][category] if category >= 0 else pd.NA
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
        context_fields = ["channel", "model_response_format"]
    else:
        names = constant.unit_model.values[relations.unit_index.values]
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
            entries.population_group_index, constant.population_group.values
        )
        entries["target"] = entries.target_kind.replace("", pd.NA)
        entries["parameter"] = entries.term.where(entries.term != "", entries.parameter)
        levels = ["model", "population_group", "target", "trait", "parameter"]
        if entries.duplicated(subset=levels).any():
            levels.insert(1, "parameter_set_index")
        context_fields = ["model", "scale"]
    levels = [name for name in levels if name == "parameter" or entries[name].notna().any()]
    collapsible = dict.fromkeys((*context_fields, *levels))
    context = {
        name: entries[name].iloc[0]
        for name in collapsible
        if name not in {"unit", "parameter"}
        and name in entries
        and entries[name].nunique(dropna=False) == 1
    }
    levels = [name for name in levels if name not in context]
    extras = [
        name
        for name in (("model_response_format",) if component == "measurement" else ("scale",))
        if name in entries and name not in context
    ]
    if entries.fixed_value.notna().any():
        if "mean" not in columns:
            columns = ["mean", *columns]
            entries["mean"] = entries.fixed_value
        else:
            entries["mean"] = entries["mean"].fillna(entries.fixed_value)
    result = entries[[*levels, *columns, *extras]].copy()
    return _coefficient_result(result, levels, context, formatting)
