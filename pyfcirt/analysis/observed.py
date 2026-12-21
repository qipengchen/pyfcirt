"""Coverage and response summaries from observed administrations and prepared labels."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from pyfcirt.analysis.inputs import resolve_prepared_inputs
from pyfcirt.analysis.labels import (
    MEASUREMENT_GROUP,
    comparison_labels,
    measurement_table,
    model_response_format,
    response_label,
    response_labels,
)
from pyfcirt.common.validation import identifiers
from pyfcirt.data.design import select_units
from pyfcirt.data.encoding import ResponseEncoding, observed_response_view
from pyfcirt.runtime import RuntimeOwner

if TYPE_CHECKING:
    from pyfcirt.data.prepare import PreparedData


def data_coverage(
    data: RuntimeOwner | PreparedData,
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
        TypeError: data is neither a Model nor PreparedData.
        ValueError: by is not a supported grouping.
    """
    if by not in {"model", "block", "item"}:
        raise ValueError("by must be 'model', 'block' or 'item'")
    prepared, _, _ = resolve_prepared_inputs(data)
    administration = prepared.observations.administration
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
    admin_group = group_index[administration.unit]
    people = pd.Series(administration.person).groupby(admin_group, sort=False)
    result["n_persons"] = people.nunique().reindex(result.index, fill_value=0)
    statuses = ["answered", "missing", "refused", "not_administered"]
    status_columns = [f"n_{status}" for status in statuses]
    if prepared.observations.purpose == "generate":
        result[status_columns] = pd.NA
        result["n_obs"] = 0
    else:
        counts = pd.Series(admin_group).groupby([admin_group, administration.status], sort=False)
        result[status_columns] = (
            counts.size()
            .unstack(fill_value=0)
            .reindex(index=result.index, columns=statuses, fill_value=0)
            .to_numpy()
        )
        events = pd.Series(group_index[prepared.observations.index.unit]).value_counts()
        result["n_obs"] = events.reindex(result.index, fill_value=0)
    columns += ["n_persons", "n_answered", "n_missing"]
    result = result.set_index("model_response_format" if by == "model" else "unit")
    if by != "model":
        result = result.rename_axis(by)

    # Show response-law columns when they distinguish otherwise identical overview
    # groups. The complete schema remains available explicitly through details=True.
    identity = result.reset_index()
    distinct = identity.groupby(["model_response_format", "size"], sort=False, dropna=False)
    insertion = columns.index("size") if "size" in columns else 1
    columns[insertion:insertion] = [
        name
        for name in ("link", "n_categories")
        if details or distinct[name].nunique(dropna=False).gt(1).any()
    ]
    if details:
        columns.insert(columns.index("n_categories") + 1, "n_response_categories")
        columns += ["n_refused", "n_not_administered", "n_obs"]
    return result.loc[:, columns]


type ResponseRepresentation = Literal["auto", "categories", "pairwise"]
_RESPONSE_METADATA = ("model_response_format", "representation")
_RESPONSE_UNIT_COLUMNS = ("block", "item", "pair")
_RESPONSE_RESERVED_COLUMNS = {"category", "count", "n_valid", "proportion", *_RESPONSE_METADATA}


def response_data(
    data: RuntimeOwner | PreparedData,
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
    prepared, _, _ = resolve_prepared_inputs(data)
    design = prepared.design
    selected = select_units(design, blocks, items)
    modes = representation if isinstance(representation, Mapping) else {}
    options = modes.values() if isinstance(representation, Mapping) else [representation]
    if set(modes) - set(design.blocks) or any(
        mode not in {"auto", "categories", "pairwise"} for mode in options
    ):
        raise ValueError("representation must be auto, categories, pairwise, or a block mapping")
    people = pd.DataFrame(
        {
            "person": prepared.cohort.people,
            "population_group": prepared.coords["population_group"][prepared.cohort.person_group],
        }
    )
    if groups is not None:
        identifiers(groups.index, "groups.person")
        if groups.index.name != "person":
            raise ValueError("groups must be a DataFrame indexed by person")
        if _RESPONSE_RESERVED_COLUMNS.union(_RESPONSE_UNIT_COLUMNS).intersection(groups) or any(
            name.endswith("_label") for name in groups
        ):
            raise ValueError("Group names must not replace response fields or display labels")
        people = people.join(groups, on="person", validate="many_to_one")
    tables = []
    encoding = ResponseEncoding()
    models = design.unit_models.tolist()
    for index in selected:
        unit = prepared.design.units[index]
        label = unit.unit_id
        axis = "block" if unit.channel == "fc" else "item"
        if unit.scale.kind == "unit_interval":
            raise ValueError(
                f"{axis.title()} {label!r}: continuous Beta responses have no categories"
            )
        mode = modes.get(label, "auto") if isinstance(representation, Mapping) else representation
        if axis == "item" and isinstance(representation, Mapping):
            mode = "auto"
        if mode == "auto":
            spec = prepared.parameters.measurements[index].specification
            mode = "pairwise" if spec.comparison_based else "categories"
        if axis == "item" and mode == "pairwise":
            raise ValueError(f"Item {label!r}: pairwise representation is unavailable")
        rows = observed_response_view(prepared, unit, mode, encoding)
        declared = unit.scale.labels
        formatter = (
            dict(zip(unit.scale.categories, declared, strict=True))
            if declared and (mode == "pairwise" or unit.response_format is None)
            else response_label
        )
        rows["category_label"] = response_labels(rows.category, formatter)
        rows["pair_label"] = comparison_labels(rows.pair, unit.scale.higher_prefers)
        # Missing entries from the other channel must not promote integer IDs to floats.
        tables.append(
            rows.assign(
                **{axis: pd.Series(label, index=rows.index, dtype=object)},
                model_response_format=model_response_format(models[index], unit.response_format),
                representation=mode,
            )
        )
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
                *_RESPONSE_METADATA,
            ]
        )
    )
    rows = rows.merge(people, on="person", how="left", validate="many_to_one")
    if rows.pair.isna().all():
        rows = rows.drop(columns=["pair", "pair_label"])
    indices = [
        name
        for name in rows
        if name not in {"category", "category_label", "pair_label", *_RESPONSE_METADATA}
    ]
    for name in indices:
        if name != "pair":
            rows[f"{name}_label"] = response_labels(rows[name], response_label)
    return rows[
        [
            *indices,
            "category",
            "category_label",
            *[f"{name}_label" for name in indices],
            *_RESPONSE_METADATA,
        ]
    ]


def response_counts(
    data: pd.DataFrame, *, groupby: str | Iterable[str] | None = None
) -> pd.DataFrame:
    """Count and normalize a response_data table; reuse its encoding and labels."""
    rows = data
    grouping = [groupby] if isinstance(groupby, str) else [] if groupby is None else list(groupby)
    if _RESPONSE_RESERVED_COLUMNS.intersection(grouping) or any(
        name.endswith("_label") for name in grouping
    ):
        raise ValueError("groupby must name index or group columns")
    fields = [name for name in grouping if name not in {"person", *_RESPONSE_UNIT_COLUMNS}]
    if rows[fields].isna().any().any():
        raise ValueError("Selected grouping labels must not be missing")
    keys = list(
        dict.fromkeys([*[name for name in _RESPONSE_UNIT_COLUMNS if name in rows], *grouping])
    )
    metadata = [
        *_RESPONSE_METADATA,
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
