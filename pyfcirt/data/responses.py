"""Ingest labelled responses and indexed schedules against a validated design."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.common.validation import identifier, identifiers
from pyfcirt.data.design import _RESPONSE_FORMATS as _RESPONSE_FORMATS
from pyfcirt.data.design import (
    UNIT_COLUMNS,
    DesignChannel,
    MeasurementDesign,
    UnitRecord,
    _frame,
    _integer,
    _missing,
    _records,
    _sequence,
    normalize_design,
)
from pyfcirt.data.inputs import ComparisonColumn, FCInput, ItemInput, ResponseTable

OBSERVED_STATUSES = frozenset({"answered", "missing", "refused", "not_administered"})
SCHEDULE_STATUSES = (OBSERVED_STATUSES - {"answered"}) | {"scheduled"}
_RESPONSE_STATES = {
    "observed": ("answered", OBSERVED_STATUSES),
    "generate": ("scheduled", SCHEDULE_STATUSES),
}
_RESPONSE_KEYS = ("person_id", "unit_id")
_PAIR_POSITIONS = ("position_1", "position_2")
_PAIR_FIELDS = (*_PAIR_POSITIONS, "pair_reversed")
_FORMAT_SPECS = {
    ("block_id", "observed"): {
        "block_long",
        "block_wide",
        "statement_rank",
        "comparison_long",
        "comparison_wide",
    },
    ("item_id", "observed"): {"item_long", "item_wide"},
    ("block_id", "generate"): {"block_schedule", "comparison_schedule"},
    ("item_id", "generate"): {"item_schedule"},
}
_FORMATS = frozenset().union(*_FORMAT_SPECS.values())


@dataclass(frozen=True, slots=True)
class ResponseChannel:
    """Local response rows linked to their administration and person order."""

    channel: str
    responses: pd.DataFrame
    administration: pd.DataFrame
    input_format: str | None
    people: tuple[str | int, ...]

    @property
    def tables(self) -> Mapping[str, pd.DataFrame]:
        """Expose the normalized response tables for inspection."""
        return {"responses": self.responses, "administration": self.administration}


def _wide_rows(response_table, *, unit_column):
    frame = _frame(response_table.frame, (), "responses")
    person_column = response_table.person_id_column
    if person_column is None:
        # The original index is the declared wide person axis.
        persons = response_table.frame.index.tolist()
        columns = list(frame.columns)
    else:
        person_column = identifier(person_column, "person_id_column")
        if person_column not in frame:
            raise ValueError(f"Missing person ID column {person_column!r}")
        persons = list(frame[person_column])
        columns = [column for column in frame if column != person_column]
    persons = identifiers(persons, "person_id")
    if len(set(persons)) != len(persons):
        raise ValueError("Wide responses require unique person IDs")
    if not columns:
        raise ValueError("Wide responses require at least one response column")
    comparison = response_table.format == "comparison_wide"
    if comparison:
        columns = [identifier(column, "response column") for column in columns]
        mapping = {}
        for spec in response_table.comparison_columns:
            if not isinstance(spec, ComparisonColumn):
                raise TypeError("comparison_columns must contain ComparisonColumn declarations")
            column = identifier(spec.column, "comparison column")
            if column in mapping:
                raise ValueError(f"Duplicate comparison mapping for {column!r}")
            mapping[column] = dict(
                block_id=spec.block_id, statement_1=spec.statement_1, statement_2=spec.statement_2
            )
        if set(mapping) != set(columns):
            raise ValueError("comparison_columns must map every wide response column exactly once")
        targets = {
            field: identifiers((mapping[col][field] for col in columns), f"responses.{field}")
            for field in ("block_id", "statement_1", "statement_2")
        }
    else:
        if response_table.comparison_columns:
            raise ValueError("comparison_columns requires comparison_wide format")
        columns = identifiers(columns, f"responses.{unit_column}")
        targets = {unit_column: columns}
    return _records(
        {
            "person_id": np.repeat(np.asarray(persons, dtype=object), len(columns)),
            **{
                field: np.tile(np.asarray(labels, dtype=object), len(persons))
                for field, labels in targets.items()
            },
            "response": frame[columns].to_numpy(dtype=object).ravel(),
        }
    )


def has_statement_rows(storage_format):
    return isinstance(storage_format, str) and (
        storage_format == "statement_rank" or storage_format.startswith("comparison_")
    )


def _statement_order(units, statements, positions):
    """Key one-based presentation positions by the supplied unit and statement identities."""
    keys = pd.MultiIndex.from_arrays((units, statements))
    return pd.Series(np.asarray(positions, dtype=np.int64), index=keys)


def frozen_statement_order(design, *, indexed=False):
    """Read presentation order from the frozen block membership array."""
    membership = design.fc_statement
    block, position = np.nonzero(membership >= 0)
    statements = membership[block, position]
    if not indexed:
        block = design.blocks[block]
        statements = design.statement_labels[statements]
    return _statement_order(block, statements, position + 1)


def _member_positions(order, units, statements):
    keys = pd.MultiIndex.from_arrays((units, statements))
    return order.reindex(keys, fill_value=-1).to_numpy()


def _comparison_member_positions(order, units, first, second):
    """Look up both statement sides in one pass through the same membership index."""
    return _member_positions(order, np.tile(units, 2), np.concatenate((first, second))).reshape(
        2, len(units)
    )


def _normalize_id_columns(rows, columns):
    for column in columns:
        if column in rows:
            rows[column] = pd.Series(identifiers(rows[column], f"responses.{column}"), dtype=object)


def _source_rows(table, units, *, unit_column, purpose):
    storage_format = table.format
    if not isinstance(storage_format, str) or storage_format not in _FORMATS:
        raise ValueError(
            f"Unknown response format {storage_format!r}; expected one of {sorted(_FORMATS)}"
        )
    if storage_format not in _FORMAT_SPECS[unit_column, purpose]:
        raise ValueError(
            f"{storage_format!r} is incompatible with this channel and purpose={purpose!r}"
        )
    if storage_format.endswith("_wide"):
        rows = _wide_rows(table, unit_column=unit_column)
    else:
        if table.person_id_column is not None or table.comparison_columns:
            raise ValueError("person_id_column and comparison_columns apply only to wide formats")
        required = ["person_id", unit_column]
        if storage_format.startswith("comparison"):
            required.extend(("statement_1", "statement_2"))
        if storage_format == "statement_rank":
            required.extend(("statement_id", "rank"))
        elif purpose == "observed":
            required.append("response")
        rows = _frame(table.frame, required, "responses")
        _normalize_id_columns(
            rows, ("person_id", unit_column, "statement_id", "statement_1", "statement_2")
        )
    if any(unit not in units for unit in rows[unit_column].unique()):
        raise ValueError("Responses contain unknown units")
    rows["unit_id"] = rows[unit_column].astype(object)
    if purpose == "generate":
        if "response" in rows and any(not _missing(v) for v in rows.response):
            raise ValueError("Generation schedules cannot contain response values")
        rows["response"] = None
    return rows


def _statement_ranks(frame, units, order):
    frame["_position"] = _member_positions(order, frame.unit_id, frame.statement_id)
    rows = []
    for (person, block), selected in frame.groupby(["person_id", "unit_id"], sort=False):
        positions = selected.pop("_position")
        if (positions < 0).any() or not positions.is_unique:
            raise ValueError(f"Person {person!r}, block {block!r}: duplicate or unknown statements")
        size = units[block].size
        preference = [None] * size
        for position, value in zip(positions, selected["rank"], strict=True):
            if _missing(value):
                continue
            rank = _integer(value, "rank")
            if not 1 <= rank <= size or preference[rank - 1] is not None:
                raise ValueError(f"Person {person!r}, block {block!r}: invalid or tied ranks")
            preference[rank - 1] = position
        record = dict(person_id=person, unit_id=block, response=tuple(preference))
        if "status" in selected:
            states = tuple(dict.fromkeys(selected.status))
            if len(states) != 1:
                raise ValueError("Statement-rank rows require one status per person/block")
            record["status"] = states[0]
        rows.append(record)
    fields = ["person_id", "unit_id", "response"]
    if "status" in frame:
        fields.append("status")
    return _records(rows, fields)


def _normalize_order(value, context, unit, expected):
    size, response_format = unit.size, unit.response_format
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"{context}: ranking strings must be JSON arrays") from error
    if _missing(value):
        return None
    value = _sequence(value, f"{context}: preference order")
    if len(value) != size:
        raise ValueError(f"{context}: expected a preference-order list of length {size}")
    order = tuple(None if _missing(v) else _integer(v, context) for v in value)
    positions = {i for i, v in enumerate(order) if v is not None}
    if not positions:
        return None
    if positions != expected:
        raise ValueError(
            f"{context}: unknown ranks do not match declared {response_format} response_format"
        )
    known = [order[i] for i in positions]
    if len(set(known)) != len(known) or any(not 1 <= v <= size for v in known):
        raise ValueError(f"{context}: choices must be distinct positions in 1..{size}")
    return order


def _inside_unit_interval(value):
    return np.isfinite(value) & (0 < value) & (value < 1)


def _normalize_scalar(value, context, *, continuous, categories):
    if _missing(value):
        return None
    if continuous:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not _inside_unit_interval(value)
        ):
            raise ValueError(f"{context}: response must be finite with 0 < y < 1")
        return float(value)
    # Genuine NA cells can promote an integer category column to floating dtype.
    if isinstance(value, Real) and not isinstance(value, Integral):
        value = _integer(value, f"{context}: category")
    value = identifier(value, f"{context}: category")
    if value not in categories:
        raise ValueError(f"{context}: unknown category {value!r}; expected {categories!r}")
    return value


def normalize_administration(value, units, *, unit_column, allowed_statuses):
    """Validate a labelled table on the canonical person/unit/status columns."""
    if value is None:
        return None
    frame = _frame(value, ("person_id", unit_column, "status"), "administration")
    for name in ("person_id", unit_column):
        frame[name] = pd.Series(
            [identifier(v, f"administration.{name}") for v in frame[name]], dtype=object
        )
    frame["unit_id"] = frame[unit_column].astype(object)
    if any(unit not in units for unit in frame.unit_id.unique()):
        raise ValueError("Administration contains unknown units")
    if frame.duplicated(["person_id", "unit_id"]).any():
        raise ValueError("Duplicate person/unit administration entries")
    if any(not isinstance(v, str) or v not in allowed_statuses for v in frame.status):
        raise ValueError(f"Administration status must be one of {sorted(allowed_statuses)}")
    return frame[["person_id", "unit_id", "status"]]


def _integer_indices(values):
    return values.dtype.kind in "iu" or (
        values.dtype.kind == "O"
        and all(
            isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))
            for value in values
        )
    )


def _ordered_pair(first, second):
    """Return canonical local positions and the direction of the source pair."""
    return np.minimum(first, second), np.maximum(first, second), first > second


def _schedule_positions(source, design, person, unit):
    """Validate scheduled comparison keys and return canonical member positions."""
    positions = np.full((len(unit), 2), -1, dtype=np.int64)
    reversed_pair = np.zeros(len(unit), dtype=bool)
    names = ["schedule_statement_1", "schedule_statement_2"]
    if any(name not in source for name in names):
        raise ValueError("A generation schedule requires both statement index arrays")
    if any(source[name].dims != ("schedule",) for name in names):
        raise ValueError("Schedule statement indices must use the 'schedule' row dimension")
    first, second = (source[name].values for name in names)
    if not (_integer_indices(first) and _integer_indices(second)):
        raise ValueError("Schedule statement indices must be integers")
    pair = (first != -1) | (second != -1)
    if np.isin(unit[~pair], design.pair_unit).any():
        raise ValueError("Comparison models require scheduled statement pairs")
    if pair.any():
        block = design.unit_block[unit[pair]]
        if np.any(block < 0):
            raise ValueError("Item schedules use statement indices -1")
        order = frozen_statement_order(design, indexed=True)
        a, b = _comparison_member_positions(order, block, first[pair], second[pair])
        if np.any((a < 0) | (b < 0) | (a == b)):
            raise ValueError("Schedule comparisons must name two distinct unit members")
        left, right, reversed_pair[pair] = _ordered_pair(a - 1, b - 1)
        positions[pair] = np.column_stack((left, right))
    key = pd.MultiIndex.from_arrays((person, unit, *positions.T))
    if not key.is_unique:
        raise ValueError("The generation schedule contains duplicate events")
    return positions, reversed_pair, pair


def normalize_indexed_administration(
    source, design: MeasurementDesign, *, purpose, default_people=()
):
    """Validate indexed administration and preserve its frozen entity positions."""
    generate = purpose == "generate"
    prefix = "schedule" if "schedule_person" in source else "administration"
    required = [f"{prefix}_{field}" for field in ("person", "unit", "status")]
    if any(name not in source for name in required):
        raise ValueError("administration requires person, unit and status index arrays")
    if any(source[name].dims != (prefix,) for name in required):
        raise ValueError(f"administration arrays must use the {prefix!r} row dimension")
    for name, expected in (
        ("unit", np.arange(len(design.units))),
        ("unit_id", design.unit_ids),
        ("unit_channel", design.unit_channels),
    ):
        if name in source.coords and (
            source[name].dims != ("unit",) or not np.array_equal(source[name], expected)
        ):
            raise ValueError("Schedule unit coordinates must match the frozen measurement design")
    ids = source.person.values if "person" in source.coords else default_people
    people = tuple(identifier(value, "person_id") for value in ids)
    if len(set(people)) != len(people) or generate and not people:
        raise ValueError("Administration person labels must be nonempty and unique")
    person, unit, status = (source[name].values for name in required)
    for positions, count in ((person, len(people)), (unit, len(design.units))):
        if not _integer_indices(positions) or np.any((positions < 0) | (positions >= count)):
            raise ValueError("administration contains an invalid person or unit index")
    person, unit = person.astype(np.intp, copy=False), unit.astype(np.intp, copy=False)
    _, allowed = _RESPONSE_STATES[purpose]
    if not pd.Index(status).isin(allowed).all():
        raise ValueError(f"Administration status must be one of {sorted(allowed)}")
    columns = ["person", "unit", "status"]
    rows = pd.DataFrame(dict(person=person, unit=unit, status=status))
    if prefix == "schedule":
        positions, reversed_pair, pair = _schedule_positions(source, design, person, unit)
        if generate:
            if np.intersect1d(unit[pair], unit[~pair]).size:
                raise ValueError("One unit cannot mix block events and scheduled comparisons")
            rows[list(_PAIR_POSITIONS)] = positions
            rows["pair_reversed"] = reversed_pair
    # Keep channel order from the frozen layout and row order within each channel.
    channels = design.unit_channels
    codes = pd.Categorical(channels[unit], categories=pd.unique(channels)).codes
    rows = rows.iloc[np.argsort(codes, kind="stable")].reset_index(drop=True)
    parents = rows.groupby(columns[:2], sort=False).ngroup().to_numpy(dtype=np.int64)
    admin = rows.loc[~pd.Index(parents).duplicated(), columns].reset_index(drop=True)
    if np.any(admin.status.to_numpy()[parents] != rows.status.to_numpy()):
        raise ValueError("administration has conflicting person/unit statuses")
    scheduled = pd.DataFrame(columns=["status", "response", "administration_index", *_PAIR_FIELDS])
    if generate and prefix == "schedule":
        scheduled = rows[["status", *_PAIR_FIELDS]].assign(
            response=None, administration_index=parents
        )
    return admin, people, scheduled


_SCALAR_RESPONSE_TYPES = {
    str,
    int,
    float,
    np.str_,
    type(None),
    type(pd.NA),
    type(pd.NaT),
    *(
        np.dtype(code).type
        for code in ("i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8")
    ),
}


def _response_values(rows, unit, *, reverse):
    """Normalize one unit's values and orient comparisons to its presentation order."""
    raw = rows.response.to_numpy()
    result = np.full(len(raw), None, dtype=object)

    def context(index):
        return f"Person {rows.person_id.iloc[index]!r}, unit {unit.unit_id!r}"

    response_format = unit.response_format
    if reverse is None and response_format is not None:
        size = unit.size
        expected = {"rank": set(range(size)), "pick": {0}, "mole": {0, size - 1}}[response_format]
        result[:] = [
            _normalize_order(value, context(i), unit, expected) for i, value in enumerate(raw)
        ]
        return result

    scale = unit.scale
    if response_format is not None:
        continuous, categories = False, (0, 1)
    else:
        continuous, categories = scale.kind == "unit_interval", scale.categories

    def normalize(value, index):
        return _normalize_scalar(
            value, context(index), continuous=continuous, categories=categories
        )

    if (
        raw.dtype.type not in _SCALAR_RESPONSE_TYPES
        and not {type(value) for value in raw} <= _SCALAR_RESPONSE_TYPES
    ):
        result[:] = [normalize(value, i) for i, value in enumerate(raw)]
    else:
        positions = np.flatnonzero(pd.notna(raw))
        values = raw[positions]
        if continuous:
            # Reuse normalize's format errors for invalid values in the vectorized path.
            if values.dtype.kind in "OU" and any(isinstance(value, str) for value in values):
                bad = next(i for i in positions if isinstance(raw[i], str))
                normalize(raw[bad], bad)
            numeric = np.asarray(values, dtype=float)
            if (invalid := np.flatnonzero(~_inside_unit_interval(numeric))).size:
                bad = positions[invalid[0]]
                normalize(raw[bad], bad)
            result[positions] = numeric
        else:
            codes, unique = pd.factorize(values, sort=False)
            first = positions[~pd.Index(codes).duplicated()]
            converted = np.asarray(
                [normalize(value, i) for value, i in zip(unique, first, strict=True)],
                dtype=object,
            )
            result[positions] = converted[codes]

    if reverse is not None and (flipped := np.flatnonzero(reverse & pd.notna(result))).size:
        if continuous:
            reflected = 1 - np.asarray(result[flipped], dtype=float)
            if (invalid := np.flatnonzero(~_inside_unit_interval(reflected))).size:
                raise ValueError(
                    f"{context(flipped[invalid[0]])}: "
                    "reversed response cannot be represented in (0,1)"
                )
            result[flipped] = reflected
        else:
            reverse_category = dict(zip(categories, categories[::-1], strict=True))
            result[flipped] = pd.Series(result[flipped], dtype=object).map(reverse_category)
    return result


def _reject_response_rows(frame, mask, message):
    bad = np.flatnonzero(mask)
    if len(bad):
        row = frame.iloc[bad[0]]
        raise ValueError(f"Person {row.person_id!r}, unit {row.unit_id!r}: {message}")


def _orient_comparisons(frame, order, *, comparison):
    """Validate response keys after orienting comparison rows by member position."""
    keys = list(_RESPONSE_KEYS)
    reverse = None
    if comparison:
        first, second = _comparison_member_positions(
            order, frame.unit_id, frame.statement_1, frame.statement_2
        )
        _reject_response_rows(
            frame,
            (first < 0) | (second < 0) | (first == second),
            "comparisons require two distinct member statements",
        )
        frame["position_1"], frame["position_2"], reverse = _ordered_pair(first - 1, second - 1)
        keys += _PAIR_POSITIONS
    _reject_response_rows(
        frame,
        frame.duplicated(keys).to_numpy(),
        "duplicate response, including reversed comparisons",
    )
    return keys, reverse


def normalize_responses(
    responses: ResponseTable | None,
    units: Mapping[str | int, UnitRecord],
    *,
    channel: str,
    purpose: str,
    order: pd.Series | None = None,
    administration: pd.DataFrame | None = None,
) -> ResponseChannel:
    """Align responses to administration, including an omitted scoring channel."""
    unit_column = UNIT_COLUMNS[channel]
    if responses is None:
        frame = pd.DataFrame(columns=_RESPONSE_KEYS)
        comparison = False
    else:
        frame = _source_rows(responses, units, unit_column=unit_column, purpose=purpose)
        if responses.format == "statement_rank":
            frame = _statement_ranks(frame, units, order)
        comparison = responses.format.startswith("comparison")
    active_status, _ = _RESPONSE_STATES[purpose]
    generate = purpose == "generate"
    keys, reverse = _orient_comparisons(frame, order, comparison=comparison)
    values = np.full(len(frame), None, dtype=object)
    for label, selected in frame.groupby("unit_id", sort=False).indices.items():
        unit = units[label]
        if (
            not comparison
            and unit_column == UNIT_COLUMNS["fc"]
            and unit.response_format is None
            and unit.size != 2
        ):
            raise ValueError("block-level intensity responses require two statements")
        if generate:
            continue
        values[selected] = _response_values(
            frame.iloc[selected],
            unit,
            reverse=None if reverse is None else reverse[selected],
        )
    states, parents = _response_statuses(frame, pd.notna(values), administration, purpose)
    normalized = frame[keys].reset_index(drop=True).assign(response=values, status=states)
    if comparison:
        normalized["pair_reversed"] = reverse
    administration, parents = _complete_administration(
        normalized, administration, parents, active_status=active_status
    )
    normalized["administration_index"] = parents
    people = tuple(
        dict.fromkeys((*normalized.person_id.unique(), *administration.person_id.unique()))
    )
    return ResponseChannel(
        channel, normalized, administration, None if responses is None else responses.format, people
    )


def _response_statuses(frame, present, administration, purpose):
    """Resolve row status and link responses to explicit administration when supplied."""
    active_status, allowed_statuses = _RESPONSE_STATES[purpose]
    default = (
        np.where(present, "answered", "missing")
        if active_status == "answered"
        else np.full(len(frame), "scheduled", dtype=object)
    )
    parents = None
    if administration is not None:
        admin_keys = pd.MultiIndex.from_frame(administration[["person_id", "unit_id"]])
        row_keys = pd.MultiIndex.from_frame(frame[["person_id", "unit_id"]])
        parents = admin_keys.get_indexer(row_keys)
        _reject_response_rows(frame, parents < 0, "response is absent from administration")
        inherited = administration.status.to_numpy()[parents]
        default = np.where(inherited == active_status, default, inherited)
    states = frame.status.to_numpy() if "status" in frame else default
    _reject_response_rows(
        frame,
        ~pd.Series(states).isin(allowed_statuses).to_numpy(),
        f"status must be one of {sorted(allowed_statuses)}",
    )
    if active_status == "answered":
        _reject_response_rows(
            frame,
            (states == active_status) != present,
            "response status conflicts with response presence",
        )
    if administration is not None:
        _reject_response_rows(
            frame,
            (inherited != active_status) & (states != inherited),
            "response status conflicts with administration",
        )
    return states, parents


def _complete_administration(normalized, administration, parents, *, active_status):
    """Infer missing administration or check that every declared active unit has a row."""
    if administration is None:
        # Active answers dominate genuine nonresponse states. Without any active
        # answer, all states in a person/unit must agree.
        names = [active_status, *sorted(OBSERVED_STATUSES - {active_status})]
        compact = normalized[["person_id", "unit_id"]].copy()
        compact["_status"] = normalized.status.map({name: i for i, name in enumerate(names)})
        group = compact.groupby(["person_id", "unit_id"], sort=False)
        parents = group.ngroup().to_numpy()
        reduction = group["_status"].agg(["min", "max"])
        if ((reduction["min"] != 0) & (reduction["min"] != reduction["max"])).any():
            raise ValueError("Nonresponse comparison statuses conflict within person/unit")
        administration = reduction.reset_index()[["person_id", "unit_id"]]
        administration["status"] = reduction["min"].map(dict(enumerate(names))).to_numpy()
        administration = administration.astype(object)
    else:
        has_response = np.zeros(len(administration), dtype=bool)
        has_response[parents[normalized.status.to_numpy() == active_status]] = True
        missing = (administration.status.to_numpy() == active_status) & ~has_response
        if missing.any():
            row = administration.iloc[np.flatnonzero(missing)[0]]
            raise ValueError(
                f"Active administration entry {(row.person_id, row.unit_id)!r} "
                "has no response/schedule"
            )
    return administration, parents


def normalize_channel(
    source: FCInput | ItemInput, *, purpose: str, design: DesignChannel | None = None
) -> ResponseChannel:
    """Normalize a complete input against its resolved catalogue."""
    if design is None:
        design = normalize_design(source)
    frame = design.design
    order = (
        _statement_order(frame.block_id, frame.statement_id, frame.position)
        if design.channel == "fc" and has_statement_rows(source.responses.format)
        else None
    )
    return normalize_responses(
        source.responses,
        design.units,
        channel=design.channel,
        purpose=purpose,
        order=order,
        administration=normalize_administration(
            source.administration,
            design.units,
            unit_column=UNIT_COLUMNS[design.channel],
            allowed_statuses=_RESPONSE_STATES[purpose][1],
        ),
    )


def _labelled_administration(value, channels):
    if value is None:
        return {}
    if isinstance(value, pd.DataFrame):
        if "channel" in value:
            if set(value.channel) - set(channels):
                raise ValueError("administration contains an unknown channel")
            return {
                name: rows.drop(columns="channel")
                for name, rows in value.groupby("channel", sort=False)
            }
        if len(channels) != 1:
            raise ValueError("Mixed administration requires a channel column or fc/items mapping")
        return {channels[0]: value}
    if not isinstance(value, Mapping) or set(value) - set(channels):
        raise TypeError("administration must be a Dataset, DataFrame or fc/items table mapping")
    return value


def normalize_new_channels(
    design: MeasurementDesign,
    default_people: np.ndarray,
    responses: ResponseTable | Mapping[str, ResponseTable],
    administration,
) -> tuple[list[ResponseChannel], tuple, set[str]]:
    """Align scoring channels and preserve indexed administration order when supplied."""
    units = design.units_by_channel
    names = tuple(units)
    if isinstance(responses, ResponseTable):
        if len(names) != 1:
            raise ValueError("Mixed new responses require an fc/items mapping")
        responses = {names[0]: responses}
    if not isinstance(responses, Mapping) or set(responses) - set(names):
        raise TypeError("new responses must be ResponseTable or an fc/items mapping")
    if any(not isinstance(value, ResponseTable) for value in responses.values()):
        raise TypeError("Each response channel must be a ResponseTable")
    indexed = isinstance(administration, xr.Dataset)
    if indexed:
        rows, people, _ = normalize_indexed_administration(
            administration, design, purpose="observed", default_people=default_people
        )
        # Labels match raw answers. The validated positions stay attached to each row.
        rows = rows.assign(
            person_id=np.asarray(people, dtype=object)[rows.person],
            unit_id=design.unit_ids[rows.unit],
        )
        channels = design.unit_channels[rows.unit]
        administration = {name: rows.loc[channels == name] for name in names}
    else:
        administration = {
            name: normalize_administration(
                rows,
                units[name],
                unit_column=UNIT_COLUMNS[name],
                allowed_statuses=OBSERVED_STATUSES,
            )
            for name, rows in _labelled_administration(administration, names).items()
        }
        people = ()
    people = dict.fromkeys(people)
    channels = []
    for name in names:
        fc = name == "fc"
        source = responses.get(name)
        input_format = None if source is None else source.format
        order = frozen_statement_order(design) if fc and has_statement_rows(input_format) else None
        channel = normalize_responses(
            source,
            units[name],
            channel=name,
            purpose="observed",
            order=order,
            administration=administration.get(name),
        )
        people.update(dict.fromkeys(channel.people))
        channels.append(channel)
    if not people:
        raise ValueError("New responses or administration must identify at least one person")
    return channels, tuple(people), units.keys() - responses.keys()
