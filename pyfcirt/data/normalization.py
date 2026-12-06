"""Normalize raw declarations, responses and administration into aligned channel rows."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from pyfcirt.common.validation import identifier, identifiers, require_frame
from pyfcirt.data.design import (
    BlockSpec,
    CategoryScale,
    ComparisonColumn,
    FCDesignMapping,
    FCInput,
    ItemDesignMapping,
    ItemInput,
    ItemOverride,
    ResponseTable,
    UnitIntervalScale,
    fc_membership_table,
)

OBSERVED_STATUSES = frozenset({"answered", "missing", "refused", "not_administered"})
SCHEDULE_STATUSES = (OBSERVED_STATUSES - {"answered"}) | {"scheduled"}
UNIT_COLUMNS = {"fc": "block_id", "items": "item_id"}
_RESPONSE_STATES = {
    "observed": ("answered", OBSERVED_STATUSES),
    "generate": ("scheduled", SCHEDULE_STATUSES),
}
_RESPONSE_FORMATS = frozenset({"rank", "pick", "mole", None})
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


@dataclass(frozen=True, slots=True, kw_only=True)
class NormalizedChannel:
    """Validated channel with its local administration and comparison positions."""

    channel: str
    tables: Mapping[str, pd.DataFrame]
    input_format: str | None
    people: tuple


def _missing(value):
    if not pd.api.types.is_scalar(value):
        return False
    result = pd.isna(value)
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _integer(value, context):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value != int(value)
    ):
        raise ValueError(f"{context} must be a finite integer; got {value!r}")
    return int(value)


def _frame(value, required, name):
    require_frame(value, required, name)
    if not value.columns.is_unique:
        raise ValueError(f"{name} has duplicate columns")
    result = value.copy(deep=True).reset_index(drop=True)
    for column in result:
        # Only object cells need inspection; frozen model declarations remain shared.
        if (name == "design" and column == "model") or not pd.api.types.is_object_dtype(
            result[column]
        ):
            continue
        kinds = {type(v) for v in result[column].to_numpy()}
        immutable = all(
            kind in {str, int, float, bool, complex, type(None)}
            or issubclass(kind, (np.integer, np.floating, np.bool_, np.str_))
            for kind in kinds
        )
        if not immutable:
            result[column] = pd.Series([deepcopy(v) for v in result[column]], dtype=object)
    return result


def _records(rows, columns=None):
    """Keep heterogeneous label types and nested events out of pandas coercion."""
    return pd.DataFrame(rows, columns=columns, dtype=object)


def _sequence(values, context):
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence | np.ndarray):
        raise TypeError(f"{context} must be an ordered sequence")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"{context} must be one-dimensional")
    return tuple(values)


def _categories(values, context):
    values = tuple(identifier(v, f"{context} category") for v in _sequence(values, context))
    if len(values) < 2 or len(set(values)) != len(values):
        raise ValueError(f"{context} must contain at least two unique ordered categories")
    return values


def _mapping_design(value, *, fc):
    expected = FCDesignMapping if fc else ItemDesignMapping
    if not isinstance(value, (Mapping, expected)):
        raise TypeError("design must be a canonical DataFrame, design string or design mapping")
    if isinstance(value, Mapping):
        allowed = {"traits", "blocks", "keying"} if fc else {"traits"}
        if set(value) - allowed or not (allowed - {"keying"}) <= value.keys():
            raise ValueError(f"design mapping fields must be {sorted(allowed)}")
        value = expected(**value)
    if not isinstance(value.traits, Mapping) or not value.traits:
        raise TypeError("design.traits must be a nonempty mapping")
    assignments = {}
    for raw_trait, raw_members in value.traits.items():
        trait = identifier(raw_trait, "trait")
        members = _sequence(raw_members, f"Trait {trait!r} members")
        if not members:
            raise ValueError(f"Trait {trait!r} needs at least one member")
        for raw_member in members:
            member = identifier(raw_member, "statement_id" if fc else "item_id")
            if fc and member in assignments:
                raise ValueError(f"Statement {member!r} has multiple trait assignments")
            assignments.setdefault(member, []).append(trait)
    if not fc:
        return _records(
            [(item, trait) for item, values in assignments.items() for trait in values],
            ["item_id", "trait"],
        )
    if not isinstance(value.blocks, Mapping) or not value.blocks:
        raise TypeError("design.blocks must be a nonempty mapping")
    if value.keying is not None and not isinstance(value.keying, Mapping):
        raise TypeError("design.keying must be a mapping")
    keying = {} if value.keying is None else value.keying
    for statement in keying:
        identifier(statement, "keying statement_id")
    if set(keying) - set(assignments):
        raise ValueError("keying refers to unknown statements")
    blocks = {}
    for raw_block, raw_members in value.blocks.items():
        block = identifier(raw_block, "block_id")
        members = _sequence(raw_members, f"Block {block!r} members")
        if len(members) < 2:
            raise ValueError(f"Block {block!r} needs at least two distinct statements")
        blocks[block] = [identifier(member, "statement_id") for member in members]
    return fc_membership_table(
        blocks, {statement: traits[0] for statement, traits in assignments.items()}, keying
    )


def _design_table(source, *, fc):
    value = source.design
    defaults, options = {}, {}
    if isinstance(value, pd.DataFrame):
        required = (
            ("block_id", "position", "statement_id", "trait", "keying")
            if fc
            else ("item_id", "trait")
        )
        table = _frame(value, required, "design")
    elif isinstance(value, str):
        from pyfcirt.data.design import parse_design, parse_item_design

        if fc:
            table, declarations = parse_design(value)
            defaults, options = declarations["defaults"], declarations["blocks"]
        else:
            table = parse_item_design(value)
    else:
        table = _mapping_design(value, fc=fc)
    if table.empty:
        raise ValueError("design must contain at least one unit")
    for column in ("block_id", "statement_id", "trait") if fc else ("item_id", "trait"):
        table[column] = pd.Series(identifiers(table[column], f"design.{column}"), dtype=object)
    if not fc:
        if table.duplicated(["item_id", "trait"]).any():
            raise ValueError("Duplicate item/trait design rows")
    else:
        table["position"] = [_integer(v, "position") for v in table.position]
        table["keying"] = [_integer(v, "keying") for v in table.keying]
        if not table.keying.isin((-1, 1)).all():
            raise ValueError("keying must be -1 or +1")
        if table.duplicated(["block_id", "statement_id"]).any():
            raise ValueError("A statement may appear only once in a block")
        optional = [column for column in ("location_side", "text") if column in table]
        checked = table if optional else table.loc[table.statement_id.duplicated(keep=False)]
        for statement, rows in checked.groupby("statement_id", sort=False):
            if rows.trait.nunique() != 1 or rows.keying.nunique() != 1:
                raise ValueError(f"Conflicting trait or keying for statement {statement!r}")
            for column in optional:
                if rows[column].nunique(dropna=False) != 1:
                    raise ValueError(f"Conflicting {column} for statement {statement!r}")
        codes, labels = pd.factorize(table.block_id, sort=False)
        positions = table.position.to_numpy()
        order = np.lexsort((positions, codes))
        sizes = np.bincount(codes)
        expected = np.arange(len(table)) - np.repeat(sizes.cumsum() - sizes, sizes) + 1
        bad = np.flatnonzero((sizes[codes[order]] < 2) | (positions[order] != expected))
        if len(bad):
            block = labels.tolist()[codes[order[bad[0]]]]
            raise ValueError(f"Block {block!r}: positions must be 1..K with K >= 2")
        table = table.iloc[order].reset_index(drop=True)
    if "location_side" in table:
        values = [
            None if _missing(v) else _integer(v, "location_side") for v in table.location_side
        ]
        if any(v is not None and v not in (-1, 0, 1) for v in values):
            raise ValueError("location_side must be -1, 0 or +1")
        table["location_side"] = pd.Series(values, dtype=object)
    return table, defaults, options


def _scale_record(value, *, unit, required=False):
    if value is None:
        if required:
            raise ValueError(f"Unit {unit!r} requires its complete declared scale")
        return dict(kind="none", categories=(), higher_prefers="first", labels=None)
    if not isinstance(value, CategoryScale | UnitIntervalScale):
        raise TypeError(f"Unit {unit!r}: scale must be CategoryScale or UnitIntervalScale")
    if not isinstance(value.higher_prefers, str) or value.higher_prefers not in {"first", "second"}:
        raise ValueError("scale.higher_prefers must be 'first' or 'second'")
    if isinstance(value, UnitIntervalScale):
        return dict(
            kind="unit_interval", categories=(), higher_prefers=value.higher_prefers, labels=None
        )
    categories = _categories(value.categories, f"Unit {unit!r} categories")
    labels = value.labels
    if labels is not None:
        labels = _sequence(labels, "scale.labels")
        if len(labels) != len(categories) or any(
            not isinstance(v, str) or not v.strip() for v in labels
        ):
            raise ValueError("scale.labels must contain one nonempty string per category")
    return dict(
        kind="category", categories=categories, higher_prefers=value.higher_prefers, labels=labels
    )


def model_declaration(value, *, channel):
    """Accept only current declarations; scientific resolution belongs to layout."""
    from pyfcirt.data.design import ModelDeclaration
    from pyfcirt.models.specification import MEASUREMENT_MODELS

    names = tuple(name for name, model in MEASUREMENT_MODELS.items() if model.channel == channel)
    if isinstance(value, str | ModelDeclaration):
        name = value if isinstance(value, str) else value.name
        if name not in names:
            raise ValueError(f"Unknown model {name!r}; expected one of {names!r}")
        options = {} if isinstance(value, str) else value.options
        return MEASUREMENT_MODELS[name](**options)
    if not any(type(value) is MEASUREMENT_MODELS[name] for name in names):
        raise TypeError(f"Model must be one of the declarations {names!r}")
    return value


def _measurement_options(values, *, channel, context):
    """Normalize every declaration through the same constructors and response_format vocabulary."""
    from pyfcirt.data.design import ModelDeclaration

    result = dict(values)
    if isinstance(result.get("model"), ModelDeclaration):
        context = f"{context}, line {result['model'].line}"
    try:
        if "model" in result:
            result["model"] = model_declaration(result["model"], channel=channel)
        if "response_format" in result and (
            result["response_format"] is not None
            and (
                not isinstance(result["response_format"], str)
                or result["response_format"] not in _RESPONSE_FORMATS
            )
        ):
            raise ValueError("response_format must be rank, pick, mole or None")
    except (TypeError, ValueError) as error:
        raise type(error)(f"{context}: {error}") from error
    return result


def _unit_override(value, *, fc, context):
    """Resolve the explicit fields of a block or item override."""
    declaration, fields = (
        (BlockSpec, ("model", "response_format", "scale"))
        if fc
        else (ItemOverride, ("model", "categories"))
    )
    if isinstance(value, declaration):
        return {
            field: option
            for field in fields
            if (option := getattr(value, field))
            is not (Ellipsis if field == "response_format" else None)
        }
    if isinstance(value, Mapping):
        if unknown := value.keys() - set(fields):
            raise ValueError(f"{context}: unknown override fields {sorted(unknown, key=repr)!r}")
        return dict(value)
    if not fc:
        raise TypeError(f"{context}: expected a model/categories mapping")
    values = _sequence(value, f"{context} override")
    if len(values) not in (1, 2):
        raise ValueError(f"{context}: expected [model] or [model, response_format]")
    return dict(zip(fields, values, strict=False))


def _design_row_options(columns, positions, *, channel, context):
    """Require declarations repeated across the same unit to agree."""
    from pyfcirt.models.priors import PriorPreparation

    result = {}
    for field, values in columns.items():
        declared = []
        for value in values[positions]:
            if value is Ellipsis:
                continue
            if _missing(value) and not (field == "response_format" and value is None):
                continue
            setting = _measurement_options({field: value}, channel=channel, context=context)
            declared.append(setting[field])
        if not declared:
            continue
        # Agreement includes identification, independently of parameter sharing.
        comparable = (
            [(type(value), PriorPreparation.key(vars(value))) for value in declared]
            if field == "model"
            else declared
        )
        if any(value != comparable[0] for value in comparable[1:]):
            raise ValueError(f"{context}: conflicting {field} declarations")
        result[field] = declared[0]
    return result


def _unit_overrides(declarations, groups, *, channel):
    """Validate override identities and normalize only explicitly supplied fields."""
    column = UNIT_COLUMNS[channel]
    fc = channel == "fc"
    overrides = {}
    if isinstance(declarations, Mapping):
        entries = declarations.items()
    else:
        declarations = _sequence(declarations, "Unit overrides")
        if any(not isinstance(value, BlockSpec if fc else ItemOverride) for value in declarations):
            raise TypeError("Unit overrides must be BlockSpec or ItemOverride declarations")
        entries = ((getattr(value, column), value) for value in declarations)
    for label, override in entries:
        unit = identifier(label, column)
        if unit not in groups:
            raise ValueError(f"Unknown {column} {unit!r} in overrides")
        if unit in overrides:
            raise ValueError(f"Duplicate override for {column} {unit!r}")
        context = f"{'Block' if fc else 'Item'} {unit!r}"
        overrides[unit] = _measurement_options(
            _unit_override(override, fc=fc, context=context), channel=channel, context=context
        )
    return overrides


def _resolved_units(design, *, channel, defaults, wildcard, inline_options, overrides):
    """Yield effective unit options in design order using the declared precedence."""
    if legacy := {"block_type", "item_type", "task"}.intersection(design.columns):
        raise ValueError(
            f"Unsupported legacy design columns {sorted(legacy)}; "
            "use 'model' and 'response_format' columns"
        )
    resolved_defaults = _measurement_options(defaults, channel=channel, context="Input defaults")
    resolved_defaults.update(
        _measurement_options(wildcard, channel=channel, context="String wildcard defaults")
    )
    column = UNIT_COLUMNS[channel]
    groups = design.groupby(column, sort=False, observed=True).indices
    overrides = _unit_overrides(overrides, groups, channel=channel)
    design_options = {
        field: design[field].to_numpy()
        for field in (("model", "response_format", "scale") if channel == "fc" else ("model",))
        if field in design
    }
    labels = design[column].to_numpy()
    for positions in groups.values():
        unit = labels[positions[0]]
        context = f"Unit {unit!r}"
        inline = _measurement_options(
            inline_options.get(unit, {}), channel=channel, context=context
        )
        inline.update(
            _design_row_options(design_options, positions, channel=channel, context=context)
        )
        yield unit, len(positions), resolved_defaults | inline | overrides.get(unit, {})


def _block_scale(unit, size, model, response_format, scale, *, beta, comparison_input):
    """Normalize the scale of a block and validate its declared response support."""
    if scale is None and response_format is None and not beta:
        # Declare binary support even when only one category was observed.
        scale = CategoryScale((0, 1))
    record = _scale_record(scale, unit=unit, required=response_format is None)
    if response_format is None:
        if size != 2 and not (model.comparison_based and comparison_input):
            raise ValueError("Raw block-level intensity responses require exactly two statements")
        if not (model.comparison_based or model.graded_events):
            raise ValueError(
                f"{type(model).__name__} requires a rank, pick or mole response_format"
            )
    if (
        response_format is not None
        and record["kind"] != "none"
        and not (
            record["kind"] == "category"
            and record["categories"] == (0, 1)
            and record["higher_prefers"] == "first"
        )
    ):
        raise ValueError(
            f"Unit {unit!r}: {response_format} requires scale omitted or "
            "CategoryScale((0, 1), higher_prefers='first'); "
            "use response_format=None for other preference scales"
        )
    return record


def _item_scale(unit, categories):
    """Normalize consecutive low-to-high item codes before building a unit record."""
    categories = _categories(categories, f"Item {unit!r}")
    if any(not isinstance(value, int) for value in categories) or any(
        upper != lower + 1 for lower, upper in zip(categories[:-1], categories[1:], strict=True)
    ):
        raise ValueError(
            f"Item {unit!r}: categories must be consecutive integers in increasing order"
        )
    return dict(kind="category", categories=categories, higher_prefers="first", labels=None)


def _unit_record(unit, model, *, channel, response_format, size, scale, beta):
    """Build one unit record from resolved and normalized declarations."""
    continuous = scale["kind"] == "unit_interval"
    if beta and not (continuous and response_format is None):
        raise ValueError(
            "Beta models require an explicit unit-interval scale and response_format=None"
        )
    if continuous and not beta:
        raise ValueError(
            f"{type(model).__name__} is categorical and cannot use a unit-interval scale"
        )
    if model.category_count is not None and len(scale["categories"]) != model.category_count:
        raise ValueError(
            f"{type(model).__name__} requires exactly {model.category_count} "
            "complete item categories"
        )
    return dict(
        channel=channel,
        unit_id=unit,
        model=model,
        response_format=response_format,
        size=size,
        scale=scale,
        likelihood_kind="rank" if model.augmented_ranking else "beta" if beta else "categorical",
    )


def _block_units(source, design, defaults, options):
    """Build FC unit records from their effective declarations."""
    input_format = source.responses.format
    comparison_input = isinstance(input_format, str) and input_format.startswith("comparison_")
    rows = []
    for unit, size, resolved in _resolved_units(
        design,
        channel="fc",
        defaults=dict(
            model=source.model, response_format=source.response_format, scale=source.scale
        ),
        wildcard=defaults,
        inline_options=options,
        overrides=source.blocks,
    ):
        model, response_format = resolved["model"], resolved["response_format"]
        beta = getattr(model, "link", "").startswith("beta_")
        scale = _block_scale(
            unit,
            size,
            model,
            response_format,
            resolved["scale"],
            beta=beta,
            comparison_input=comparison_input,
        )
        rows.append(
            _unit_record(
                unit,
                model,
                channel="fc",
                response_format=response_format,
                size=size,
                scale=scale,
                beta=beta,
            )
        )
    return _records(rows)


def _item_units(source, design, defaults, options):
    """Build single-item records from their effective declarations."""
    rows = []
    for unit, _, resolved in _resolved_units(
        design,
        channel="items",
        defaults=dict(model=source.model),
        wildcard=defaults,
        inline_options=options,
        overrides=source.items,
    ):
        scale = _item_scale(unit, resolved.get("categories", source.categories))
        rows.append(
            _unit_record(
                unit,
                resolved["model"],
                channel="items",
                response_format=None,
                size=1,
                scale=scale,
                beta=False,
            )
        )
    return _records(rows)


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


def frozen_statement_order(constant, *, indexed=False):
    """Read presentation order from the frozen block membership array."""
    membership = constant.fc_statement.values
    block, position = np.nonzero(membership >= 0)
    statements = membership[block, position]
    if not indexed:
        block = constant.block.values[block]
        statements = constant.statement_label.values[statements]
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


def _source_rows(table, units, order, *, unit_column, purpose):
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
    if storage_format == "statement_rank":
        rows = _statement_ranks(rows, units, order)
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
        size = units[block]["size"]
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


def _normalize_order(value, context, *, size, response_format, expected):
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


def _schedule_positions(source, constant, person, unit):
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
    if np.isin(unit[~pair], constant.pair_unit.values).any():
        raise ValueError("Comparison models require scheduled statement pairs")
    if pair.any():
        block = constant.unit_block.values[unit[pair]]
        if np.any(block < 0):
            raise ValueError("Item schedules use statement indices -1")
        order = frozen_statement_order(constant, indexed=True)
        a, b = _comparison_member_positions(order, block, first[pair], second[pair])
        if np.any((a < 0) | (b < 0) | (a == b)):
            raise ValueError("Schedule comparisons must name two distinct unit members")
        left, right, reversed_pair[pair] = _ordered_pair(a - 1, b - 1)
        positions[pair] = np.column_stack((left, right))
    key = pd.MultiIndex.from_arrays((person, unit, *positions.T))
    if not key.is_unique:
        raise ValueError("The generation schedule contains duplicate events")
    return positions, reversed_pair, pair


def normalize_indexed_administration(source, constant, *, purpose):
    """Validate indexed administration and preserve its frozen entity positions."""
    generate = purpose == "generate"
    prefix = "schedule" if "schedule_person" in source else "administration"
    required = [f"{prefix}_{field}" for field in ("person", "unit", "status")]
    if any(name not in source for name in required):
        raise ValueError("administration requires person, unit and status index arrays")
    if any(source[name].dims != (prefix,) for name in required):
        raise ValueError(f"administration arrays must use the {prefix!r} row dimension")
    for name in ("unit_id", "unit_channel"):
        if name in source.coords and not source[name].equals(constant[name]):
            raise ValueError("Schedule unit coordinates must match the frozen measurement design")
    ids = source.person if "person" in source.coords else constant.person
    people = tuple(identifier(value, "person_id") for value in ids.values)
    if len(set(people)) != len(people) or generate and not people:
        raise ValueError("Administration person labels must be nonempty and unique")
    person, unit, status = (source[name].values for name in required)
    for positions, count in ((person, len(people)), (unit, constant.sizes["unit"])):
        if not _integer_indices(positions) or np.any((positions < 0) | (positions >= count)):
            raise ValueError("administration contains an invalid person or unit index")
    person, unit = person.astype(np.intp, copy=False), unit.astype(np.intp, copy=False)
    _, allowed = _RESPONSE_STATES[purpose]
    if not pd.Index(status).isin(allowed).all():
        raise ValueError(f"Administration status must be one of {sorted(allowed)}")
    columns = ["person", "unit", "status"]
    rows = pd.DataFrame(dict(person=person, unit=unit, status=status))
    if prefix == "schedule":
        positions, reversed_pair, pair = _schedule_positions(source, constant, person, unit)
        if generate:
            if np.intersect1d(unit[pair], unit[~pair]).size:
                raise ValueError("One unit cannot mix block events and scheduled comparisons")
            rows[list(_PAIR_POSITIONS)] = positions
            rows["pair_reversed"] = reversed_pair
    # Keep channel order from the frozen layout and row order within each channel.
    channels = constant.unit_channel.values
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


def _response_values(rows, unit, *, label, reverse):
    """Normalize one unit's values and orient comparisons to its presentation order."""
    raw = rows.response.to_numpy()
    result = np.full(len(raw), None, dtype=object)

    def context(index):
        return f"Person {rows.person_id.iloc[index]!r}, unit {label!r}"

    response_format = unit["response_format"]
    if reverse is None and response_format is not None:
        size = unit["size"]
        expected = {"rank": set(range(size)), "pick": {0}, "mole": {0, size - 1}}[response_format]
        result[:] = [
            _normalize_order(
                value, context(i), size=size, response_format=response_format, expected=expected
            )
            for i, value in enumerate(raw)
        ]
        return result

    scale = unit["scale"]
    if response_format is not None:
        continuous, categories = False, (0, 1)
    else:
        continuous, categories = scale["kind"] == "unit_interval", scale["categories"]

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
    units: Mapping,
    *,
    unit_column: str,
    purpose: str,
    order: pd.Series | None = None,
    administration: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple]:
    """Align responses to administration, including an omitted scoring channel."""
    if responses is None:
        frame = pd.DataFrame(columns=_RESPONSE_KEYS)
        comparison = False
    else:
        frame = _source_rows(responses, units, order, unit_column=unit_column, purpose=purpose)
        comparison = responses.format.startswith("comparison")
    active_status, allowed_statuses = _RESPONSE_STATES[purpose]
    generate = purpose == "generate"
    keys, reverse = _orient_comparisons(frame, order, comparison=comparison)
    values = np.full(len(frame), None, dtype=object)
    for label, selected in frame.groupby("unit_id", sort=False).indices.items():
        unit = units[label]
        if (
            not comparison
            and unit_column == UNIT_COLUMNS["fc"]
            and unit["response_format"] is None
            and unit["size"] != 2
        ):
            raise ValueError("block-level intensity responses require two statements")
        if generate:
            continue
        values[selected] = _response_values(
            frame.iloc[selected],
            unit,
            label=label,
            reverse=None if reverse is None else reverse[selected],
        )
    states, parents = _response_statuses(
        frame,
        pd.notna(values),
        administration,
        active_status=active_status,
        allowed_statuses=allowed_statuses,
    )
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
    return normalized, administration, people


def _response_statuses(frame, present, administration, *, active_status, allowed_statuses):
    """Resolve row status and link responses to explicit administration when supplied."""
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


def normalize_channel(source: FCInput | ItemInput, *, purpose: str) -> NormalizedChannel:
    """Normalize a declared input, retaining complete support and actual missingness."""
    if not isinstance(source.responses, ResponseTable):
        raise TypeError("responses must be ResponseTable")
    fc = isinstance(source, FCInput)
    design, defaults, options = _design_table(source, fc=fc)
    if fc:
        units = _block_units(source, design, defaults, options)
        channel = "fc"
    else:
        units = _item_units(source, design, defaults, options)
        channel = "items"
    unit_column = UNIT_COLUMNS[channel]
    by_unit = units.set_index("unit_id").to_dict("index")
    order = (
        _statement_order(design.block_id, design.statement_id, design.position)
        if fc and has_statement_rows(getattr(source.responses, "format", None))
        else None
    )
    responses, administration, people = normalize_responses(
        source.responses,
        by_unit,
        unit_column=unit_column,
        purpose=purpose,
        order=order,
        administration=normalize_administration(
            source.administration,
            by_unit,
            unit_column=unit_column,
            allowed_statuses=_RESPONSE_STATES[purpose][1],
        ),
    )
    tables = dict(
        design=design,
        units=units,
        responses=responses,
        administration=administration,
    )
    if fc and source.statement_features is not None:
        features = _frame(source.statement_features, ("statement_id",), "statement_features")
        features["statement_id"] = identifiers(
            features.statement_id, "statement_features.statement_id"
        )
        if features.statement_id.duplicated().any() or set(features.statement_id) - set(
            design.statement_id
        ):
            raise ValueError("statement_features contains duplicate or unknown statements")
        tables["statement_features"] = features
    return NormalizedChannel(
        channel=channel,
        tables=tables,
        input_format=source.responses.format,
        people=people,
    )
