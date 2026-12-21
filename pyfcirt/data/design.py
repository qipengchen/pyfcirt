"""Validate measurement designs, resolve unit support and align population groups."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.common.validation import align_rows, identifier, identifiers, require_frame
from pyfcirt.data.inputs import (
    CategoryScale,
    FCInput,
    FCMeasurement,
    ItemInput,
    ItemMeasurement,
    ModelDeclaration,
    ResponseTable,
    UnitIntervalScale,
    fc_membership_table,
    parse_design,
    parse_item_design,
)

UNIT_COLUMNS = {"fc": "block_id", "items": "item_id"}
_RESPONSE_FORMATS = frozenset({"rank", "pick", "mole", None})


@dataclass(frozen=True, slots=True)
class ScaleSpec:
    """Complete response support in the declared preference direction."""

    kind: Literal["none", "category", "unit_interval"]
    categories: tuple[str | int, ...] = ()
    higher_prefers: Literal["first", "second"] = "first"
    labels: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class UnitRecord:
    """Effective declaration for one design unit, indexed during layout."""

    channel: Literal["fc", "items"]
    unit_id: str | int
    model: FCMeasurement | ItemMeasurement
    response_format: Literal["rank", "pick", "mole"] | None
    size: int
    scale: ScaleSpec
    likelihood_kind: Literal["rank", "beta", "categorical"]
    input_format: str | None = None
    unit_index: int = -1

    def to_metadata(self) -> dict:
        """Project the labelled dataset attributes without live model objects."""
        return dict(
            channel=self.channel,
            unit_index=self.unit_index,
            response_format=self.response_format,
            size=self.size,
            input_format=self.input_format,
            likelihood_kind=self.likelihood_kind,
            scale=dict(
                kind=self.scale.kind,
                higher_prefers=self.scale.higher_prefers,
                categories=list(self.scale.categories),
                labels=None if self.scale.labels is None else list(self.scale.labels),
            ),
        )


@dataclass(frozen=True, slots=True)
class DesignChannel:
    """Membership and effective declarations in first-seen unit order."""

    channel: Literal["fc", "items"]
    design: pd.DataFrame
    units: Mapping[str | int, UnitRecord]
    statement_features: pd.DataFrame | None = None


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
    if not isinstance(value, Mapping):
        raise TypeError("design must be a canonical DataFrame, design string or design mapping")
    allowed = {"traits", "blocks", "keying"} if fc else {"traits"}
    if set(value) - allowed or not (allowed - {"keying"}) <= value.keys():
        raise ValueError(f"design mapping fields must be {sorted(allowed)}")
    traits = value["traits"]
    if not isinstance(traits, Mapping) or not traits:
        raise TypeError("design.traits must be a nonempty mapping")
    assignments = {}
    for raw_trait, raw_members in traits.items():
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
    declared_blocks = value["blocks"]
    if not isinstance(declared_blocks, Mapping) or not declared_blocks:
        raise TypeError("design.blocks must be a nonempty mapping")
    keying = value.get("keying")
    if keying is None:
        keying = {}
    elif not isinstance(keying, Mapping):
        raise TypeError("design.keying must be a mapping")
    for statement in keying:
        identifier(statement, "keying statement_id")
    if set(keying) - set(assignments):
        raise ValueError("keying refers to unknown statements")
    blocks = {}
    for raw_block, raw_members in declared_blocks.items():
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
        return ScaleSpec("none")
    if not isinstance(value, CategoryScale | UnitIntervalScale):
        raise TypeError(f"Unit {unit!r}: scale must be CategoryScale or UnitIntervalScale")
    if not isinstance(value.higher_prefers, str) or value.higher_prefers not in {"first", "second"}:
        raise ValueError("scale.higher_prefers must be 'first' or 'second'")
    if isinstance(value, UnitIntervalScale):
        return ScaleSpec("unit_interval", higher_prefers=value.higher_prefers)
    categories = _categories(value.categories, f"Unit {unit!r} categories")
    labels = value.labels
    if labels is not None:
        labels = _sequence(labels, "scale.labels")
        if len(labels) != len(categories) or any(
            not isinstance(v, str) or not v.strip() for v in labels
        ):
            raise ValueError("scale.labels must contain one nonempty string per category")
    return ScaleSpec("category", categories, value.higher_prefers, labels)


def model_declaration(value, *, channel):
    """Accept only current declarations; scientific resolution belongs to layout."""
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


def _design_row_options(columns, positions, *, channel, context):
    """Require declarations repeated across the same unit to agree."""
    from pyfcirt.models.priors import PriorPreparation

    result = {}
    for field, values in columns.items():
        declared = []
        for value in values[positions]:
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
    if not isinstance(declarations, Mapping):
        raise TypeError(f"Unit overrides must be a mapping keyed by {column}")
    fields = {"model", "response_format", "scale"} if fc else {"model", "categories"}
    overrides = {}
    for label, override in declarations.items():
        unit = identifier(label, column)
        if unit not in groups:
            raise ValueError(f"Unknown {column} {unit!r} in overrides")
        context = f"{'Block' if fc else 'Item'} {unit!r}"
        if not isinstance(override, Mapping):
            raise TypeError(f"{context}: override must be a mapping")
        if unknown := override.keys() - fields:
            raise ValueError(f"{context}: unknown override fields {sorted(unknown, key=repr)!r}")
        overrides[unit] = _measurement_options(override, channel=channel, context=context)
    return overrides


def _resolved_units(source, design, wildcard, inline_options):
    """Resolve the declared precedence once, in design order."""
    fc = isinstance(source, FCInput)
    channel = "fc" if fc else "items"
    defaults = dict(model=source.model)
    if fc:
        defaults.update(response_format=source.response_format, scale=source.scale)
    else:
        defaults.update(categories=source.categories)
    overrides = source.blocks if fc else source.items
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
        resolved = resolved_defaults | inline | overrides.get(unit, {})
        model = resolved["model"]
        size = len(positions) if fc else 1
        response_format = resolved.get("response_format")
        beta = getattr(model, "link", "").startswith("beta_")
        if (
            fc
            and response_format is None
            and size != 2
            and not (
                model.comparison_based
                and isinstance(source.responses.format, str)
                and source.responses.format.startswith("comparison_")
            )
        ):
            raise ValueError("Raw block-level intensity responses require exactly two statements")
        scale = (
            _block_scale(unit, resolved, beta) if fc else _item_scale(unit, resolved["categories"])
        )
        continuous = scale.kind == "unit_interval"
        if beta and not (continuous and response_format is None):
            raise ValueError(
                "Beta models require an explicit unit-interval scale and response_format=None"
            )
        if continuous and not beta:
            raise ValueError(
                f"{type(model).__name__} is categorical and cannot use a unit-interval scale"
            )
        if model.category_count is not None and len(scale.categories) != model.category_count:
            raise ValueError(
                f"{type(model).__name__} requires exactly {model.category_count} "
                "complete item categories"
            )
        yield UnitRecord(
            channel,
            unit,
            model,
            response_format,
            size,
            scale,
            "rank" if model.augmented_ranking else "beta" if beta else "categorical",
            input_format=source.responses.format,
        )


def _block_scale(unit, resolved, beta) -> ScaleSpec:
    """Validate complete block support independently of observed values."""
    response_format, scale = resolved["response_format"], resolved["scale"]
    model = resolved["model"]
    if scale is None and response_format is None and not beta:
        # Declare binary support even when only one category was observed.
        scale = CategoryScale((0, 1))
    record = _scale_record(scale, unit=unit, required=response_format is None)
    if response_format is None:
        if not (model.comparison_based or model.graded_events):
            raise ValueError(
                f"{type(model).__name__} requires a rank, pick or mole response_format"
            )
    if (
        response_format is not None
        and record.kind != "none"
        and not (
            record.kind == "category"
            and record.categories == (0, 1)
            and record.higher_prefers == "first"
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
    return ScaleSpec("category", categories)


def _statement_features(features, design):
    if features is None:
        return None
    features = _frame(features, ("statement_id",), "statement_features")
    features["statement_id"] = identifiers(features.statement_id, "statement_features.statement_id")
    if features.statement_id.duplicated().any() or set(features.statement_id) - set(
        design.statement_id
    ):
        raise ValueError("statement_features contains duplicate or unknown statements")
    for column in features:
        if column == "statement_id":
            continue
        if isinstance(column, (bool, np.bool_)) or not isinstance(column, (str, int)):
            raise ValueError("Statement feature column names must be strings or integers")
        values = np.full(len(features), None, dtype=object)
        for index, value in enumerate(features[column]):
            if value is None or value is pd.NA:
                continue
            if not isinstance(value, (str, bool, int, float, np.integer, np.floating, np.bool_)):
                raise ValueError(
                    "Statement features must contain scalar numbers, strings or booleans"
                )
            if pd.isna(value):
                continue
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise ValueError("Numeric statement features must be finite or missing")
            values[index] = value.item() if isinstance(value, np.generic) else value
        features[column] = pd.Series(values, dtype=object)
    return features


def normalize_design(source: FCInput | ItemInput) -> DesignChannel:
    """Resolve one catalogue shared by layout and response ingestion."""
    if not isinstance(source.responses, ResponseTable):
        raise TypeError("responses must be ResponseTable")
    fc = isinstance(source, FCInput)
    design, defaults, options = _design_table(source, fc=fc)
    units = {u.unit_id: u for u in _resolved_units(source, design, defaults, options)}
    return DesignChannel(
        "fc" if fc else "items",
        design,
        MappingProxyType(units),
        _statement_features(source.statement_features, design) if fc else None,
    )


def select_units(design: xr.Dataset, blocks=None, items=None) -> list[int]:
    """Resolve ordered user labels using the typed block/item-to-unit relationship."""
    if blocks is None and items is None:
        return list(range(design.sizes["unit"]))
    units = []
    for axis, labels in (("block", blocks), ("item", items)):
        if labels is None:
            continue
        if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence | np.ndarray):
            raise TypeError("blocks and items must be ordered label sequences")
        labels = tuple(identifier(label, axis) for label in labels)
        positions = design.get_index(axis).get_indexer(labels)
        if len(set(labels)) != len(labels) or np.any(positions < 0):
            raise ValueError(f"Unknown or duplicate {axis} labels: {labels!r}")
        relation = design[f"unit_{axis}"].values
        members = np.flatnonzero(relation >= 0)
        inverse = np.full(design.sizes[axis], -1, dtype=np.intp)
        inverse[relation[members]] = members
        selected = inverse[positions]
        if np.any(selected < 0):
            raise KeyError(f"No unit for {axis} labels: {labels!r}")
        units.extend(selected.tolist())
    return units


def theta_target_indices(
    person_groups: np.ndarray, trait_count: int, *, by_group: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Bind person×trait targets to rows and frozen group-then-trait pools."""
    shape = (len(person_groups), trait_count)
    rows = np.broadcast_to(np.arange(shape[0], dtype=np.int64)[:, None], shape).copy()
    pools = np.broadcast_to(np.arange(trait_count, dtype=np.int64), shape).copy()
    if by_group:
        pools += person_groups[:, None] * trait_count
    return rows, pools


def _group_labels(person_data, group, positions, people):
    require_frame(person_data, (group,), "person_data")
    labels = person_data[group].iloc[positions]
    if (missing := labels.isna().to_numpy()).any():
        absent = people[missing][:10].tolist()
        raise ValueError(f"Population group {group!r} is missing for person IDs: {absent!r}")
    return pd.Index(identifiers(labels, group), dtype=object)


def fit_groups(
    person_data, person_ids, population
) -> tuple[dict, np.ndarray, tuple[np.ndarray, pd.Index] | None]:
    """Freeze group order and return the training-row alignment for reuse.

    Extra rows and unused columns are ignored; duplicate person IDs always fail.
    The presence of a theta regression is checked when regressions are prepared.
    """
    group = population.group
    reference = population.reference_group
    alignment = None
    if person_data is not None:
        keys = pd.DataFrame({"person_id": pd.Series(person_ids, dtype=object)})
        alignment = align_rows(person_data, keys, ("person_id",), "person_data")
    elif group is not None:
        raise ValueError("person_data is required for the population group column")
    groups = []
    if group is None:
        indices = np.zeros(len(person_ids), dtype=np.int64)
    else:
        labels = _group_labels(person_data, group, *alignment)
        indices, levels = pd.factorize(labels, sort=False)
        groups = levels.tolist()
        reference = groups[0] if reference is None else identifier(reference, group)
        if reference not in groups:
            raise ValueError(f"Unknown reference_group {reference!r}")
    recipe = dict(
        group=group,
        groups=groups,
        reference_group=reference,
        regression_by_group=population.regression_by_group,
        theta_residual_scale=population.theta_residual_scale,
        regression=None,
    )
    return recipe, indices, alignment


def apply_groups(
    recipe: Mapping, person_data: pd.DataFrame, positions: np.ndarray, people: pd.Index
) -> np.ndarray:
    """Encode the group labels of already matched people in the fitted order."""
    labels = _group_labels(person_data, recipe["group"], positions, people)
    indices = pd.Index(recipe["groups"], dtype=object).get_indexer(labels)
    if (unknown := indices < 0).any():
        raise ValueError(f"Unknown population groups: {labels[unknown].unique()[:10].tolist()!r}")
    return indices
