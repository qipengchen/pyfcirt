"""Validate measurement designs, resolve unit support and align population groups."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from functools import cached_property
from numbers import Real
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from scipy.cluster.hierarchy import DisjointSet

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
from pyfcirt.models.priors import PriorPreparation
from pyfcirt.models.specification import PopulationSpec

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


@dataclass(frozen=True, slots=True)
class DesignChannel:
    """Membership and effective declarations in first-seen unit order."""

    channel: Literal["fc", "items"]
    design: pd.DataFrame
    units: Mapping[str | int, UnitRecord]
    statement_features: pd.DataFrame | None = None


def readonly(values):
    """Expose a read-only view of a prepared NumPy array."""
    result = np.asarray(values).view()
    result.flags.writeable = False
    return result


def freeze_arrays(dataset):
    """Make owned preparation buffers safe to share with xarray results."""
    indexes = dataset.indexes
    for name, variable in dataset.variables.items():
        # IndexVariable.data can materialize a cast of the whole label column.
        values = indexes[name].values if name in indexes else variable.data
        if isinstance(values, np.ndarray):
            values.flags.writeable = False


@dataclass(frozen=True, slots=True)
class PopulationDomain:
    specification: PopulationSpec
    groups: tuple[str | int, ...]
    reference_group: str | int | None
    theta_parameterization: str

    @property
    def labels(self):
        return readonly(_labels(self.groups or ("all",)))

    def recipe(self, regression=None):
        spec = self.specification
        return dict(
            group=spec.group,
            groups=list(self.groups),
            reference_group=self.reference_group,
            regression_by_group=spec.regression_by_group,
            theta_residual_scale=spec.theta_residual_scale,
            regression=regression,
        )


@dataclass(frozen=True, slots=True)
class Cohort:
    people: np.ndarray
    person_keys: tuple[str, ...]
    person_group: np.ndarray

    def __post_init__(self):
        if (
            self.people.ndim != 1
            or self.people.shape != self.person_group.shape
            or len(self.people) != len(self.person_keys)
        ):
            raise ValueError("Conflicting preparation dimension 'person'")
        self.people.flags.writeable = self.person_group.flags.writeable = False


@dataclass(frozen=True, slots=True)
class OwnershipGroup:
    name: str
    channel: Literal["fc", "items"]
    units: tuple[int, ...]
    statement_indices: np.ndarray
    item_indices: np.ndarray | None


@dataclass(frozen=True)
class MeasurementDesign:
    """Person-independent entity axes, unit membership and identification inputs."""

    traits: np.ndarray
    blocks: np.ndarray
    items: np.ndarray
    statements: np.ndarray
    statement_labels: np.ndarray
    statement_channels: np.ndarray
    statement_trait: np.ndarray
    statement_keying: np.ndarray
    statement_location_side: np.ndarray
    statement_fix_loading: np.ndarray
    statement_fix_var: np.ndarray
    units: tuple[UnitRecord, ...]
    unit_block: np.ndarray
    unit_item: np.ndarray
    fc_statement: np.ndarray
    fc_size: np.ndarray
    item_q: np.ndarray
    item_location_side: np.ndarray
    item_fix_loading: np.ndarray
    item_statement: np.ndarray
    pair_positions: np.ndarray
    pair_unit: np.ndarray
    pair_statement_1: np.ndarray
    pair_statement_2: np.ndarray
    statement_features: Mapping[str | int, np.ndarray] | None
    population: PopulationDomain
    centered_index: np.ndarray
    noncentered_index: np.ndarray

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        axes = (
            self.traits,
            self.blocks,
            self.items,
            self.statements,
            self.pair_unit,
            self.centered_index,
            self.noncentered_index,
        )
        if any(axis.ndim != 1 for axis in axes):
            raise ValueError("Measurement axes must be one-dimensional")
        n, m, k = len(self.items), len(self.traits), len(self.pair_unit)
        partition = np.concatenate((self.centered_index, self.noncentered_index))
        if not np.array_equal(np.sort(partition), np.arange(m)):
            raise ValueError("Centered and noncentered indices must partition the trait axis")
        dimensions = (
            ((len(self.units),), (self.unit_block, self.unit_item)),
            (
                (len(self.statements),),
                (
                    self.statement_labels,
                    self.statement_channels,
                    self.statement_trait,
                    self.statement_keying,
                    self.statement_location_side,
                    self.statement_fix_loading,
                    self.statement_fix_var,
                    *(self.statement_features or {}).values(),
                ),
            ),
            ((len(self.blocks),), (self.fc_size,)),
            ((len(self.blocks), int(self.fc_size.max(initial=0))), (self.fc_statement,)),
            ((n, m), (self.item_q, self.item_location_side, self.item_fix_loading)),
            ((n,), (self.item_statement,)),
            ((k, 2), (self.pair_positions,)),
            ((k,), (self.pair_statement_1, self.pair_statement_2)),
        )
        for shape, arrays in dimensions:
            if any(value.shape != shape for value in arrays):
                raise ValueError(f"Conflicting preparation dimensions, expected {shape}")

    @cached_property
    def owners(self) -> tuple[OwnershipGroup, ...]:
        return _ownership(self)

    @cached_property
    def units_by_channel(self):
        channels = {}
        for unit in self.units:
            channels.setdefault(unit.channel, {})[unit.unit_id] = unit
        return MappingProxyType(
            {name: MappingProxyType(values) for name, values in channels.items()}
        )

    @cached_property
    def unit_ids(self):
        return readonly(_labels([unit.unit_id for unit in self.units]))

    @cached_property
    def unit_channels(self):
        return readonly([unit.channel for unit in self.units])

    @cached_property
    def unit_models(self):
        return readonly([type(unit.model).__name__ for unit in self.units])

    @cached_property
    def response_formats(self):
        return readonly([unit.response_format or "" for unit in self.units])

    @cached_property
    def centered_traits(self):
        return readonly(self.traits[self.centered_index])

    @cached_property
    def noncentered_traits(self):
        return readonly(self.traits[self.noncentered_index])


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


def select_units(design: MeasurementDesign | xr.Dataset, blocks=None, items=None) -> list[int]:
    """Resolve ordered user labels using the typed block/item-to-unit relationship."""
    live = isinstance(design, MeasurementDesign)
    if blocks is None and items is None:
        return list(range(len(design.units) if live else design.sizes["unit"]))
    units = []
    for axis, labels in (("block", blocks), ("item", items)):
        if labels is None:
            continue
        if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence | np.ndarray):
            raise TypeError("blocks and items must be ordered label sequences")
        labels = tuple(identifier(label, axis) for label in labels)
        index = (
            pd.Index(design.blocks if axis == "block" else design.items, dtype=object)
            if live
            else design.get_index(axis)
        )
        positions = index.get_indexer(labels)
        if len(set(labels)) != len(labels) or np.any(positions < 0):
            raise ValueError(f"Unknown or duplicate {axis} labels: {labels!r}")
        relation = getattr(design, f"unit_{axis}") if live else design[f"unit_{axis}"].values
        members = np.flatnonzero(relation >= 0)
        inverse = np.full(len(index), -1, dtype=np.intp)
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
    person_data, person_ids, population, *, theta_parameterization="centered"
) -> tuple[PopulationDomain, np.ndarray, tuple[np.ndarray, pd.Index] | None]:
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
    domain = PopulationDomain(population, tuple(groups), reference, theta_parameterization)
    return domain, indices, alignment


def apply_groups(
    domain: PopulationDomain, person_data: pd.DataFrame, positions: np.ndarray, people: pd.Index
) -> np.ndarray:
    """Encode the group labels of already matched people in the fitted order."""
    labels = _group_labels(person_data, domain.specification.group, positions, people)
    indices = pd.Index(domain.groups, dtype=object).get_indexer(labels)
    if (unknown := indices < 0).any():
        raise ValueError(f"Unknown population groups: {labels[unknown].unique()[:10].tolist()!r}")
    return indices


def _labels(values):
    result = np.empty(len(values), dtype=object)
    result[:] = list(values)
    return result


def _owner_key(specification):
    """Parameter-sharing compatibility; never use this to compare full declarations.

    Identification choices are pooled and checked later by the constraint builder.
    """
    options = {
        f.name: getattr(specification, f.name) for f in fields(specification) if f.name != "priors"
    }
    options.pop("reference_statements", None)
    options.pop("loading_anchors", None)
    return type(specification).__name__, PriorPreparation.key(options)


def _validate_real(value, column):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{column} must contain real numeric values or missing cells")


def _consistent_column(frame, identifier, column):
    """Align optional design declarations, rejecting conflicting shared values."""
    values = {}
    if column not in frame:
        return values
    for label, value in zip(frame[identifier], frame[column], strict=True):
        if pd.isna(value):
            continue
        _validate_real(value, column)
        if label in values and values[label] != value:
            raise ValueError(f"{identifier} {label!r}: conflicting {column} declarations")
        values[label] = value
    return values


def _ownership(design: MeasurementDesign):
    """Connect compatible units by declaration or shared statements."""
    units, unit_blocks, block_statements = design.units, design.unit_block, design.fc_statement
    components = DisjointSet(range(len(units)))
    memberships, declarations = {}, {}
    for index, unit in enumerate(units):
        spec = unit.model
        block = unit_blocks[index]
        key = unit.channel, _owner_key(spec)
        declaration = key, PriorPreparation.key(spec.priors)
        first = declarations.setdefault(declaration, index)
        if first != index:
            components.merge(index, first)
        if block >= 0:
            for statement in block_statements[block, : unit.size].tolist():
                first = memberships.setdefault((key, statement), index)
                if first != index:
                    components.merge(index, first)
    owners = []
    for group in sorted(components.subsets(), key=min):
        indices = tuple(sorted(group))
        channel = units[indices[0]].channel
        items = None
        if channel == "fc":
            statements = list(
                dict.fromkeys(
                    int(s) for i in indices for s in block_statements[unit_blocks[i]] if s >= 0
                )
            )
        else:
            items = readonly(design.unit_item[list(indices)])
            statements = design.item_statement[items]
        owners.append(
            OwnershipGroup(
                f"o{len(owners)}",
                channel,
                indices,
                readonly(np.asarray(statements, dtype=np.int64)),
                items,
            )
        )
    return tuple(owners)


def indexed_units(channels: tuple[DesignChannel, ...]) -> tuple[UnitRecord, ...]:
    return tuple(
        replace(unit, unit_index=i)
        for i, unit in enumerate(unit for channel in channels for unit in channel.units.values())
    )


def prepare_design(
    channels: tuple[DesignChannel, ...],
    units: tuple[UnitRecord, ...],
    population: PopulationDomain,
    pairs: np.ndarray,
    *,
    centered_traits=None,
) -> MeasurementDesign:
    """Index normalized entities in first-seen order across channels."""
    traits, blocks, items, statement_keys = {}, {}, {}, {}
    designs = {}
    for channel in channels:
        name, frame = channel.channel, channel.design
        designs[name] = frame
        traits.update(dict.fromkeys(frame.trait))
        label_column = "statement_id" if name == "fc" else "item_id"
        statement_keys.update(dict.fromkeys((name, label) for label in frame[label_column]))
        local_ids = blocks if name == "fc" else items
        local_ids.update(dict.fromkeys(channel.units))
    traits, blocks, items, statement_keys = map(list, (traits, blocks, items, statement_keys))
    identifiers(traits, "trait across channels")
    statement_index = {key: index for index, key in enumerate(statement_keys)}
    trait_index = {label: index for index, label in enumerate(traits)}
    block_index = {label: index for index, label in enumerate(blocks)}
    item_index = {label: index for index, label in enumerate(items)}
    unit_block = np.array(
        [block_index[u.unit_id] if u.channel == "fc" else -1 for u in units], dtype=np.int64
    )
    unit_item = np.array(
        [item_index[u.unit_id] if u.channel == "items" else -1 for u in units], dtype=np.int64
    )
    size = len(statement_keys)
    statement_trait = np.full(size, -1, dtype=np.int64)
    keying = np.ones(size)
    location, loading, variance = (np.full(size, np.nan) for _ in range(3))
    sizes = np.asarray([u.size for u in units if u.channel == "fc"], dtype=np.int64)
    membership = np.full((len(blocks), sizes.max(initial=0)), -1, dtype=np.int64)
    fc_design = designs.get("fc")
    if fc_design is not None:
        frame = fc_design
        block_rows = frame.block_id.map(block_index).to_numpy(dtype=np.intp)
        membership[block_rows, frame.position.to_numpy(dtype=np.intp) - 1] = [
            statement_index[("fc", label)] for label in frame.statement_id
        ]
        first = frame.drop_duplicates("statement_id")
        indices = [statement_index[("fc", label)] for label in first.statement_id]
        statement_trait[indices] = first.trait.map(trait_index).to_numpy()
        keying[indices] = first.keying.to_numpy()
        if "location_side" in first:
            location[indices] = first.location_side.to_numpy(dtype=float)
        for column, target in (("fix_loading", loading), ("fix_var", variance)):
            for label, value in _consistent_column(frame, "statement_id", column).items():
                target[statement_index[("fc", label)]] = value
    features = None
    for channel in channels:
        table = channel.statement_features
        if table is not None:
            indices = [statement_index[("fc", label)] for label in table.statement_id]
            columns = {}
            for column in table.columns:
                if column != "statement_id":
                    values = np.full(size, None, dtype=object)
                    values[indices] = table[column].to_numpy()
                    columns[column] = readonly(values)
            features = MappingProxyType(columns)
    rows = designs["items"].itertuples() if "items" in designs else ()
    q = np.zeros((len(items), len(trait_index)), dtype=bool)
    sides, fixed = np.full(q.shape, np.nan), np.full(q.shape, np.nan)
    for row in rows:
        item, trait = item_index[row.item_id], trait_index[row.trait]
        q[item, trait] = True
        sides[item, trait] = getattr(row, "location_side", np.nan)
        value = getattr(row, "fix_loading", np.nan)
        if not pd.isna(value):
            _validate_real(value, "fix_loading")
            fixed[item, trait] = value
    item_statement = np.array([statement_index[("items", item)] for item in items], dtype=np.int64)
    theta_parameterization = population.theta_parameterization
    if centered_traits is None:
        if theta_parameterization == "conditional":
            centered = set(fc_design.trait) if fc_design is not None else set()
        else:
            centered = set(traits) if theta_parameterization == "centered" else set()
    else:
        selected = identifiers(centered_traits, "centered_traits")
        centered = set(selected)
        if len(centered) != len(selected):
            raise ValueError("centered_traits contains duplicate trait IDs")
        if centered - set(traits):
            raise ValueError(
                f"centered_traits contains unknown trait IDs: {centered - set(traits)}"
            )
    mask = np.array([trait in centered for trait in traits], dtype=bool)
    pair_unit = pairs[:, 0]
    pair_members = membership[unit_block[pair_unit, None], pairs[:, 1:]]
    return MeasurementDesign(
        traits=_labels(traits),
        blocks=_labels(blocks),
        items=_labels(items),
        statements=np.arange(size, dtype=np.int64),
        statement_labels=_labels([label for _, label in statement_keys]),
        statement_channels=np.asarray([channel for channel, _ in statement_keys]),
        statement_trait=statement_trait,
        statement_keying=keying,
        statement_location_side=location,
        statement_fix_loading=loading,
        statement_fix_var=variance,
        units=units,
        unit_block=unit_block,
        unit_item=unit_item,
        fc_statement=membership,
        fc_size=sizes,
        item_q=q,
        item_location_side=sides,
        item_fix_loading=fixed,
        item_statement=item_statement,
        pair_positions=pairs[:, 1:],
        pair_unit=pair_unit,
        pair_statement_1=pair_members[:, 0],
        pair_statement_2=pair_members[:, 1],
        statement_features=features,
        population=population,
        centered_index=np.flatnonzero(mask),
        noncentered_index=np.flatnonzero(~mask),
    )
