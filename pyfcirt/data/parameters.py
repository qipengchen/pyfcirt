"""Compile local constraints and fitted regressions into canonical parameter entries."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
import xarray as xr

from pyfcirt.data.constraints import (
    LocalBlock,
    MeasurementScope,
    OwnerScope,
    PopulationScope,
    Structure,
    check_population_directions,
    freeze_prior_shapes,
    parameter_block_layout,
)
from pyfcirt.data.design import Cohort, MeasurementDesign, UnitRecord, freeze_arrays, readonly
from pyfcirt.data.regressions import SpecState, apply_prior_overrides, pool_priors

REGRESSION_POOL_FIELDS = ("target_kind", "scale", "trait_index")
PARAMETER_INDEX_FIELDS = (
    "person_index",
    "unit_index",
    "block_index",
    "statement_index",
    "item_index",
    "trait_index",
    "trait_aux_index",
    "pair_index",
    "category_index",
    "threshold_position",
    "population_group_index",
    "regression_index",
    "pool_index",
    "term_index",
)

if TYPE_CHECKING:
    from pytensor.tensor.variable import TensorVariable

    from pyfcirt.models.specification import MeasurementSpec, PopulationSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterLayout:
    """One canonical final parameter and its authoritative labelled entry catalogue."""

    kind: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    fixed: np.ndarray
    free_flat: np.ndarray
    fixed_flat: np.ndarray
    entry_data: xr.Dataset
    fixed_for_scoring: bool = True
    point_parameter: bool = True

    @property
    def fixed_value(self):
        return readonly(self.fixed.ravel()[self.fixed_flat])

    @property
    def fixed_source(self):
        return readonly(self.entry_data.fixed_source.values[self.fixed_flat])


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterBlock:
    """Native construction instructions mapped to canonical final entries."""

    binding_id: int
    kind: str
    key: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    entry_index: np.ndarray
    prior_role: str | None
    priors: Mapping
    component: str
    free_flat: np.ndarray
    fixed_for_scoring: bool = True
    orientation: np.ndarray | None = None
    prior_role_index: np.ndarray | None = None
    prior_groups: tuple[tuple[str, np.ndarray], ...]
    ordered: bool = False
    shared: bool = False
    bounds: tuple | None = None
    prior_shapes: Mapping[str, tuple[int, ...]] | None = None
    scale_kind: str | None = None
    scale_entry_index: np.ndarray | None = None
    scale_power: float = 1.0
    noncentered: bool = False
    centered_roles: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class PopulationLayout:
    specification: PopulationSpec
    cohort: Cohort
    blocks: tuple[ParameterBlock, ...]
    groups: tuple[str | int, ...]
    reference_group: str | int | None
    regression_name: str | None
    centered_index: np.ndarray
    noncentered_index: np.ndarray
    theta_parameterization: str

    @property
    def regression_by_group(self) -> bool:
        return self.specification.regression_by_group


@dataclass(frozen=True, slots=True, kw_only=True)
class RegressionTarget:
    """Frozen feature rows and coefficient pools in native prior-group order.

    Local positions identify selected scalars or whole ordered threshold vectors.
    Theta uses person-by-trait indices and has no local-position axis.
    """

    block: ParameterBlock | None
    prior_role: str
    row_index: np.ndarray
    pool_index: np.ndarray
    conditional: Mapping
    noncentered: bool
    local_position: np.ndarray | None
    unit_indices: tuple[int, ...] = ()

    @property
    def binding_id(self):
        return -1 if self.block is None else self.block.binding_id

    @property
    def kind(self):
        return "theta" if self.block is None else self.block.kind


@dataclass(frozen=True, slots=True, kw_only=True)
class DifStrengthSpec:
    """Prepared prior and transform for a shared DIF shrinkage strength."""

    prior: TensorVariable
    squared: bool
    pairwise: bool
    untruncated: TensorVariable | None = None
    upper: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RegressionFeature:
    """A predictor and the fitted reference information used in contrasts."""

    name: str
    kind: Literal["numeric", "category"]
    levels: tuple[str | int | bool, ...]
    center: float


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedRegression:
    """One fitted design with native templates and resolved parameter layout views."""

    name: str
    design: xr.Dataset
    formula: str
    feature_records: tuple[RegressionFeature, ...]
    group_columns: tuple[str, ...]
    group_levels: tuple[tuple[str | int | bool, ...], ...]
    blocks: tuple[ParameterBlock, ...]
    residual_sd_block: ParameterBlock | None
    priors: Mapping[str, TensorVariable]
    coefficient_positions: np.ndarray
    coefficient_entries: np.ndarray
    targets: tuple[RegressionTarget, ...]
    standardized_coefficients: np.ndarray | None = None
    dif_strength: DifStrengthSpec | None = None

    @property
    def person_effects(self) -> bool:
        return self.standardized_coefficients is not None


@dataclass(frozen=True, slots=True)
class MeasurementSlot:
    key: str
    kind: str
    axis: str | None
    entry_index: np.ndarray


@dataclass(frozen=True, slots=True)
class MeasurementLayout:
    unit: UnitRecord
    specification: MeasurementSpec
    slots: tuple[MeasurementSlot, ...]
    pair_indices: np.ndarray | None


@dataclass(frozen=True)
class ParameterPlan:
    """Complete bound parameters and the immutable inputs for future edits."""

    structure: Structure
    spec_state: SpecState
    layouts: Mapping[str, ParameterLayout]
    blocks: tuple[ParameterBlock, ...]
    measurements: tuple[MeasurementLayout, ...]
    uses: xr.Dataset
    regressions: tuple[PreparedRegression, ...]
    population: PopulationLayout

    @cached_property
    def dif_anchors(self):
        by_term = defaultdict(dict)
        for _, role, formula, labels in self.spec_state.dif_anchors:
            by_term[role, formula].update(dict.fromkeys(labels))
        return MappingProxyType({term: tuple(labels) for term, labels in by_term.items()})

    @property
    def marginal_correlation(self):
        return self.spec_state.marginal_correlation

    @cached_property
    def theta_regression(self) -> PreparedRegression | None:
        return next(
            (p for p in self.regressions if p.name == self.population.regression_name), None
        )

    @cached_property
    def person_effect_regressions(self) -> tuple[PreparedRegression, ...]:
        return tuple(plan for plan in self.regressions if plan.person_effects)

    @cached_property
    def blocks_by_kind(self) -> MappingProxyType[str, tuple[ParameterBlock, ...]]:
        groups = defaultdict(list)
        for block in self.blocks:
            groups[block.kind].append(block)
        return MappingProxyType({kind: tuple(blocks) for kind, blocks in groups.items()})

    @cached_property
    def point_layouts(self) -> Mapping[str, ParameterLayout]:
        """Canonical final parameters for posterior point extraction and simulation truth."""
        return MappingProxyType(
            {layout.kind: layout for layout in self.layouts.values() if layout.point_parameter}
        )

    @cached_property
    def shared_parameters(self) -> tuple[ParameterLayout, ...]:
        """Calibration entries with identity independent of the current people."""
        return tuple(
            layout
            for layout in self.layouts.values()
            if layout.fixed.size and not (layout.entry_data.person_index.values >= 0).any()
        )

    @cached_property
    def person_effect_pools(
        self,
    ) -> Mapping[str, tuple[tuple[PreparedRegression, np.ndarray, str], ...]]:
        by_kind = defaultdict(list)
        for plan in self.person_effect_regressions:
            lookups = {}
            for target in plan.targets:
                block = target.block
                entries = block.entry_index
                if block.ordered:
                    entries = entries.reshape(-1, block.shape[-1])[target.local_position]
                    pools = np.broadcast_to(target.pool_index[:, None], entries.shape)
                else:
                    entries = entries.ravel()[target.local_position]
                    pools = target.pool_index
                link = target.conditional["link"]
                key = (block.kind, link)
                if key not in lookups:
                    lookups[key] = np.full(self.layouts[block.kind].fixed.size, -1, dtype=np.int64)
                lookups[key][entries.ravel()] = pools.ravel()
            for (kind, link), lookup in lookups.items():
                lookup.flags.writeable = False
                by_kind[kind].append((plan, lookup, link))
        return MappingProxyType({kind: tuple(bindings) for kind, bindings in by_kind.items()})


def _measurement_layouts(design, measurements, blocks, prev_plan):
    """Gather canonical entries and their uses in measurement order."""
    results, uses = [], []
    for measurement in measurements:
        slots = []
        previous = (
            {}
            if prev_plan is None
            else {s.key: s for s in prev_plan.measurements[measurement.unit_index].slots}
        )
        for slot in measurement.slots:
            block = blocks[slot.binding_id]
            kind = block.kind
            prior = previous.get(slot.key)
            if prior is not None and prior.entry_index.shape == slot.positions.shape:
                values = prior.entry_index
            else:
                values = readonly(block.entry_index.ravel()[slot.positions])
            slots.append(MeasurementSlot(slot.key, kind, slot.axis, values))
            entries = values.ravel()
            active = np.flatnonzero(entries >= 0)
            if not active.size:
                continue
            positions = slot.positions.ravel()[active]
            traits = -1
            if "trait" in block.dims:
                traits = np.unravel_index(positions, block.shape)[block.dims.index("trait")]
            elif "statement" in block.dims:
                unit = measurement.unit_index
                members = design.fc_statement[design.unit_block[unit], : design.units[unit].size]
                traits = design.statement_trait[members[active]]
            uses.append(
                np.broadcast_arrays(
                    kind, entries[active], measurement.unit_index, slot.key, active, traits
                )
            )
        results.append(
            MeasurementLayout(
                design.units[measurement.unit_index],
                measurement.specification,
                tuple(slots),
                measurement.pair_indices,
            )
        )
    return tuple(results), uses


@dataclass(frozen=True, slots=True)
class RegressionEntries:
    """The prepared coefficient grid and its labelled usage relations."""

    index: int
    coefficient: int
    residual: int | None
    positions: np.ndarray
    terms: np.ndarray
    labels: Mapping[str, np.ndarray]
    unit_pools: tuple[tuple[tuple[int, int], ...], ...]


def _regression_parameter_uses(regressions, entry_maps):
    """Project each coefficient and residual pool onto its measurement units."""
    uses = []
    for regression in regressions:
        if not any(regression.unit_pools):
            continue
        coefficient_map = entry_maps[regression.coefficient]
        residual = regression.residual
        positions = regression.positions
        trait_by_pool = regression.labels["trait_index"]
        for unit_pools in regression.unit_pools:
            if not unit_pools:
                continue
            units, pools = np.asarray(unit_pools, dtype=np.int64).T
            term_positions = positions[pools]
            entries = coefficient_map.ravel()[term_positions]
            slots = term_positions
            if residual is not None:
                residual_map = entry_maps[residual]
                entries = np.column_stack((entries, residual_map[pools]))
                slots = np.column_stack((slots, pools))
            is_residual = np.broadcast_to(
                np.arange(entries.shape[1]) == positions.shape[1], entries.shape
            )
            uses.append(
                (
                    np.where(is_residual, "regression_sd", "regression_coefficient").ravel(),
                    entries.ravel(),
                    np.repeat(units, entries.shape[1]),
                    np.where(is_residual, "residual_sd", "coefficients").ravel(),
                    slots.ravel(),
                    np.repeat(trait_by_pool[pools], entries.shape[1]),
                )
            )
    return uses


def _parameter_uses(chunks):
    if not chunks:
        return xr.Dataset()
    fields = ("kind", "entry_index", "unit_index", "key", "slot_position", "trait_index")
    uses = xr.Dataset(
        {
            field: (
                "parameter_use",
                np.concatenate(values).astype(str if field in {"kind", "key"} else np.int64),
            )
            for field, values in zip(fields, zip(*chunks, strict=True), strict=True)
        }
    )
    freeze_arrays(uses)
    return uses


def _parameter_layout(kind, dims, columns, coordinates):
    shape = columns["fixed_value"].shape
    if dims == (f"{kind}_id",):
        data = xr.Dataset(
            {name: (dims, values) for name, values in columns.items()}, coords=coordinates
        )
    else:
        entry_dim = f"{kind}_entry"
        data = xr.Dataset(
            {name: (entry_dim, values.ravel()) for name, values in columns.items()},
            coords={entry_dim: np.arange(int(np.prod(shape)))},
            attrs=dict(parameter_dims=list(dims), parameter_shape=list(shape)),
        )
    freeze_arrays(data)
    fixed = readonly(columns["fixed_value"])
    free = np.isnan(fixed)
    return ParameterLayout(
        kind=kind,
        dims=dims,
        shape=shape,
        fixed=fixed,
        free_flat=readonly(np.flatnonzero(free)),
        fixed_flat=readonly(np.flatnonzero(~free)),
        entry_data=data,
        fixed_for_scoring=bool(columns["fixed_for_scoring"].any()),
        point_parameter=bool(columns["point_parameter"].any()),
    )


def _parameter_block(block, bindings, entry_maps, regression_priors):
    scope, _ = bindings[block.binding_id]
    priors = regression_priors.get(block.binding_id)
    scale_kind, scale_power, scale_entries = None, 1.0, None
    noncentered = block.noncentered
    if priors is None:
        spec = scope.specification
        priors = spec.priors
        if isinstance(scope, (OwnerScope, MeasurementScope)) and block.key in spec.parameter_scales:
            scale_key, scale_power = spec.parameter_scales[block.key]
            other = next(b for b in scope.blocks if b.key == scale_key)
            scale_kind, scale_entries = other.kind, entry_maps[other.binding_id]
            noncentered = (
                block.key == "statement_effect"
                and spec.statement_effect_parameterization == "noncentered"
            )
    free = block.free_flat
    bounds = None
    if block.bounds is not None:
        lower, upper = block.bounds
        bounds = (
            bindings[lower][1].kind,
            readonly(entry_maps[lower].ravel()[free]),
            upper,
        )
    return ParameterBlock(
        binding_id=block.binding_id,
        kind=block.kind,
        key=block.key,
        dims=tuple(block.dims),
        shape=tuple(block.shape),
        entry_index=entry_maps[block.binding_id],
        prior_role=block.prior_role,
        priors=MappingProxyType(dict(priors)),
        component=block.component,
        free_flat=free,
        fixed_for_scoring=block.fixed_for_scoring,
        orientation=block.orientation,
        prior_role_index=block.prior_role_index,
        prior_groups=tuple(block.prior_groups.items()),
        ordered=block.ordered,
        shared=block.shared,
        bounds=bounds,
        prior_shapes=block.prior_shapes,
        scale_kind=scale_kind,
        scale_entry_index=scale_entries,
        scale_power=scale_power,
        noncentered=noncentered,
        centered_roles=block.centered_roles,
    )


def _regression_entry_metadata(regressions):
    """Align each regression binding to its coefficient order and pool labels."""
    entries = {}
    for regression in regressions:
        order = np.argsort(regression.positions.ravel())
        record = regression.index, order, regression.terms, regression.labels
        entries[regression.coefficient] = record
        if regression.residual is not None:
            entries[regression.residual] = record
    return entries


@dataclass(frozen=True, slots=True)
class RegressionScope:
    name: str
    parameter_set_index: int
    blocks: tuple[LocalBlock, ...]
    person_effects: bool


def _coefficient_layout(domain, declaration):
    name, pools = declaration.name, declaration.original_pools
    law, design = declaration.law, declaration.design
    theta = declaration.theta
    person_effects = declaration.person_effects
    terms = list(design.term.values)
    pool_dim, term_dim = f"{name}_pool", f"{name}_term"
    roles, standardized = law.roles[pools], law.standardized[pools]
    columns = zip(*declaration.pool_labels(), strict=True)
    labels = MappingProxyType(
        {
            field: readonly(values)
            for field, values in zip(REGRESSION_POOL_FIELDS, columns, strict=True)
        }
    )
    if theta:
        by_group = domain.population.specification.regression_by_group
        dims = (
            ("population_group", "theta_predictor", "trait")
            if by_group
            else ("theta_predictor", "trait")
        )
        shape = (len(terms), len(domain.traits))
        if by_group:
            shape = (len(domain.population.groups), *shape)
    else:
        dims, shape = (pool_dim, term_dim), roles.shape
    layout = parameter_block_layout(
        shape,
        "B" if theta else "coefficients",
        dims,
        str(roles.flat[0]),
        binding_id=declaration.binding_start,
        fixed_for_scoring=theta or person_effects,
        kind="regression_coefficient",
        component="regression",
    )
    positions = np.arange(roles.size, dtype=np.int64).reshape(layout.shape)
    if theta:
        # Native theta blocks order terms before traits, pools order groups before traits.
        positions = positions.swapaxes(-1, -2).reshape(roles.shape)
    flat_roles = np.empty(roles.size, dtype=object)
    flat_roles[positions.ravel()] = roles.ravel()
    noncentered = design.attrs["coefficient_noncentered"]
    intercept = design.attrs["intercept"]
    centered = (
        tuple(dict.fromkeys(roles[:, terms.index(intercept)]))
        if noncentered and intercept is not None
        else ()
    )
    layout = replace(
        layout,
        noncentered=noncentered,
        joint_per_pool=law.joint,
        centered_roles=centered,
        prior_role_index=readonly(flat_roles),
    )
    layouts = [layout]
    if law.residual_roles is not None:
        fixed = (
            None if law.fixed_scale is None else np.full(len(pools), law.fixed_scale, dtype=float)
        )
        residual_roles = law.residual_roles[pools]
        residual = parameter_block_layout(
            (len(pools),),
            "residual_sd",
            (pool_dim,),
            residual_roles[0],
            fixed=fixed,
            sources="fixed",
            binding_id=declaration.binding_start + 1,
            fixed_for_scoring=person_effects,
            kind="regression_sd",
            component="regression",
            domain="positive",
        )
        if len(set(law.residual_roles)) > 1:
            residual = replace(residual, prior_role_index=readonly(residual_roles))
        layouts.append(residual)
    priors = pool_priors(law, pools)
    layouts = tuple(freeze_prior_shapes(b, priors) for b in layouts)
    resolved = {role: priors[role] for b in layouts for role in b.prior_shapes}
    entries = RegressionEntries(
        declaration.index,
        layout.binding_id,
        layouts[1].binding_id if len(layouts) == 2 else None,
        readonly(positions),
        design.term.values,
        labels,
        tuple(t.unit_pools for t in declaration.targets),
    )
    return (
        layouts,
        entries,
        readonly(standardized) if person_effects else None,
        design.assign_attrs(resolved_priors=resolved),
    )


def _target(target, block):
    return RegressionTarget(
        block=block,
        prior_role=target.role,
        row_index=target.rows,
        pool_index=target.pools,
        conditional=target.conditional,
        noncentered=target.noncentered,
        local_position=target.positions,
        unit_indices=tuple(sorted({unit for unit, _ in target.unit_pools})),
    )


def _prepared_regression(declaration, grid, bindings):
    layouts, entries, standardized, design = grid
    positions = entries.positions
    blocks = tuple(bindings[b.binding_id] for b in layouts)
    targets = tuple(
        _target(t, None if t.positions is None else bindings[t.binding_id])
        for t in declaration.targets
    )
    metadata = design.attrs
    coefficient_block, *residual_blocks = blocks
    return PreparedRegression(
        name=declaration.name,
        design=design,
        formula=metadata["formula"],
        feature_records=tuple(
            RegressionFeature(
                name=record["name"],
                kind=record["kind"],
                levels=tuple(record["levels"]),
                center=record["center"],
            )
            for record in metadata["feature_records"]
        ),
        group_columns=metadata.get("group_columns", ()),
        group_levels=metadata.get("group_levels", ()),
        blocks=blocks,
        residual_sd_block=residual_blocks[0] if residual_blocks else None,
        priors=coefficient_block.priors,
        dif_strength=DifStrengthSpec(**metadata["dif_strength"])
        if "dif_strength" in metadata
        else None,
        coefficient_positions=positions,
        coefficient_entries=readonly(coefficient_block.entry_index.ravel()[positions]),
        targets=targets,
        standardized_coefficients=standardized,
    )


def compile_parameters(
    design: MeasurementDesign,
    structure: Structure,
    cohort: Cohort,
    spec_state: SpecState,
    *,
    prev_plan: ParameterPlan | None = None,
) -> ParameterPlan:
    """Compile directly from local constraints, preserving surviving logical pool IDs."""
    effective = apply_prior_overrides(structure, spec_state)
    population = effective.population
    offset = population.parameter_set_index + 1
    grids, regressions, regression_priors, entry_ids = [], [], {}, {}
    theta = None
    for declaration in spec_state.regressions:
        grid = _coefficient_layout(design, declaration)
        grids.append(grid)
        local, _, _, fitted = grid
        regression_priors.update((b.binding_id, fitted.attrs["resolved_priors"]) for b in local)
        for index, labels in enumerate(declaration.entry_ids):
            entry_ids[declaration.binding_start + index] = (
                labels if declaration.theta else labels[declaration.original_pools]
            ).ravel()
        if declaration.theta:
            theta = declaration.name
            population = replace(population, blocks=(*population.blocks, *local))
            if not declaration.entry_ids:
                check_population_directions(design, effective.owners, regression=True)
        else:
            regressions.append(
                RegressionScope(
                    declaration.name, offset + declaration.index, local, declaration.person_effects
                )
            )
    scopes = (*effective.owners, *effective.measurements, population, *regressions)
    entries = [grid[1] for grid in grids]
    grouped = defaultdict(list)
    bindings = {}
    for scope in scopes:
        for block in scope.blocks:
            grouped[block.kind].append((scope, block))
            bindings[block.binding_id] = scope, block
    next_ids = defaultdict(int)
    for binding, labels in entry_ids.items():
        kind = bindings[binding][1].kind
        next_ids[kind] = max(next_ids[kind], int(labels.max(initial=-1)) + 1)
    catalogues, entry_maps, coordinates = {}, {}, {}
    defaults = dict.fromkeys(PARAMETER_INDEX_FIELDS, -1)
    defaults.update(term="", target_kind="", scale="identity")
    regression_entries = _regression_entry_metadata(entries)
    dependent_bounds = []
    for kind, members in grouped.items():
        native = all(
            isinstance(scope, PopulationScope) and block.key != "B" for scope, block in members
        )
        dims = members[0][1].dims if native else (f"{kind}_id",)
        chunks, ids, offset, ordered_start = [], [], 0, 0
        for scope, block in members:
            binding = block.binding_id
            point_parameter = isinstance(scope, (OwnerScope, MeasurementScope)) or (
                block.fixed_for_scoring
                and (isinstance(scope, PopulationScope) or scope.person_effects)
            )
            values = block.fixed.ravel()
            shape, axes = tuple(block.shape), tuple(block.dims)
            local_source = np.full(len(values), "", dtype="U32")
            local_source[block.fixed_flat] = block.fixed_source
            active = local_source != "inactive"
            positions = np.flatnonzero(active)
            shared = bool(block.shared)
            if shared and len(positions):
                declared = positions[np.isin(local_source[positions], ("design", "user"))]
                positions = declared[:1] if len(declared) else positions[:1]
            count = len(positions)
            index = dict(zip(axes, np.unravel_index(positions, shape), strict=True)) if axes else {}
            strict = block.orientation_strict or {}
            side = block.orientation
            role = block.prior_role or ""
            roles = np.full(len(values), role, dtype=object)
            if (reference := block.prior_role_index) is not None:
                roles[block.free_flat] = reference
            chunk = {
                **defaults,
                "binding_id": binding,
                "parameter_set_index": scope.parameter_set_index,
                "local_position": positions,
                "fixed_value": values[positions],
                "fixed_source": local_source[positions],
                "orientation": 0 if side is None else side.ravel()[positions],
                "strict_positive": bool(strict.get("positive")),
                "strict_negative": bool(strict.get("negative")),
                "shared": shared,
                "prior_role": roles[positions].astype(str),
                "component": block.component,
                "fixed_for_scoring": block.fixed_for_scoring,
                "summary_default": block.summary_default,
                "point_parameter": point_parameter,
                "domain": block.domain,
            }
            if isinstance(scope, MeasurementScope):
                unit = scope.unit_index
                chunk.update(unit_index=unit, block_index=design.unit_block[unit])
            if "person" in index:
                chunk["person_index"] = index["person"]
            if not shared:
                if isinstance(scope, OwnerScope) and axes:
                    if axes[0] == "statement":
                        indices = scope.group.statement_indices[index["statement"]]
                        chunk.update(
                            statement_index=indices, trait_index=design.statement_trait[indices]
                        )
                    elif axes[0] == "item":
                        chunk["item_index"] = scope.group.item_indices[index["item"]]
                if (
                    isinstance(scope, MeasurementScope)
                    and scope.pair_indices is not None
                    and len(shape) == 2
                ):
                    chunk.update(
                        pair_index=scope.pair_indices[index[axes[0]]],
                        threshold_position=index[axes[-1]],
                    )
                if isinstance(scope, MeasurementScope) and axes and axes[-1] == "category":
                    chunk.update(
                        category_index=index[axes[-1]],
                        item_index=design.unit_item[scope.unit_index],
                    )
                for axis in ("trait", "trait_aux", "population_group"):
                    if axis in index and (axis != "population_group" or design.population.groups):
                        chunk[f"{axis}_index"] = index[axis]
            if block.key == "population_mean":
                chunk.update(term="Intercept", target_kind="theta", scale="trait")
            if regression := regression_entries.get(binding):
                reg_index, order, terms, pool_labels = regression
                residual = kind == "regression_sd"
                pool, term = (
                    (positions, -1) if residual else np.divmod(order[positions], len(terms))
                )
                traits = pool_labels["trait_index"][pool]
                chunk.update(
                    regression_index=reg_index,
                    pool_index=pool,
                    term_index=term,
                    trait_index=np.where(traits >= 0, traits, chunk["trait_index"]),
                    target_kind=pool_labels["target_kind"][pool],
                    scale=pool_labels["scale"][pool],
                    term="" if residual else terms[term].astype(str),
                )
            ordered = block.ordered
            width = shape[-1] if ordered else 1
            chunk.update(
                ordered=ordered,
                ordered_count=width,
                ordered_group_index=ordered_start + positions // width if ordered else -1,
                lower_kind="",
                lower_entry_index=-1,
                upper_limit=np.nan,
            )
            if ordered:
                ordered_start += len(values) // width
            if block.bounds is not None:
                lower, upper = block.bounds
                _, lower_block = bindings[lower]
                chunk.update(lower_kind=lower_block.kind, upper_limit=upper)
                dependent_bounds.append(
                    (kind, slice(offset, offset + count), lower_block, positions)
                )
            chunks.append({key: np.broadcast_to(value, (count,)) for key, value in chunk.items()})
            if not native:
                labels = entry_ids.get(binding)
                if labels is None:
                    start = next_ids[kind]
                    next_ids[kind] = start + count
                    labels = np.arange(start, start + count, dtype=np.int64)
                    entry_ids[binding] = labels
                ids.append(labels)
            local_map = np.full(len(values), -1, dtype=np.int64)
            local_map[positions] = np.arange(offset, offset + count)
            offset += count
            if shared and count:
                local_map[active] = local_map[positions[0]]
            entry_maps[binding] = readonly(local_map.reshape(shape))
        shape = members[0][1].shape if native else (offset,)
        coordinates[kind] = {} if native else {dims[0]: np.concatenate(ids)}
        previous = None if prev_plan is None else prev_plan.layouts.get(kind)
        columns = {}
        for field in chunks[0]:
            if (
                field == "fixed_value"
                and previous is not None
                and previous.shape == shape
                and kind not in {"regression_coefficient", "regression_sd"}
            ):
                columns[field] = previous.fixed
            else:
                columns[field] = np.concatenate([chunk[field] for chunk in chunks]).reshape(shape)
                if (
                    field == "fixed_value"
                    and previous is not None
                    and np.array_equal(columns[field], previous.fixed, equal_nan=True)
                ):
                    columns[field] = previous.fixed
        catalogues[kind] = dims, columns
    # A dependent bound needs the lower parameter's completed local-to-final map.
    for kind, selection, lower, positions in dependent_bounds:
        lower_entries = entry_maps[lower.binding_id].ravel()
        catalogues[kind][1]["lower_entry_index"].ravel()[selection] = lower_entries[positions]
    layouts = {
        kind: _parameter_layout(kind, dims, columns, coordinates[kind])
        for kind, (dims, columns) in catalogues.items()
    }
    blocks = {
        binding: _parameter_block(block, bindings, entry_maps, regression_priors)
        for binding, (_, block) in bindings.items()
    }
    measurements, chunks = _measurement_layouts(design, effective.measurements, blocks, prev_plan)
    chunks.extend(_regression_parameter_uses(entries, entry_maps))
    plans = tuple(
        _prepared_regression(d, g, blocks)
        for d, g in zip(spec_state.regressions, grids, strict=True)
    )
    domain = design.population
    layout = PopulationLayout(
        specification=population.specification,
        blocks=tuple(blocks[b.binding_id] for b in population.blocks),
        groups=domain.groups,
        reference_group=domain.reference_group,
        regression_name=theta,
        theta_parameterization=domain.theta_parameterization,
        cohort=cohort,
        centered_index=design.centered_index,
        noncentered_index=design.noncentered_index,
    )
    published = []
    for declaration, grid in zip(spec_state.regressions, grids, strict=True):
        if not declaration.entry_ids:
            ids = tuple(readonly(entry_ids[b.binding_id].reshape(b.shape)) for b in grid[0])
            declaration = replace(declaration, entry_ids=ids)
        published.append(declaration)
    state = replace(spec_state, regressions=tuple(published))
    return ParameterPlan(
        structure,
        state,
        MappingProxyType(layouts),
        tuple(blocks.values()),
        measurements,
        _parameter_uses(chunks),
        plans,
        layout,
    )


def rebind_cohort(plan: ParameterPlan, cohort: Cohort, spec_state: SpecState) -> ParameterPlan:
    """Reuse all canonical catalogues when only respondent rows changed."""
    regressions = []
    for regression, fitted in zip(plan.regressions, spec_state.regressions, strict=True):
        if fitted.theta:
            regression = replace(regression, targets=(_target(fitted.targets[0], None),))
        if fitted.theta or fitted.person_effects:
            regression = replace(
                regression, design=fitted.design.assign_attrs(regression.design.attrs)
            )
        regressions.append(regression)
    return replace(
        plan,
        spec_state=spec_state,
        regressions=tuple(regressions),
        population=replace(plan.population, cohort=cohort),
    )
