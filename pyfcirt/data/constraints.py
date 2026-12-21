"""Resolve final free/fixed parameter layouts at the data boundary only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from itertools import combinations, count, repeat
from types import MappingProxyType
from warnings import warn

import numpy as np
from scipy.cluster.hierarchy import DisjointSet

from pyfcirt.data.design import MeasurementDesign, OwnershipGroup, readonly
from pyfcirt.models.priors import (
    PriorPreparation,
    prior_shape,
    prior_support,
    require_proper,
    same_prior,
    validate_prior,
)
from pyfcirt.models.specification import (
    IdentificationWarning,
    MeasurementSpec,
    PopulationSpec,
    prior_orientation,
    resolve_spec,
)

ORIENTATION_ROLES = MappingProxyType(
    {
        "positive": "location_positive",
        "negative": "location_negative",
        "free": "location_free",
    }
)
_ORIENTATION_SIDES = readonly(
    np.array([ORIENTATION_ROLES[side] for side in ("negative", "free", "positive")], dtype=object)
)


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalBlock:
    """Concrete constraints in local, pre-catalogue coordinates."""

    binding_id: int
    key: str
    kind: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    prior_role: str | None
    free_flat: np.ndarray
    fixed_flat: np.ndarray
    fixed: np.ndarray
    fixed_source: np.ndarray
    component: str
    domain: str
    fixed_for_scoring: bool
    summary_default: bool
    ordered: bool
    regression: bool
    orientation: np.ndarray | None = None
    orientation_strict: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))
    prior_role_index: np.ndarray | None = None
    prior_shapes: Mapping[str, tuple[int, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    prior_groups: Mapping[str, np.ndarray] = field(init=False)
    bounds: tuple[int, float] | None = None
    person_link: str | None = None
    shared: bool = False
    joint_per_pool: bool = False
    noncentered: bool = False
    centered_roles: tuple[str, ...] = ()

    def __post_init__(self):
        if (
            len(self.dims) != len(self.shape)
            or self.fixed.shape != self.shape
            or self.fixed_source.shape != self.fixed_flat.shape
            or self.fixed_flat.size + self.free_flat.size != self.fixed.size
            or (self.orientation is not None and self.orientation.shape != self.shape)
        ):
            raise ValueError(f"{self.key}: conflicting preparation dimensions {self.dims}")
        roles = self.prior_role_index
        if roles is not None:
            if roles.shape != self.free_flat.shape:
                raise ValueError(f"{self.key}: conflicting free role dimensions")
            groups = {
                str(role): readonly(np.flatnonzero(roles == role)) for role in dict.fromkeys(roles)
            }
        else:
            size = self.free_flat.size
            groups = (
                {self.prior_role: readonly(np.arange(size, dtype=np.int64))}
                if size and self.prior_role is not None
                else {}
            )
        object.__setattr__(self, "prior_groups", MappingProxyType(groups))


@dataclass(frozen=True, slots=True)
class LocalSlot:
    key: str
    binding_id: int
    positions: np.ndarray
    axis: str | None


@dataclass(frozen=True, slots=True)
class OwnerScope:
    group: OwnershipGroup
    specification: MeasurementSpec
    parameter_set_index: int
    blocks: tuple[LocalBlock, ...]
    component: np.ndarray | None = None
    overlap_roles: tuple[str, ...] = ()

    @property
    def name(self):
        return self.group.name


@dataclass(frozen=True, slots=True)
class MeasurementScope:
    unit_index: int
    specification: MeasurementSpec
    owner: str
    parameter_set_index: int
    blocks: tuple[LocalBlock, ...]
    slots: tuple[LocalSlot, ...]
    pair_indices: np.ndarray | None

    @property
    def name(self):
        return f"m{self.unit_index}"


@dataclass(frozen=True, slots=True)
class PopulationScope:
    specification: PopulationSpec
    parameter_set_index: int
    blocks: tuple[LocalBlock, ...]
    name: str = "population"


@dataclass(frozen=True, slots=True)
class Structure:
    owners: tuple[OwnerScope, ...]
    measurements: tuple[MeasurementScope, ...]
    population: PopulationScope

    @property
    def scopes(self):
        return (*self.owners, *self.measurements, self.population)


def pair_catalog(units) -> np.ndarray:
    """Enumerate comparison positions in upper-triangle order within each unit."""
    rows = []
    for unit in units:
        if unit.model.comparison_based:
            first, second = np.triu_indices(unit.size, k=1)
            rows.extend(zip(repeat(unit.unit_index, len(first)), first, second, strict=True))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3)


def parameter_block_layout(
    shape,
    key,
    dims,
    role,
    *,
    fixed=None,
    orientation=None,
    ordered=False,
    regression=False,
    fixed_for_scoring=True,
    sources: str | np.ndarray = "identification",
    binding_id: int,
    domain="real",
    kind,
    component="measurement",
    summary_default=True,
):
    shape = tuple(shape)
    fixed = np.full(shape, np.nan) if fixed is None else np.asarray(fixed, dtype=float)
    flat = fixed.ravel()
    free, bound = np.flatnonzero(np.isnan(flat)), np.flatnonzero(~np.isnan(flat))
    sides = None if orientation is None else readonly(np.asarray(orientation, dtype=np.int64))
    roles = (
        None if sides is None else readonly(_ORIENTATION_SIDES[np.sign(sides.ravel()[free]) + 1])
    )
    return LocalBlock(
        key=key,
        dims=tuple(dims),
        shape=shape,
        prior_role=role,
        free_flat=readonly(free),
        fixed_flat=readonly(bound),
        fixed=readonly(fixed),
        orientation=sides,
        prior_role_index=roles,
        fixed_source=readonly(
            np.full(len(bound), sources, dtype="U16")
            if isinstance(sources, str)
            else np.asarray(sources).ravel()[bound]
        ),
        binding_id=binding_id,
        kind=kind,
        component=component,
        summary_default=summary_default,
        fixed_for_scoring=fixed_for_scoring,
        ordered=ordered,
        regression=regression,
        domain=domain,
    )


def _design_fixed(declaration, shape, reference_group):
    fixed = np.full(shape, declaration.fixed)
    match declaration.reference:
        case "first":
            fixed.flat[0] = declaration.reference_value
        case "diagonal":
            diagonal = np.arange(shape[-1])
            fixed[..., diagonal, diagonal] = declaration.reference_value
        case "group":
            fixed[reference_group] = declaration.reference_value
        case "group_diagonal":
            diagonal = np.arange(shape[-1])
            fixed[reference_group, diagonal, diagonal] = declaration.reference_value
    return fixed


def _declared_layouts(bindings, declarations, sizes, overrides=None, *, reference_group=None):
    """Resolve model-owned construction facts onto the actual prepared coordinates."""
    layouts = []
    for declaration in declarations:
        dims = tuple(declaration.axes)
        shape = tuple(sizes[dim] for dim in dims)
        options = dict(
            ordered=declaration.ordered and shape[-1] > 1,
            fixed_for_scoring=declaration.fixed_for_scoring,
            regression=declaration.regression,
            domain=declaration.domain,
            kind=declaration.kind or declaration.key,
            component=declaration.component,
            summary_default=declaration.summary_default,
        )
        if not np.isnan(declaration.fixed) or declaration.reference is not None:
            options["fixed"] = _design_fixed(declaration, shape, reference_group)
            options["sources"] = declaration.fixed_source
        options.update((overrides or {}).get(declaration.key, {}))
        role = options.pop(
            "role", None if declaration.derived else declaration.role or declaration.key
        )
        layout = parameter_block_layout(
            shape, declaration.key, dims, role, binding_id=next(bindings), **options
        )
        layouts.append(
            replace(layout, person_link=declaration.person_link, shared=declaration.shared)
        )
    nodes = {layout.key: layout.binding_id for layout in layouts}
    for i, declaration in enumerate(declarations):
        if declaration.bounds is not None:
            lower, upper = declaration.bounds
            layouts[i] = replace(layouts[i], bounds=(nodes[lower], upper))
    return tuple(layouts)


def freeze_prior_shapes(layout, priors, *, only_roles=None):
    """Validate free-block shapes and retain their native templates before construction."""
    shapes = {} if only_roles is None else dict(layout.prior_shapes)
    orientation = dict(layout.orientation_strict)
    layout_shape = tuple(layout.shape)
    for role, positions in layout.prior_groups.items():
        if only_roles is not None and role not in only_roles:
            continue
        if role not in priors:
            continue  # An active conditional binding owns this role instead.
        prior = priors[role]
        batch, event = prior_shape(prior)
        count = len(positions)
        if layout.domain == "correlation":
            shape = layout_shape
        elif layout.shared:
            shape = ()
        elif layout.ordered:
            if event:
                raise ValueError(
                    f"{layout.binding_id}: a joint ordered prior needs a user-owned pm.Model; "
                    "the iid permutation factor does not normalize a joint event"
                )
            threshold_count = layout_shape[-1]
            shape = (count // threshold_count,)
        elif layout.joint_per_pool:
            width = layout_shape[-1]
            if event != (width,) or count % width:
                raise ValueError(f"{role}: a joint DIF prior must cover each full coefficient pool")
            shape = (count // width, width)
        elif event:
            if int(np.prod(event)) != count:
                raise ValueError(
                    f"{layout.binding_id} {role}: replace the whole joint free block; "
                    "fixed entries or partial event components cannot be discarded"
                )
            shape = event
        elif batch == layout_shape and count == int(np.prod(layout_shape)):
            shape = layout_shape
        else:
            shape = (count,)
        validate_prior(prior, shape=shape, role=str(role), domain=layout.domain)
        strict = prior_orientation(prior, role=str(role))
        if role in {"response_precision", "block_effect_scale"}:
            require_proper(prior, role=str(role))
        shapes[str(role)] = tuple(shape)
        if layout.orientation is not None and role in {
            "location_positive",
            "location_negative",
        }:
            orientation[str(role).removeprefix("location_")] = strict
    return replace(
        layout,
        prior_shapes=MappingProxyType(shapes),
        orientation_strict=MappingProxyType(orientation),
    )


def check_asymptote_priors(layouts, priors):
    """Reject native prior pairs that can leave an empty conditional interval."""
    roles = {layout.binding_id: layout.prior_role for layout in layouts}
    for layout in layouts:
        if layout.bounds is None or layout.prior_role not in priors:
            continue
        lower, _ = layout.bounds
        lower_role, upper_role = roles[lower], layout.prior_role
        upper_prior = priors[upper_role]
        if upper_prior.owner.op.ndim_supp:
            raise ValueError(f"A joint {upper_role} law requires a user-owned pm.Model")
        if lower_role in priors:
            upper_c = prior_support(priors[lower_role])[1]
            upper_d = prior_support(upper_prior)[1]
            if np.any(upper_c > upper_d):
                raise ValueError(
                    f"{lower_role} support can exceed the {upper_role} support; "
                    "the upper conditional law would have empty support for some lower draws"
                )


def _components(rows, positions):
    """List components in statement order, with ordered members."""
    connected = DisjointSet(positions)
    for row in rows:
        first, *rest = row.tolist()
        for position in rest:
            connected.merge(first, position)
    groups = {}
    for position in connected:
        groups.setdefault(connected[position], []).append(position)
    return tuple(np.asarray(group, dtype=np.int64) for group in groups.values())


def _references(name, labels, components, specs):
    fixed, sources = np.full(len(labels), np.nan), np.full(len(labels), "", dtype="U16")
    explicit = tuple(
        dict.fromkeys(
            label for spec in specs for label in getattr(spec, "reference_statements", ())
        )
    )
    unknown = [label for label in explicit if label not in labels]
    if unknown:
        raise ValueError(f"Unknown reference_statements for {name}: {unknown!r}")
    for group in components:
        declared = [index for index in group if labels[index] in explicit]
        if len(declared) > 1:
            raise ValueError("A connected position group accepts only one reference statement")
        reference = int(declared[0] if declared else group[0])
        fixed[reference] = 0.0
        sources[reference] = "user_reference" if declared else "reference"
    return fixed, sources


def _merge_anchors(labels, declared, specs):
    anchors = dict(zip(labels[~np.isnan(declared)], declared[~np.isnan(declared)], strict=True))
    for spec in specs:
        for label, value in getattr(spec, "loading_anchors", {}).items():
            if label not in labels:
                raise ValueError(f"Unknown loading anchor statement {label!r}")
            if label in anchors and anchors[label] != value:
                raise ValueError(f"Statement {label!r}: conflicting loading anchors")
            anchors[label] = value
    if any(not np.isfinite(value) or value < 0 for value in anchors.values()):
        raise ValueError("Loading anchors must be finite nonnegative magnitudes")
    return anchors


def _slot(layout, positions, axis=None):
    return LocalSlot(
        binding_id=layout.binding_id,
        key=layout.key,
        positions=readonly(positions),
        axis=axis,
    )


def _fc_owner(design, owner, bindings, slots):
    name = owner.name
    indices = owner.statement_indices
    labels = design.statement_labels[indices]
    local = {int(index): position for position, index in enumerate(indices)}
    unit_indices = owner.units
    specs = [design.units[index].model for index in unit_indices]
    overlap = ()
    model = type(specs[0]).__name__
    loading_policy = specs[0].loading_identification
    declarations = {p.key: p for p in specs[0].parameter_declarations() if p.scope == "owner"}
    overrides = {}
    units = [design.units[index] for index in unit_indices]
    membership, block_indices = (
        design.fc_statement,
        design.unit_block.take(unit_indices),
    )
    rows = [
        np.fromiter(
            map(local.__getitem__, membership[block, : unit.size]),
            dtype=np.int64,
            count=unit.size,
        )
        for unit, block in zip(units, block_indices, strict=True)
    ]
    components = _components(rows, range(len(indices)))
    component_index = np.empty(len(indices), dtype=np.int64)
    for index, component in enumerate(components):
        component_index[component] = index
    loading = design.statement_fix_loading[indices].copy()
    loading_sources = np.where(np.isnan(loading), "", "design").astype("U16")
    if np.any(~np.isnan(loading) & (~np.isfinite(loading) | (loading < 0))):
        raise ValueError("fix_loading must be finite and nonnegative")
    if loading_policy in {"automatic", "required"}:
        anchors = _merge_anchors(labels, loading, specs)
        for label, value in anchors.items():
            position = int(np.flatnonzero(labels == label)[0])
            loading[position], loading_sources[position] = value, "user"
        traits = design.statement_trait[indices]
        for component in components:
            if len(set(traits[component])) == 1 and np.isnan(loading[component]).all():
                if loading_policy == "required":
                    raise ValueError("A same-trait TIRTRank component requires a loading anchor")
                loading[component[0]] = declarations["loading_magnitude"].reference_value
                loading_sources[component[0]] = "automatic"
        active_traits = set(traits)
        if (
            len(active_traits) == 2
            and all(len(row) == 2 and len(set(traits[row])) == 2 for row in rows)
            and not any(np.isfinite(loading[row]).all() for row in rows)
        ):
            raise ValueError(
                f"Two-trait {model} pairs require both loadings of a reference pair. "
                "Set loading_anchors={statement_id: magnitude, ...} on the model "
                "declaration, or set design fix_loading for both reference statements."
            )
    overrides["loading_magnitude"] = dict(fixed=loading, sources=loading_sources)
    offset = "threshold" if "threshold" in declarations else "intercept"
    if offset in declarations:
        declaration = declarations[offset]
        role, graded_role = declaration.role or declaration.key, declaration.graded_role
        fixed, sources = np.full(len(indices), np.nan), np.full(len(indices), "", dtype="U16")
        ranking_rows = [
            row
            for unit, row in zip(units, rows, strict=True)
            if unit.response_format in {"rank", "pick", "mole"}
        ]
        if ranking_rows:
            ranking_components = (
                components
                if len(ranking_rows) == len(rows)
                else _components(ranking_rows, np.unique(np.concatenate(ranking_rows)).tolist())
            )
            fixed, sources = _references(name, labels, ranking_components, specs)
        elif graded_role is not None:
            role = graded_role
        overrides[offset] = dict(role=role, fixed=fixed, sources=sources)
        if loading_policy == "linear":
            traits = design.statement_trait[indices]
            pinned = np.asarray([np.isfinite(loading[group]).any() for group in components])
            for unit, row in zip(units, rows, strict=True):
                group = component_index[row[0]]
                pinned[group] |= len(set(traits[row])) > 1 or (
                    unit.scale.kind == "category"
                    and unit.response_format is None
                    and len(unit.scale.categories) >= 3
                )
            if not pinned.all():
                raise ValueError(
                    "A single-trait linear ranking component requires a loading anchor"
                )
    if "residual_variance" in declarations:
        declaration = declarations["residual_variance"]
        reference_value = declaration.reference_value
        residual = design.statement_fix_var[indices].copy()
        sources = np.where(np.isnan(residual), "", "design").astype("U16")
        if np.any(~np.isnan(residual) & (~np.isfinite(residual) | (residual <= 0))):
            raise ValueError("fix_var must be finite and positive")
        if np.isfinite(declaration.fixed):
            empty = np.isnan(residual)
            residual[empty], sources[empty] = declaration.fixed, declaration.fixed_source
        else:
            for row in rows:
                if len(row) == 2:
                    empty = row[np.isnan(residual[row])]
                    residual[empty], sources[empty] = reference_value, "pair_scale"
            for component in components:
                if np.isnan(residual[component]).all():
                    residual[component[0]], sources[component[0]] = (
                        reference_value,
                        "reference_scale",
                    )
        overrides["residual_variance"] = dict(fixed=residual, sources=sources)
    elif np.any(np.isfinite(design.statement_fix_var[indices])):
        raise ValueError("fix_var applies only to Gaussian TIRT and TIRTRank residuals")
    if "location" in declarations:
        sides = design.statement_location_side[indices]
        if not np.isin(sides, (-1, 0, 1)).all():
            raise ValueError(f"{model} requires location_side -1, 0 or +1 for every statement")
        overrides["location"] = dict(orientation=sides)
    layouts = _declared_layouts(
        bindings, tuple(declarations.values()), {"statement": len(indices)}, overrides
    )
    if offset in declarations and graded_role is not None and ranking_rows:
        layout = next(layout for layout in layouts if layout.key == offset)
        graded_rows = [
            row
            for unit, row in zip(units, rows, strict=True)
            if unit.scale.kind == "category" and unit.response_format is None
        ]
        if graded_rows:
            ranking = {int(index) for row in ranking_rows for index in row}
            graded = {int(index) for row in graded_rows for index in row}
            free = layout.free_flat
            roles = np.array([role if index in ranking else graded_role for index in free])
            layouts = tuple(
                replace(block, prior_role_index=readonly(roles)) if block.key == offset else block
                for block in layouts
            )
            if any(index in ranking & graded for index in free):
                overlap = (role, graded_role)
    for index, row in zip(unit_indices, rows, strict=True):
        slots[index] = tuple(_slot(layout, row, "position") for layout in layouts)
    return layouts, readonly(component_index), overlap


def _item_owner(design, owner, bindings, slots):
    indices = owner.item_indices
    spec = design.units[owner.units[0]].model
    declarations = tuple(p for p in spec.parameter_declarations() if p.scope == "owner")
    q = design.item_q[indices]
    loading = design.item_fix_loading[indices].copy()
    sources = np.where(np.isnan(loading), "", "design").astype("U16")
    if np.any(~np.isnan(loading[q]) & (~np.isfinite(loading[q]) | (loading[q] < 0))):
        raise ValueError("fix_loading must be finite and nonnegative on active item/trait rows")
    loading[~q] = 0.0
    sources[~q] = "inactive"
    shared_loading = next(p.shared for p in declarations if p.key == "loading_magnitude")
    if shared_loading:
        declared = loading[q & np.isfinite(loading)]
        if len(declared):
            if np.any(declared <= 0):
                raise ValueError("1PL common fix_loading must be positive")
            if np.any(declared != declared[0]):
                raise ValueError("1PL requires one common fix_loading value")
            sources[q & np.isnan(loading)] = "shared"
            loading[q] = declared[0]
    overrides = {"loading_magnitude": dict(fixed=loading, sources=sources)}
    if any(p.key == "location" for p in declarations):
        sides = design.item_location_side[indices]
        if not np.isin(sides[q], (-1, 0, 1)).all():
            raise ValueError("GGUM requires location_side -1, 0 or +1 on every active Q row")
        sides = np.where(q, sides, 0)
        overrides["location"] = dict(
            fixed=np.where(q, np.nan, 0.0),
            orientation=sides,
            sources=np.where(q, "", "inactive"),
        )
    traits = len(design.traits)
    layouts = _declared_layouts(
        bindings, declarations, {"item": len(indices), "trait": traits}, overrides
    )
    for item, index in enumerate(owner.units):
        matrix = item * traits + np.arange(traits, dtype=np.int64)
        slots[index] = tuple(
            _slot(layout, matrix, "trait_position")
            if len(layout.dims) == 2
            else _slot(layout, np.int64(item))
            for layout in layouts
        )
    return layouts, None, ()


def _roles(layouts):
    return frozenset(role for layout in layouts for role in layout.prior_groups)


def check_population_directions(design, owners, *, regression=False):
    """Reject exact axis/pair mean directions invisible to every measurement law."""
    if not regression and len(design.population.groups) <= 1:
        return
    size = len(design.traits)
    touched = np.zeros(size, dtype=bool)
    common_loadings, anchored = [], []
    for owner in owners:
        if owner.group.channel == "items":
            q = design.item_q[owner.group.item_indices]
            layout = next(block for block in owner.blocks if block.key == "loading_magnitude")
            if layout.shared:
                common_loadings.append(q.astype(np.int64))
            else:
                touched |= q.any(axis=0)
            continue
        indices = owner.group.statement_indices
        traits = design.statement_trait[indices]
        layout = next(block for block in owner.blocks if block.key == "loading_magnitude")
        if owner.specification.loading_identification in {"automatic", "required"} and not len(
            layout.free_flat
        ):
            # A common shift within a connected component cancels in every block.
            groups = owner.component
            _, first = np.unique(groups, return_index=True)
            weights = layout.fixed * design.statement_keying[indices]
            anchored.append((weights, traits, first[groups]))
        else:
            touched[traits] = True
    axes = np.eye(size, dtype=np.int64)
    candidates = list(axes)
    for first, second in combinations(range(size), 2):
        candidates.extend((axes[first] - axes[second], axes[first] + axes[second]))
    for candidate in candidates:
        if np.any(candidate[touched]) or any(np.any(q @ candidate) for q in common_loadings):
            continue
        for weights, traits, reference in anchored:
            coefficients = weights * candidate[traits]
            if np.any(coefficients != coefficients[reference]):
                break
        else:
            direction = " ".join(
                f"{int(value):+d}*{trait!r}"
                for trait, value in zip(design.traits, candidate, strict=True)
                if value
            )
            raise ValueError(
                f"Population mean direction {direction} is exactly likelihood-blind; "
                "ability regression or nonreference means are not identified"
            )


def _resolve_measurement_priors(design, owners, measurements):
    """Resolve priors from active roles, then check sharing and each concrete shape."""
    scopes = (*owners, *measurements)
    active_roles = {scope.name: _roles(scope.blocks) for scope in scopes}
    requests, owner_roles, declaration_keys = {}, {}, {}
    for owner in owners:
        overlap_roles = owner.overlap_roles
        shared_roles = active_roles[owner.name] | frozenset(overlap_roles)
        owner_roles[owner.name] = overlap_roles, shared_roles
        for index in owner.group.units:
            measurement = measurements[index]
            spec = measurement.specification
            key = (
                type(spec),
                PriorPreparation.key(tuple(getattr(spec, f.name) for f in fields(spec))),
            )
            declaration_keys[index] = key
            _, roles = requests.setdefault(key, (spec, set()))
            roles.update(shared_roles | active_roles[measurement.name])
    resolved_specs = {
        key: resolve_spec(spec, active_roles=frozenset(roles))
        for key, (spec, roles) in requests.items()
    }
    resolved_owners = []
    for owner in owners:
        overlap_roles, shared_roles = owner_roles[owner.name]
        resolved = [resolved_specs[declaration_keys[index]] for index in owner.group.units]
        for index, spec in zip(owner.group.units, resolved, strict=True):
            measurements[index] = replace(measurements[index], specification=spec)
        for role in shared_roles:
            first = resolved[0].priors[role]
            if any(not same_prior(spec.priors[role], first) for spec in resolved[1:]):
                raise ValueError(f"Shared owner {owner.name} has incompatible {role} priors")
        if overlap_roles and not same_prior(
            resolved[0].priors[overlap_roles[0]], resolved[0].priors[overlap_roles[1]]
        ):
            raise ValueError("Shared ranking/graded statements require matching intercept priors")
        resolved_owners.append(replace(owner, specification=resolved[0]))
        for layout in owner.blocks:
            if layout.orientation is not None:
                sides = layout.orientation
                if owner.group.channel == "fc":
                    traits = design.statement_trait[owner.group.statement_indices]
                    missing = set(traits) - set(traits[sides != 0])
                else:
                    q = design.item_q[owner.group.item_indices]
                    missing = set(np.flatnonzero(q.any(axis=0))) - set(np.nonzero(sides)[1])
                if missing:
                    warn(
                        "Some unfolding traits have no signed location anchors; orientation "
                        "depends on other constraints and priors.",
                        IdentificationWarning,
                        stacklevel=3,
                    )

    def resolve(scope):
        resolved = scope.specification
        roles = active_roles[scope.name]
        if roles != resolved.priors.keys():
            resolved = replace(
                resolved,
                priors={role: prior for role, prior in resolved.priors.items() if role in roles},
            )
        blocks = tuple(freeze_prior_shapes(block, resolved.priors) for block in scope.blocks)
        check_asymptote_priors(blocks, resolved.priors)
        return replace(scope, specification=resolved, blocks=blocks)

    return tuple(map(resolve, resolved_owners)), tuple(map(resolve, measurements))


def resolve_structure(design: MeasurementDesign, n_persons: int) -> Structure:
    """Resolve local coordinates, sharing and identification once per design."""
    owners, measurements, slots, names = [], [], {}, {}
    bindings = count()
    for i, group in enumerate(design.owners):
        build = _fc_owner if group.channel == "fc" else _item_owner
        blocks, components, overlap = build(design, group, bindings, slots)
        owners.append(
            OwnerScope(group, design.units[group.units[0]].model, i, blocks, components, overlap)
        )
        names.update(dict.fromkeys(group.units, group.name))
    offset = 0
    for index, unit in enumerate(design.units):
        spec, scale = unit.model, unit.scale
        declarations = tuple(
            p for p in spec.parameter_declarations(block_size=unit.size) if p.scope == "measurement"
        )
        sizes = dict(person=n_persons, category=len(scale.categories))
        pairs = None
        if spec.comparison_based:
            n_pairs = unit.size * (unit.size - 1) // 2
            pairs = readonly(np.arange(offset, offset + n_pairs, dtype=np.int64))
            offset += n_pairs
            sizes.update(
                pair=n_pairs, threshold=len(scale.categories) - 1 if scale.kind == "category" else 1
            )
        blocks = _declared_layouts(bindings, declarations, sizes)
        local = tuple(
            _slot(
                block,
                np.arange(block.fixed.size, dtype=np.int64).reshape(block.shape),
                block.dims[-1] if block.dims else None,
            )
            for block in blocks
        )
        measurements.append(
            MeasurementScope(
                index,
                spec,
                names[index],
                len(owners) + index,
                blocks,
                (*slots[index], *local),
                pairs,
            )
        )
    owners, measurements = _resolve_measurement_priors(design, owners, measurements)
    domain = design.population
    n = len(design.traits)
    reference = domain.groups.index(domain.reference_group) if domain.groups else 0
    blocks = _declared_layouts(
        bindings,
        domain.specification.parameter_declarations(grouped=bool(domain.groups)),
        dict(trait=n, trait_aux=n, population_group=len(domain.labels)),
        reference_group=reference,
    )
    spec = resolve_spec(domain.specification, active_roles=_roles(blocks), n=n)
    population = PopulationScope(
        spec,
        len(owners) + len(measurements),
        tuple(freeze_prior_shapes(b, spec.priors) for b in blocks),
    )
    check_population_directions(design, owners)
    return Structure(owners, measurements, population)


def rebuild_person_blocks(structure: Structure, n_persons: int) -> Structure:
    """Resize only respondent-scoped effects, preserving their binding identities."""
    measurements = []
    for scope in structure.measurements:
        resized = {}
        for block in scope.blocks:
            if block.dims == ("person",) and block.shape != (n_persons,):
                positions = readonly(np.arange(n_persons, dtype=np.int64))
                resized[block.binding_id] = replace(
                    block,
                    shape=(n_persons,),
                    fixed=readonly(np.full(n_persons, np.nan)),
                    free_flat=positions,
                )
        if resized:
            scope = replace(
                scope,
                blocks=tuple(resized.get(b.binding_id, b) for b in scope.blocks),
                slots=tuple(
                    replace(s, positions=resized[s.binding_id].free_flat)
                    if s.binding_id in resized
                    else s
                    for s in scope.slots
                ),
            )
        measurements.append(scope)
    if all(a is b for a, b in zip(measurements, structure.measurements, strict=True)):
        return structure
    return replace(structure, measurements=tuple(measurements))
