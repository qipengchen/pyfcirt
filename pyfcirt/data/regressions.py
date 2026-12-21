"""Align, pool and bind training regressions and replay their frozen predictors."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pandas as pd

from pyfcirt.common.validation import align_rows, identifier, identity_index, match_rows
from pyfcirt.covariates import design as encoding
from pyfcirt.covariates.priors import CoefficientDefaults, coefficient_law, conditional_settings
from pyfcirt.covariates.specification import (
    DifDeclaration,
    DifTarget,
    Regression,
    validate_formula,
)
from pyfcirt.data.constraints import LocalBlock, MeasurementScope, OwnerScope
from pyfcirt.data.design import (
    Cohort,
    MeasurementDesign,
    apply_groups,
    freeze_arrays,
    readonly,
    theta_target_indices,
)
from pyfcirt.data.targets import FittedBinding, FittedRegression, SpecState, active_updates
from pyfcirt.models.specification import (
    conditional_defaults,
    person_effect_defaults,
    regression_defaults,
)


def _canonical_pairs(spec, entities):
    columns = spec.id_columns
    if len(columns) != 3:
        raise ValueError("Threshold regression requires id=(block, statement_1, statement_2)")
    canonical = {}
    for block, left, right in entities:
        canonical[block, right, left] = block, left, right
    frame = spec.data.copy(deep=True)
    keys, undirected = [], []
    for row in frame[list(columns)].itertuples(index=False, name=None):
        key = tuple(identifier(value, "Threshold regression ID") for value in row)
        keys.append(canonical.get(key, key))
        undirected.append((key[0], frozenset(key[1:])))
    if len(set(undirected)) != len(undirected):
        raise ValueError("Threshold regression contains duplicate or reversed-pair IDs")
    for index, column in enumerate(columns):
        frame[column] = pd.Series([key[index] for key in keys], index=frame.index, dtype=object)
    return replace(spec, data=frame)


def _anchor_key(key, value):
    if key == "thresholds":
        if not isinstance(value, tuple) or len(value) != 3:
            raise ValueError("DIF threshold anchors require (block_id, statement_1, statement_2)")
        block, left, right = (identifier(label, "DIF anchor ID") for label in value)
        return block, frozenset((left, right))
    return identifier(value, "DIF anchor ID")


class _FreeRole(NamedTuple):
    scope: OwnerScope | MeasurementScope
    block: LocalBlock
    role: str
    positions: np.ndarray
    members: np.ndarray | None
    traits: np.ndarray


def _free_positions(selected):
    """Each ordered vector has one regression position. Other targets are scalar."""
    for (_, role, *_), (scope, block) in selected.items():
        positions = np.take(block.free_flat, block.prior_groups[role])
        shape = block.shape
        if block.ordered:
            positions = np.unique(positions // shape[-1])
            shape = shape[:-1]
        coordinates = np.unravel_index(positions, shape) if shape else ()
        traits = (
            coordinates[block.dims.index("trait")]
            if "trait" in block.dims
            else np.full_like(positions, -1)
        )
        yield _FreeRole(scope, block, role, positions, coordinates[0] if shape else None, traits)


def _entity_keys(design, scope, block):
    if block.key != "thresholds":
        group = scope.group
        labels = (
            design.statement_labels[group.statement_indices]
            if group.channel == "fc"
            else design.items[group.item_indices]
        )
        return [(label,) for label in labels]
    label = design.units[scope.unit_index].unit_id
    indices = scope.pair_indices
    labels = design.statement_labels
    first, second = (
        labels[side[indices]] for side in (design.pair_statement_1, design.pair_statement_2)
    )
    return [(label, a, b) for a, b in zip(first, second, strict=True)]


def _measurement_pools(domain, selected, entities):
    """Pool by owner, role, trait and threshold count, sharing entity rows across pools."""
    pools = {}
    for free in _free_positions(selected):
        scope, block, role = free.scope, free.block, free.role
        keys = _entity_keys(domain, scope, block)
        rows = np.asarray([entities.setdefault(keys[i], len(entities)) for i in free.members])
        owner = scope.name if isinstance(scope, OwnerScope) else scope.owner
        count = block.shape[-1] if block.key == "thresholds" else None
        indices = np.asarray(
            [
                pools.setdefault((owner, block.key, role, trait, count), len(pools))
                for trait in free.traits
            ]
        )
        conditional = conditional_defaults(scope.specification, role)
        yield free, rows, indices, conditional


def _dif_pools(domain, selected, options, anchors):
    """Remove anchored members before allocating independent or shared person effects."""
    _, first = next(iter(selected.values()))
    requested = {_anchor_key(first.key, value): value for value in options.anchors}
    anchored, shared, count = set(), {}, 0
    for free in _free_positions(selected):
        scope, block, role, positions, members, traits = free
        if requested and members is not None:
            keys = _entity_keys(domain, scope, block)
            excluded = {}
            for i in np.unique(members):
                label = keys[i] if block.key == "thresholds" else keys[i][0]
                canonical = _anchor_key(block.key, label)
                if canonical in requested:
                    anchored.add(canonical)
                    excluded[i] = label
            if excluded:
                anchors.append((block.binding_id, role, tuple(excluded.values())))
                keep = ~np.isin(members, list(excluded))
                positions = positions[keep]
                free = free._replace(
                    positions=positions, traits=traits[keep], members=members[keep]
                )
        if not len(positions):
            continue
        conditional = person_effect_defaults(scope.specification, role, link=block.person_link)
        if options.shared:
            index = shared.setdefault((block.kind, role, conditional["link"]), len(shared))
            indices = np.full_like(positions, index)
        else:
            indices = np.arange(count, count + len(positions), dtype=np.int64)
        count += len(positions)
        yield free, np.zeros_like(positions), indices, conditional
    if missing := [value for key, value in requested.items() if key not in anchored]:
        raise ValueError(f"DIF anchors do not match free targets: {missing!r}")
    if not count:
        raise ValueError("DIF anchors leave no free targets for the declared parameter")


def _bind_pools(groups, spec, slots, *, person_effects):
    """Freeze each conditional, prior default and unit relationship at training time."""
    defaults, labels, targets = [], [], []
    for free, rows, pools, conditional in groups:
        scope, block, role, positions, _, traits = free
        link = conditional["link"]
        scale = "log_loading" if block.kind == "loading" and link == "log" else link
        model = scope.specification
        values = () if person_effects else regression_defaults(model, role)
        default = CoefficientDefaults(type(model).__name__, role, *values)
        for pool in pools:
            if pool == len(labels):
                defaults.append(default)
                labels.append((block.kind, scale))
        conditional, noncentered = conditional_settings(spec, conditional, ordered=block.ordered)
        stride = block.shape[-1] if block.ordered else 1
        lookup = np.full(int(np.prod(block.shape)) // stride, -1, dtype=np.int64)
        lookup[positions] = pools
        unit_pools = []
        for unit, local in slots.get(block.binding_id, ()):
            indices = lookup[local.ravel() // stride]
            unit_pools.extend((unit, pool) for pool in np.unique(indices[indices >= 0]).tolist())
        targets.append(
            FittedBinding(
                block.binding_id,
                role,
                readonly(positions),
                readonly(rows),
                readonly(pools),
                conditional,
                noncentered,
                tuple(unit_pools),
                readonly(traits),
            )
        )
    return defaults, labels, targets


def _rank_check(matrix, label):
    """Check the final training columns, after Formulae coding and pooling."""
    rank = np.linalg.matrix_rank(np.asarray(matrix, dtype=np.float64))
    if rank != matrix.shape[1]:
        raise ValueError(f"{label}: regression design columns are linearly dependent")


def _theta_targets(domain, cohort, design):
    population = domain.population
    by_group = population.specification.regression_by_group
    if population.specification.group in {
        record["name"] for record in design.attrs["feature_records"]
    }:
        raise ValueError("Theta formula cannot repeat the population group column")
    design.attrs["reference_group"] = population.reference_group
    x, groups = design.X.values, cohort.person_group
    group_count = len(population.labels)
    if by_group:
        for group in range(group_count):
            selected = x[groups == group]
            _rank_check(np.column_stack([np.ones(len(selected)), selected]), f"Theta group {group}")
    else:
        _rank_check(np.column_stack([np.eye(group_count)[groups], x]), "Theta")
    traits = len(domain.traits)
    rows, pools = theta_target_indices(groups, traits, by_group=by_group)
    pool_count = group_count * traits if by_group else traits
    conditional = dict(
        family="Normal",
        link="identity",
        bounds=None,
        intercept_source="population_mean",
        residual_sd_source="population_covariance",
    )
    model = population.specification
    role = "population_mean"
    defaults = [
        CoefficientDefaults(type(model).__name__, role, *regression_defaults(model, role))
    ] * pool_count
    target = FittedBinding(
        -1, "theta", None, readonly(rows), readonly(pools), MappingProxyType(conditional), False
    )
    return defaults, [("theta", "trait")] * pool_count, [target]


def _measurement_design(spec, entities, features, targets):
    """Fit one encoder and check the design on each distinct surviving pool."""
    columns = spec.id_columns
    frame = pd.DataFrame(list(entities), columns=columns, dtype=object)
    aligned = align_rows(spec.data, frame, columns, f"Regression {spec.formula.strip()!r}")
    design = encoding.fit_design(spec, None, aligned_rows=aligned, feature_columns=features)
    pool_rows = defaultdict(set)
    for target in targets:
        for pool, row in zip(target.pools, target.rows, strict=True):
            pool_rows[pool].add(row)
    matrix = design.X.values
    for pool, rows in pool_rows.items():
        _rank_check(matrix[sorted(rows)], f"{spec.formula!r}, pool {pool}")
    return design


def _check_person_effect_designs(declarations, changed):
    """Check training formulas acting on the same free entry."""
    affected = {key[:2] for key in changed}
    designs = defaultdict(list)
    for declaration in declarations:
        if not declaration.person_effects:
            continue
        for target in declaration.targets:
            key = target.binding_id, target.role
            if key in affected:
                for position in target.positions:
                    designs[(*key, position)].append(declaration.index)
    by_index = {declaration.index: declaration.design for declaration in declarations}
    for indices in dict.fromkeys(map(tuple, designs.values())):
        matrices = [by_index[index].X.values for index in indices]
        labels = ", ".join(by_index[index].attrs["formula"] for index in indices)
        _rank_check(np.column_stack((np.ones(len(matrices[0])), *matrices)), labels)


def declare_regressions(
    domain: MeasurementDesign,
    cohort: Cohort,
    snapshot: SpecState,
    declarations,
    *,
    qualified_priors=None,
    theta_alignment=None,
    person_effects=False,
    dif_options: Mapping[tuple[DifTarget, str], DifDeclaration] | None = None,
):
    """Freeze the new training encoders and the native prior laws in their original pools."""
    features_by_formula = {}
    for _, spec in declarations:
        if not isinstance(spec, Regression):
            raise TypeError("regressions values must be Regression declarations")
        if spec.formula not in features_by_formula:
            features_by_formula[spec.formula] = validate_formula(spec.formula)
    active, replaced = active_updates(
        snapshot.catalogue, declarations, usage="dif" if person_effects else "regression"
    )
    qualified_priors = dict(qualified_priors or {})
    dif_options = dif_options or {}
    if dif_options:
        predictors = {name for _, spec, _ in active for name in features_by_formula[spec.formula]}
        reference_names = {
            name for options in dif_options.values() for name in options.reference_levels
        }
        if unknown := reference_names - predictors:
            raise ValueError(f"Unknown DIF reference predictors: {sorted(unknown)!r}")

    snapshot = snapshot.without(replaced, person_effects=person_effects)
    binding = snapshot.next_binding_id
    # Keep the source memo local to this call. Distinct tables must validate
    # independently before they can share a match on equal ordered IDs.
    sources, matches = {}, {}

    def person_rows(spec):
        columns = spec.id_columns
        if len(columns) != 1:
            raise ValueError("Person-level regression requires a single person ID column")
        source_key = id(spec.data), columns
        if source_key not in sources:
            context = f"Regression {spec.formula.strip()!r}"
            source = identity_index(spec.data, columns, f"{context} data")
            key = tuple(source)
            if key not in matches:
                wanted = pd.Index(cohort.people, dtype=object)
                matches[key] = match_rows(source, wanted, columns, context)
            sources[source_key] = matches[key]
        return sources[source_key]

    new = []
    anchor_records = list(snapshot.dif_anchors)
    default_dif = DifDeclaration()
    for index, (target, spec, selected) in enumerate(active, snapshot.next_regression_id):
        features = features_by_formula[spec.formula]
        theta = target == "theta"
        options = dif_options.get((target, spec.formula.strip()), default_dif)
        overrides = qualified_priors.pop(target, None)
        anchors = []
        if theta:
            population = domain.population
            reference = None
            if population.groups:
                reference = cohort.person_group == population.groups.index(
                    population.reference_group
                )
            design = encoding.fit_design(
                spec,
                None,
                include_intercept=False,
                feature_columns=features,
                reference_rows=reference,
                aligned_rows=person_rows(spec) if theta_alignment is None else theta_alignment,
            )
            defaults, labels, targets = _theta_targets(domain, cohort, design)
        else:
            _, block = next(iter(selected.values()))
            entities = {}
            groups = (
                _dif_pools(domain, selected, options, anchors)
                if person_effects
                else _measurement_pools(domain, selected, entities)
            )
            defaults, labels, targets = _bind_pools(
                groups, spec, snapshot.catalogue.slots, person_effects=person_effects
            )
            if person_effects:
                population = domain.population
                design = encoding.fit_design(
                    spec,
                    None,
                    include_intercept=False,
                    feature_columns=features,
                    aligned_rows=person_rows(spec),
                    group_columns=options.group_columns,
                    reference_levels=options.reference_levels,
                    population_reference=(
                        population.specification.group,
                        population.reference_group,
                    ),
                )
            else:
                if block.key == "thresholds":
                    spec = _canonical_pairs(spec, entities)
                elif len(spec.id_columns) != 1:
                    raise ValueError("Statement/item regression requires one ID column")
                design = _measurement_design(spec, entities, features, targets)
        design, law = coefficient_law(
            spec, design, defaults, overrides, theta=theta, dif=options if person_effects else None
        )
        anchor_records.extend(
            (binding_id, role, design.attrs["formula"], labels)
            for binding_id, role, labels in anchors
        )
        freeze_arrays(design)
        new.append(
            FittedRegression(
                index,
                binding,
                theta,
                design,
                law,
                tuple(labels),
                readonly(np.arange(len(labels), dtype=np.int64)),
                tuple(targets),
                frozenset(selected),
                person_effects,
            )
        )
        binding += 1 + (law.residual_roles is not None)
    if qualified_priors:
        raise ValueError(
            f"Model-qualified priors have no active formula: {sorted(qualified_priors)}"
        )
    regressions = (*snapshot.regressions, *new)
    if person_effects:
        _check_person_effect_designs(regressions, replaced)
    return replace(
        snapshot,
        regressions=regressions,
        dif_anchors=tuple(anchor_records),
        next_regression_id=snapshot.next_regression_id + len(new),
        next_binding_id=binding,
    )


def replay_predictors(design: MeasurementDesign, state: SpecState, people: np.ndarray, person_data):
    """Apply the frozen encoders with one alignment per distinct person identifier."""
    grouped = design.population.specification.group is not None
    if person_data is None:
        if grouped:
            raise ValueError("person_data is required for the population group column")
        if any(d.person_effects for d in state.regressions):
            raise ValueError("person_data is required for person measurement effects")
    alignments = {}

    def rows(column):
        if column not in alignments:
            keys = pd.DataFrame({column: pd.Series(people, dtype=object)})
            alignments[column] = align_rows(person_data, keys, (column,), "person_data")
        return alignments[column]

    theta = next((d for d in state.regressions if d.theta), None)
    groups = (
        apply_groups(
            design.population,
            person_data,
            *rows("person_id" if theta is None else theta.design.attrs["id_columns"][0]),
        )
        if grouped
        else np.zeros(len(people), dtype=np.int64)
    )
    matrices = {}
    for declaration in state.regressions:
        if declaration.theta or declaration.person_effects:
            current = declaration.design
            (column,) = current.attrs["id_columns"]
            matrices[declaration.name] = encoding.apply_design(
                current, person_data, *rows(column)
            ).values
    return groups, matrices


def rebind_predictors(
    domain: MeasurementDesign, cohort: Cohort, state: SpecState, matrices
) -> SpecState:
    """Publish new predictor rows and theta target indices in fitted pool order."""
    regressions = []
    for declaration in state.regressions:
        if declaration.theta or declaration.person_effects:
            design = declaration.design.drop_dims("row").assign(
                row=np.arange(len(cohort.people), dtype=np.int64),
                X=(("row", "term"), matrices[declaration.name]),
                key_0=("row", cohort.people),
            )
            freeze_arrays(design)
            targets = declaration.targets
            if declaration.theta:
                rows, pools = theta_target_indices(
                    cohort.person_group,
                    len(domain.traits),
                    by_group=domain.population.specification.regression_by_group,
                )
                targets = (replace(targets[0], rows=readonly(rows), pools=readonly(pools)),)
            declaration = replace(declaration, design=design, targets=targets)
        regressions.append(declaration)
    return replace(state, regressions=tuple(regressions))
