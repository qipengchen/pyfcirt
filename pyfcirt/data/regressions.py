"""Resolve one active ordinary or conditional scheme per existing parameter role."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from math import isfinite, sqrt
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
import pymc as pm

from pyfcirt.common.validation import identifier, identity_index, match_rows
from pyfcirt.covariates.design import fit_design, pairwise_design
from pyfcirt.covariates.pairwise import PairwiseL1, truncated_normalizer
from pyfcirt.covariates.specification import (
    DifDeclaration,
    DifTarget,
    Regression,
    measurement_level,
    validate_formula,
)
from pyfcirt.data.arrays import freeze_arrays, readonly
from pyfcirt.data.constraints import (
    _ORIENTATION_ROLES,
    check_asymptote_priors,
    check_population_directions,
    freeze_prior_shapes,
    parameter_block_layout,
)
from pyfcirt.data.coordinates import (
    REGRESSION_POOL_FIELDS,
    DifStrengthSpec,
    ParameterCatalogue,
    PopulationLayout,
    PreparedRegression,
    RegressionEntries,
    RegressionFeature,
    RegressionTarget,
    finalize_parameters,
)
from pyfcirt.data.design import theta_target_indices
from pyfcirt.data.drafts import (
    BlockDraft,
    DesignDraft,
    MeasurementDraft,
    OwnerDraft,
    RegressionDraft,
)
from pyfcirt.models.priors import (
    PriorPreparation,
    prior_shape,
    prior_support,
    require_proper,
    subset_prior,
    validate_prior,
)
from pyfcirt.models.specification import (
    conditional_defaults,
    person_effect_defaults,
    regression_defaults,
)

if TYPE_CHECKING:
    from pytensor.tensor.variable import TensorVariable
    from xarray import Dataset

    from pyfcirt.data.prepare import PreparedInputs


class TargetCatalogue:
    """Free roles and exclusions indexed once in frozen measurement order."""

    def __init__(self, draft: DesignDraft):
        self.slots = defaultdict(list)
        self.roles = {"theta": {(-1, "theta"): (None, None)}}
        self.problems = {}
        for block in draft.population.blocks:
            if block.key in {"population_mean", "population_sd", "trait_correlation"}:
                self.roles["population", block.key] = {
                    (block.binding_id, role): (draft.population, block)
                    for role in block.prior_groups
                }
        families = defaultdict(dict)
        for scope in (*draft.owners, *draft.measurements):
            if isinstance(scope, MeasurementDraft):
                for slot in scope.slots:
                    self.slots[slot.binding_id].append((scope.unit_index, slot.positions))
            channel, family = scope.specification.channel, type(scope.specification).__name__
            for block in scope.blocks:
                axis = measurement_level(channel, block.key) if block.dims else "measurement"
                roles = block.prior_groups.keys()
                selectors = {block.key: roles}
                if block.orientation is not None:
                    selectors.update((side, roles & {side}) for side in _ORIENTATION_ROLES.values())
                excluded = {}
                if block.shared and roles:
                    reason = "1PL common loading does not support item-specific regressions"
                    excluded = dict.fromkeys(("regression", "dif"), (ValueError, reason))
                elif (
                    block.ordered
                    and roles
                    and draft.arrays[block.free_flat].size != np.prod(block.shape)
                ):
                    reason = "Regression requires complete free ordered threshold vectors"
                    excluded = dict.fromkeys(("regression", "dif"), (NotImplementedError, reason))
                if not block.regression:
                    excluded["regression"] = ValueError, "Unsupported parameter target"
                    if block.person_link is None:
                        excluded["dif"] = excluded["regression"]
                for selector, selected in selectors.items():
                    base = channel, selector
                    families[base].setdefault(family, axis)
                    entries = {(block.binding_id, str(role)): (scope, block) for role in selected}
                    for target in (base, (channel, family, selector)):
                        self.roles.setdefault(target, {}).update(entries)
                        for usage, issue in excluded.items():
                            self.problems.setdefault((target, usage), issue)
        self.rows = [("theta", None, "person", "regression", "person")]
        for (channel, selector), models in families.items():
            for model, axis in models.items():
                target = (channel, model, selector) if len(models) > 1 else (channel, selector)
                label = ".".join(target)
                for usage in ("regression", "dif"):
                    if self.roles[target] and (target, usage) not in self.problems:
                        name = target if usage == "regression" and len(target) == 3 else label
                        self.rows.append(
                            (name, model, axis, usage, "person" if usage == "dif" else axis)
                        )


def available_covariate_targets(prepared, *, level, kind):
    """List the selector and predictor table for each eligible prepared target."""
    if level not in (None, "person", "statement", "pair", "item", "measurement"):
        raise ValueError("level must be person, statement, pair, item, measurement or None")
    if kind not in (None, "regression", "dif"):
        raise ValueError("kind must be regression, dif or None")
    rows = prepared._parameter_source.declarations.catalogue.rows
    return pd.DataFrame(
        [row for row in rows if level in (None, row[2]) and kind in (None, row[3])],
        columns=["target", "model", "level", "kind", "predictor_level"],
    )


def _active_updates(catalogue, declarations, *, usage="prior"):
    """The last declaration wins for each binding, role and (for DIF) formula."""
    claimed, active = set(), []
    for target, declaration in reversed(declarations):
        if target == "theta" and usage != "regression":
            if usage == "dif":
                raise ValueError("Person measurement effects require a measurement target")
            raise ValueError("The Gaussian theta law has no ordinary-prior selector")
        if target != "theta" and (
            not isinstance(target, tuple)
            or len(target) not in (2, 3)
            or target[0] not in ("fc", "items")
            and not (usage == "prior" and target in catalogue.roles)
        ):
            raise ValueError(f"Unsupported parameter target: {target!r}")
        if problem := catalogue.problems.get((target, usage)):
            error, message = problem
            raise error(f"{message}: {target!r}")
        if not (matches := catalogue.roles.get(target)):
            raise ValueError(f"Parameter target {target!r} has no applicable free parameters")
        selected = {}
        for key, entry in matches.items():
            if usage == "dif":
                key = (*key, declaration.formula.strip())
            if key not in claimed:
                selected[key] = entry
                claimed.add(key)
        if selected:
            active.append((target, declaration, selected))
    active.reverse()
    return active, claimed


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


@dataclass(frozen=True, slots=True)
class _Binding:
    """A fitted role in original pool coordinates, independent of the candidate blocks."""

    binding_id: int
    role: str
    positions: np.ndarray | None
    rows: np.ndarray
    pools: np.ndarray
    conditional: Mapping
    noncentered: bool
    unit_pools: tuple[tuple[int, int], ...] = ()
    index: int = 0

    def resolve(self, block):
        return RegressionTarget(
            block=block,
            prior_role=self.role,
            row_index=self.rows,
            pool_index=self.pools,
            conditional=self.conditional,
            noncentered=self.noncentered,
            local_position=self.positions,
            unit_indices=tuple(sorted({unit for unit, _ in self.unit_pools})),
        )


class _FreeRole(NamedTuple):
    scope: OwnerDraft | MeasurementDraft
    block: BlockDraft
    role: str
    positions: np.ndarray
    members: np.ndarray | None
    traits: np.ndarray


def _free_positions(constant, selected):
    """Each ordered vector has one regression position. Other targets are scalar."""
    for (_, role, *_), (scope, block) in selected.items():
        positions = np.take(constant[block.free_flat].values, block.prior_groups[role])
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


def _entity_keys(constant, scope, block):
    if block.key != "thresholds":
        return [(label,) for label in constant[block.dims[0]].values]
    label = constant["unit_id"].values[scope.unit_index]
    indices = constant[scope.pair_indices].values
    labels = constant["statement_label"].values
    first, second = (labels[constant[f"pair_statement_{side}"].values[indices]] for side in (1, 2))
    return [(label, a, b) for a, b in zip(first, second, strict=True)]


def _measurement_pools(constant, selected, entities):
    """Pool by owner, role, trait and threshold count, sharing entity rows across pools."""
    pools = {}
    for free in _free_positions(constant, selected):
        scope, block, role = free.scope, free.block, free.role
        keys = _entity_keys(constant, scope, block)
        rows = np.asarray([entities.setdefault(keys[i], len(entities)) for i in free.members])
        owner = scope.name if isinstance(scope, OwnerDraft) else scope.owner
        count = block.shape[-1] if block.key == "thresholds" else None
        indices = np.asarray(
            [
                pools.setdefault((owner, block.key, role, trait, count), len(pools))
                for trait in free.traits
            ]
        )
        conditional = conditional_defaults(scope.specification, role)
        yield free, rows, indices, conditional


def _dif_pools(constant, selected, options, anchors):
    """Remove anchored members before allocating independent or shared person effects."""
    _, first = next(iter(selected.values()))
    requested = {_anchor_key(first.key, value): value for value in options.anchors}
    anchored, shared, count = set(), {}, 0
    for free in _free_positions(constant, selected):
        scope, block, role, positions, members, traits = free
        if requested and members is not None:
            keys = _entity_keys(constant, scope, block)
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


def _bind_pools(constant, groups, spec, slots):
    """Freeze each conditional, prior default and unit relationship at training time."""
    defaults, labels, targets = [], [], []
    for free, rows, pools, conditional in groups:
        scope, block, role, positions, _, traits = free
        link = conditional["link"]
        scale = "log_loading" if block.kind == "loading" and link == "log" else link
        for pool, trait in zip(pools, traits, strict=True):
            if pool == len(labels):
                defaults.append((scope.specification, role))
                labels.append((block.kind, scale, trait))
        centered = conditional["family"] == "TruncatedNormal" or block.ordered
        noncentered = spec.deviation_noncentered
        if noncentered and centered:
            raise NotImplementedError(
                "Truncated or ordered conditionals require centered parameters"
            )
        if "Intercept" in spec.priors:
            conditional["intercept_source"] = "user"
        if spec.parameter_residual_sd is not None:
            conditional["residual_sd_source"] = (
                "fixed" if isinstance(spec.parameter_residual_sd, Real) else "user"
            )
        stride = block.shape[-1] if block.ordered else 1
        lookup = np.full(int(np.prod(block.shape)) // stride, -1, dtype=np.int64)
        lookup[positions] = pools
        unit_pools = []
        for unit, local in slots.get(block.binding_id, ()):
            indices = lookup[constant[local].values.ravel() // stride]
            unit_pools.extend((unit, pool) for pool in np.unique(indices[indices >= 0]).tolist())
        targets.append(
            _Binding(
                block.binding_id,
                role,
                readonly(positions),
                readonly(rows),
                readonly(pools),
                MappingProxyType(conditional),
                not centered if noncentered is None else noncentered,
                tuple(unit_pools),
                index=len(targets),
            )
        )
    return defaults, labels, targets


def _rank_check(matrix, label):
    """Check the final training columns, after Formulae coding and pooling."""
    rank = np.linalg.matrix_rank(np.asarray(matrix, dtype=np.float64))
    if rank != matrix.shape[1]:
        raise ValueError(f"{label}: regression design columns are linearly dependent")


class _CoefficientLaw(NamedTuple):
    priors: dict
    roles: np.ndarray
    standardized: np.ndarray
    residual_roles: np.ndarray | None
    fixed_scale: float | None
    joint: bool


def _coefficient_law(
    spec, design, defaults, overrides, *, theta, person_effects, joint_prior, laplace
):
    if joint_prior is not None:
        roles = np.full((len(defaults), design.sizes["term"]), "prior_0", dtype=object)
        return _CoefficientLaw(
            {"prior_0": joint_prior}, roles, np.zeros(roles.shape, dtype=bool), None, None, True
        )
    overrides = overrides or {}
    if unknown := overrides.keys() - {type(model).__name__ for model, _ in defaults}:
        raise ValueError(f"No applicable free parameter targets for models: {sorted(unknown)}")
    terms = design.term.values
    for family, model_priors in overrides.items():
        if unknown := model_priors.keys() - {*terms, "common"}:
            raise ValueError(f"{family}: priors for unknown design columns: {sorted(unknown)}")
    learn_strength = "dif_strength" in design.attrs
    native, registered = {}, {}
    roles = np.empty((len(defaults), len(terms)), dtype=object)
    standardized = np.zeros(roles.shape, dtype=bool)
    residual_defaults = []

    def register(prior, *, term=None, family=None):
        # A non-scalar model override describes only that model's pools.
        scope = family if family is not None and any(prior_shape(prior)) else None
        key = term, scope, PriorPreparation.key(prior)
        if key not in registered:
            registered[key] = f"prior_{len(native)}"
            native[registered[key]] = prior
        return registered[key]

    for pool, (model, role) in enumerate(defaults):
        intercept, residual, slope_sigma = (
            (None, None, 1.0) if person_effects else regression_defaults(model, role)
        )
        residual_defaults.append(residual)
        family = type(model).__name__
        by_model = overrides.get(family, {})
        for column, term in enumerate(terms):
            fallback = None if term == "Intercept" else "common"
            prior = by_model.get(term, by_model.get(fallback))
            model_override = prior is not None
            if prior is None:
                prior = spec.priors.get(term, spec.priors.get(fallback))
            standardized[pool, column] = person_effects and not laplace and prior is None
            if prior is None and term == "Intercept":
                prior = intercept
            if prior is None:
                sigma = slope_sigma / design.attrs["prior_scale_divisors"][term]
                if not isfinite(sigma) or sigma <= 0:
                    raise ValueError(f"Regression {term}: invalid automatic prior SD")
                if laplace:
                    # Loading effects live on the log scale.
                    b = 1 if learn_strength else (1 / 6 if role == "loading_magnitude" else 1 / 3)
                    prior = PriorPreparation.default(pm.Laplace.dist, mu=0, b=b * sigma)
                else:
                    prior = PriorPreparation.default(pm.Normal.dist, mu=0, sigma=sigma)
            require_proper(prior, role=f"Regression {term}")
            if (
                spec.coefficient_noncentered
                and term != "Intercept"
                and not isinstance(prior.owner.op, pm.Normal.rv_type)
            ):
                raise NotImplementedError("Noncentered coefficients require a native Normal prior")
            roles[pool, column] = register(
                prior, term=str(term), family=family if model_override else None
            )
    residual_roles, fixed = None, None
    if not theta and (not person_effects or standardized.any()):
        scale = spec.parameter_residual_sd
        if isinstance(scale, Real):
            fixed = scale
            residual_roles = np.full(len(defaults), "residual_sd", dtype=object)
        else:
            if person_effects and scale is None:
                scale = PriorPreparation.default(pm.HalfNormal.dist, sigma=0.5)
            residual_roles = np.empty(len(defaults), dtype=object)
            for pool, default in enumerate(residual_defaults):
                prior = default if scale is None else scale
                require_proper(prior, role="Regression residual_sd")
                residual_roles[pool] = register(prior)
    return _CoefficientLaw(native, roles, standardized, residual_roles, fixed, False)


def _pool_priors(law, pools):
    """Read independent prior batches in the declaration's original pool order."""
    priors = dict(law.priors)
    for roles in (law.roles, law.residual_roles):
        if roles is None or len(pools) == len(roles):
            continue
        keep = np.zeros(len(roles), dtype=bool)
        keep[pools] = True
        for role in dict.fromkeys(roles[pools].flat):
            if role not in priors or not prior_shape(priors[role])[0]:
                continue
            mask = roles == role
            retained = keep[np.nonzero(mask)[0]]
            if not retained.all():
                priors[role] = subset_prior(priors[role], np.flatnonzero(retained), [mask.sum()])
    return priors


def _coefficient_layout(draft, declaration, pools):
    name, arrays = declaration.name, draft.arrays
    law, design = declaration.law, declaration.design
    theta = declaration.theta
    person_effects = declaration.person_effects
    terms = list(design.term.values)
    pool_dim, term_dim = f"{name}_pool", f"{name}_term"
    coordinates = {pool_dim: np.arange(len(pools), dtype=np.int64), term_dim: terms}
    roles, standardized = law.roles[pools], law.standardized[pools]
    labels = tuple(
        readonly(np.asarray(values))
        for values in zip(*(declaration.labels[pool] for pool in pools), strict=True)
    )
    if theta:
        population = draft.population
        population.recipe["regression"] = name
        by_group = population.recipe["regression_by_group"]
        coordinates["theta_predictor"] = terms
        dims = (
            ("population_group", "theta_predictor", "trait")
            if by_group
            else ("theta_predictor", "trait")
        )
        coordinates.update({dim: arrays.variables[dim] for dim in dims if dim != "theta_predictor"})
    else:
        dims = pool_dim, term_dim
    arrays.add_coords(coordinates)
    for field, values in zip(REGRESSION_POOL_FIELDS, labels, strict=True):
        arrays[f"{pool_dim}_{field}"] = pool_dim, values
    layout = parameter_block_layout(
        arrays,
        "population" if theta else name,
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
        population.blocks.append(layout)
    flat_roles = np.empty(roles.size, dtype=object)
    flat_roles[positions.ravel()] = roles.ravel()
    layout.noncentered = design.attrs["coefficient_noncentered"]
    layout.joint_per_pool = law.joint
    if layout.noncentered and "Intercept" in terms:
        layout.centered_roles = tuple(dict.fromkeys(roles[:, terms.index("Intercept")]))
    layout.prior_role_index = f"{name}_coefficient_prior_role"
    arrays[layout.prior_role_index] = arrays[layout.free_flat].dims, flat_roles
    arrays[f"{name}_coefficient_positions"] = (pool_dim, term_dim), positions
    if person_effects:
        arrays[f"{name}_standardized"] = (pool_dim, term_dim), standardized
    layouts = [layout]
    if law.residual_roles is not None:
        fixed = (
            None if law.fixed_scale is None else np.full(len(pools), law.fixed_scale, dtype=float)
        )
        residual_roles = law.residual_roles[pools]
        residual = parameter_block_layout(
            arrays,
            name,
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
            residual.prior_role_index = f"{name}_residual_sd_prior_role"
            arrays[residual.prior_role_index] = arrays[residual.free_flat].dims, residual_roles
        layouts.append(residual)
    priors = _pool_priors(law, pools)
    records_by_role = {}
    for current in layouts:
        records_by_role.update(freeze_prior_shapes(arrays, current, priors))
    return (
        layouts,
        readonly(positions),
        labels,
        readonly(standardized) if person_effects else None,
        design.assign_attrs(resolved_priors=records_by_role),
    )


def _align_people(constant, spec, *, cache):
    columns = spec.id_columns
    if len(columns) != 1:
        raise ValueError("Person-level regression requires a single person ID column")
    context = f"Regression {spec.formula.strip()!r}"
    source = identity_index(spec.data, columns, f"{context} data")
    key = columns, tuple(source)
    if key not in cache:
        keys = pd.DataFrame({columns[0]: pd.Series(constant["person"].values, dtype=object)})
        wanted = identity_index(keys, columns, f"{context} keys")
        cache[key] = match_rows(source, wanted, columns, context)
    return cache[key]


def _theta_design(draft, spec, feature_columns, *, aligned_rows=None):
    if spec.parameter_residual_sd is not None or spec.deviation_noncentered is not None:
        raise ValueError("Theta regression uses the existing population scale and parameterization")
    constant, population = draft.arrays, draft.population
    recipe = population.recipe
    reference = None
    if recipe["groups"]:
        reference = constant["person_group"].values == recipe["groups"].index(
            recipe["reference_group"]
        )
    design = fit_design(
        spec,
        None,
        include_intercept=False,
        feature_columns=feature_columns,
        reference_rows=reference,
        aligned_rows=_align_people(constant, spec, cache={})
        if aligned_rows is None
        else aligned_rows,
    )
    if recipe["group"] in {record["name"] for record in design.attrs["feature_records"]}:
        raise ValueError("Theta formula cannot repeat the population group column")
    design.attrs["reference_group"] = recipe["reference_group"]
    x, groups = design.X.values, constant["person_group"].values
    group_count = constant.sizes["population_group"]
    if recipe["regression_by_group"]:
        for group in range(group_count):
            selected = x[groups == group]
            _rank_check(np.column_stack([np.ones(len(selected)), selected]), f"Theta group {group}")
    else:
        _rank_check(np.column_stack([np.eye(group_count)[groups], x]), "Theta")
    traits = constant.sizes["trait"]
    rows, pools = theta_target_indices(groups, traits, by_group=recipe["regression_by_group"])
    pool_count = group_count * traits if recipe["regression_by_group"] else traits
    conditional = dict(
        family="Normal",
        link="identity",
        bounds=None,
        intercept_source="population_mean",
        residual_sd_source="population_covariance",
    )
    defaults = [(population.specification, "population_mean")] * pool_count
    target = _Binding(
        -1, "theta", None, readonly(rows), readonly(pools), MappingProxyType(conditional), False
    )
    return design, defaults, [("theta", "trait", -1)] * pool_count, [target]


def _measurement_design(spec, entities, features, targets):
    """Fit one encoder and check the design on each distinct surviving pool."""
    columns = spec.id_columns
    frame = pd.DataFrame(list(entities), columns=columns, dtype=object)
    design = fit_design(spec, frame, feature_columns=features)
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


def _dif_law(design, target, options, custom_prior):
    """Apply the joint contrast basis when eligible and freeze learned strength metadata."""
    categorical = all(record["kind"] == "category" for record in design.attrs["feature_records"])
    if options.categorical and not categorical:
        raise ValueError("DIF groups require categorical columns; cast numeric group labels")
    joint_prior = None
    reference, bounded = sqrt(10), False
    pairwise = options.pairwise
    if categorical and pairwise is not None:
        if custom_prior:
            raise ValueError("PairwiseL1 supplies the entire joint coefficient prior")
        design = pairwise_design(design)
        group_count = len(design.attrs["group_basis"])
        bounded = pairwise.cutoff is not None
        reference = 1.5 if bounded else 3.0
        if bounded and target == "loading_magnitude":
            reference = 3.0 * sqrt(design.sizes["row"] / 800) * (2 / group_count)
        joint_prior = PairwiseL1.dist(
            group_count,
            strength=reference if options.learn_strength else pairwise.strength,
            cutoff=pairwise.cutoff,
            base_sd=pairwise.base_sd,
        )
    if options.learn_strength:
        prior = options.strength_prior
        squared = prior is None
        upper = None
        if squared:
            prior = pm.Gamma.dist(alpha=10, beta=10 / reference**2)
            if bounded:
                upper = 2 * reference
                prior = pm.Truncated.dist(prior, lower=(reference / 2) ** 2, upper=upper**2)
        else:
            validate_prior(prior, shape=(), role="DIF strength")
            require_proper(prior, role="DIF strength")
            lower, limit = prior_support(prior)
            if lower < 0 or limit <= 0:
                raise ValueError("DIF strength prior must have positive support")
            if bounded:
                if not isfinite(limit):
                    raise ValueError(
                        "Truncated PairwiseL1 strength prior requires a finite upper bound"
                    )
                upper = float(limit)
        if upper is not None:
            truncated_normalizer(group_count, upper, pairwise.cutoff, pairwise.base_sd)
        design.attrs["dif_strength"] = DifStrengthSpec(prior=prior, squared=squared, upper=upper)
    return design, joint_prior


class _OrdinaryPrior(NamedTuple):
    prior: TensorVariable
    shape: tuple[int, ...]
    strict: bool | None


@dataclass(frozen=True)
class _RegressionDeclaration:
    """Fitted encoder and full pool law with compact bindings into the surviving grid.

    original_pools maps compact pools to the original labels, priors and sparse IDs.
    The theta grid always includes training groups absent from the replay cohort.
    """

    index: int
    binding_start: int
    theta: bool
    design: Dataset
    law: _CoefficientLaw
    labels: tuple[tuple[str, str, int], ...]
    original_pools: np.ndarray
    targets: tuple[_Binding, ...]
    keys: frozenset[tuple]
    person_effects: bool
    entry_ids: tuple[np.ndarray, ...] = ()

    @property
    def name(self):
        return f"r{self.index}"


@dataclass(frozen=True)
class ParameterDeclarations:
    """Effective ordinary and conditional declarations for one frozen design."""

    catalogue: TargetCatalogue
    ordinary: Mapping = dataclass_field(default_factory=lambda: MappingProxyType({}))
    regressions: tuple[_RegressionDeclaration, ...] = ()
    dif_anchors: tuple = ()
    next_regression_id: int = 0
    next_binding_id: int = 0
    marginal_correlation: bool = False

    def without(self, keys, *, person_effects=False):
        """Replace the selected role owners while retaining independent DIF formulas."""
        regressions = []
        for declaration in self.regressions:
            if declaration.person_effects != person_effects or not (
                removed := declaration.keys & keys
            ):
                regressions.append(declaration)
                continue
            retained = declaration.keys - removed
            role_keys = {key[:2] for key in retained}
            targets = tuple(
                target
                for target in declaration.targets
                if (target.binding_id, target.role) in role_keys
            )
            if not targets:
                continue
            # Compact only when replacement actually drops a pool. Shared effects may survive.
            original = declaration.original_pools
            kept = np.unique(np.concatenate([target.pools for target in targets]))
            if len(kept) != len(original):
                remap = np.full(len(original), -1, dtype=np.int64)
                remap[kept] = np.arange(len(kept))
                original = readonly(original[kept])
                targets = tuple(
                    replace(
                        target,
                        pools=readonly(remap[target.pools]),
                        unit_pools=tuple(
                            (unit, int(remap[pool])) for unit, pool in target.unit_pools
                        ),
                    )
                    for target in targets
                )
            regressions.append(
                replace(declaration, original_pools=original, targets=targets, keys=retained)
            )
        anchors = self.dif_anchors
        if person_effects:
            anchors = tuple(anchor for anchor in anchors if anchor[:3] not in keys)
        return replace(self, regressions=tuple(regressions), dif_anchors=anchors)

    def for_people(self, draft, predictors, effects, resized):
        """Rebind person-dependent declarations to replayed predictor rows."""
        layout = draft.arrays
        labels = layout["person"].values
        ordinary = dict(self.ordinary)
        for binding, block, defaults in resized:
            role = block.prior_role
            override = ordinary.pop((binding, role), None)
            freeze_prior_shapes(
                layout, block, defaults if override is None else {role: override.prior}
            )
            if override is not None:
                ordinary[block.binding_id, role] = override._replace(
                    shape=tuple(block.prior_shapes[role])
                )

        regressions = []
        for declaration in self.regressions:
            theta = declaration.theta
            if theta or declaration.name in effects:
                design = declaration.design.drop_dims("row").assign(
                    row=np.arange(len(labels), dtype=np.int64),
                    X=(("row", "term"), predictors if theta else effects[declaration.name]),
                    key_0=("row", labels),
                )
                freeze_arrays(design)
                targets = declaration.targets
                if theta:
                    recipe = draft.population.recipe
                    rows, pools = theta_target_indices(
                        layout["person_group"].values,
                        layout.sizes["trait"],
                        by_group=recipe["regression_by_group"],
                    )
                    targets = (replace(targets[0], rows=readonly(rows), pools=readonly(pools)),)
                declaration = replace(declaration, design=design, targets=targets)
            regressions.append(declaration)
        return replace(
            self,
            regressions=tuple(regressions),
            ordinary=MappingProxyType(ordinary),
            next_binding_id=draft.next_binding_id,
            catalogue=TargetCatalogue(draft) if resized else self.catalogue,
        )


def declare_regressions(
    draft: DesignDraft,
    snapshot,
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
    active, replaced = _active_updates(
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
    binding = max(snapshot.next_binding_id, draft.next_binding_id)
    constant = draft.arrays
    person_rows, new = {}, []
    anchor_records = list(snapshot.dif_anchors)
    default_dif = DifDeclaration()
    for index, (target, spec, selected) in enumerate(active, snapshot.next_regression_id):
        features = features_by_formula[spec.formula]
        theta = target == "theta"
        options = dif_options.get((target, spec.formula.strip()), default_dif)
        overrides = qualified_priors.pop(target, None)
        joint_prior, anchors = None, []
        if theta:
            design, defaults, labels, targets = _theta_design(
                draft, spec, features, aligned_rows=theta_alignment
            )
        else:
            _, block = next(iter(selected.values()))
            entities = {}
            groups = (
                _dif_pools(constant, selected, options, anchors)
                if person_effects
                else _measurement_pools(constant, selected, entities)
            )
            defaults, labels, targets = _bind_pools(
                constant, groups, spec, snapshot.catalogue.slots
            )
            if person_effects:
                population = draft.population.recipe
                design = fit_design(
                    spec,
                    None,
                    include_intercept=False,
                    feature_columns=features,
                    aligned_rows=_align_people(constant, spec, cache=person_rows),
                    group_columns=options.group_columns,
                    reference_levels=options.reference_levels,
                    population_reference=(population["group"], population["reference_group"]),
                )
                design, joint_prior = _dif_law(
                    design,
                    block.key,
                    options,
                    spec.priors
                    or overrides
                    or spec.parameter_residual_sd is not None
                    or spec.coefficient_noncentered,
                )
            else:
                if block.key == "thresholds":
                    spec = _canonical_pairs(spec, entities)
                elif len(spec.id_columns) != 1:
                    raise ValueError("Statement/item regression requires one ID column")
                design = _measurement_design(spec, entities, features, targets)
        law = _coefficient_law(
            spec,
            design,
            defaults,
            overrides,
            theta=theta,
            person_effects=person_effects,
            joint_prior=joint_prior,
            laplace=options.laplace or (options.pairwise is not None and joint_prior is None),
        )
        anchor_records.extend(
            (binding_id, role, design.attrs["formula"], labels)
            for binding_id, role, labels in anchors
        )
        freeze_arrays(design)
        new.append(
            _RegressionDeclaration(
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
        ordinary=snapshot.ordinary
        if person_effects
        else MappingProxyType(
            {key: prior for key, prior in snapshot.ordinary.items() if key not in replaced}
        ),
        regressions=regressions,
        dif_anchors=tuple(anchor_records),
        next_regression_id=snapshot.next_regression_id + len(new),
        next_binding_id=binding,
    )


def _ordinary_layout(draft, snapshot):
    """Assign a single ordinary or conditional owner to each base prior role."""
    conditional = set().union(*(d.keys for d in snapshot.regressions if not d.person_effects))
    for scope in draft.scopes:
        spec = scope.specification
        priors = dict(spec.priors)
        for block in scope.blocks:
            for role in block.prior_groups:
                key = block.binding_id, role
                if key in conditional:
                    priors.pop(role, None)
                    block.prior_shapes.pop(role, None)
                    strict = True
                elif (override := snapshot.ordinary.get(key)) is not None:
                    priors[role] = override.prior
                    block.prior_shapes[role] = list(override.shape)
                    strict = override.strict
                else:
                    continue
                if role in {"location_positive", "location_negative"}:
                    block.orientation_strict[role.removeprefix("location_")] = strict
        if priors != spec.priors:
            check_asymptote_priors(scope.blocks, priors)
            scope.specification = replace(spec, priors=priors)


@dataclass(frozen=True, slots=True)
class CompiledParameters:
    """Native runtime handoff for one calibration design and current person axis."""

    catalogue: ParameterCatalogue
    regressions: tuple[PreparedRegression, ...]
    population: PopulationLayout
    dif_anchors: Mapping[tuple[str, str], tuple]
    marginal_correlation: bool

    def for_people(self, declarations, groups, predictors):
        """Share measurement layouts and bind new rows to the existing coefficients."""
        regressions = []
        predictors = readonly(predictors)
        variables = {"predictors": (("person", "theta_predictor"), predictors)}
        for plan, fitted in zip(self.regressions, declarations.regressions, strict=True):
            if fitted.theta:
                (target,) = fitted.targets
                variables = {
                    f"{plan.name}_target_{target.index}": (
                        ("regression_target_field", "person", "trait"),
                        np.stack((target.rows, target.pools)),
                    )
                }
                plan = replace(plan, targets=(target.resolve(None),))
            if fitted.theta or fitted.person_effects:
                plan = replace(plan, design=fitted.design.assign_attrs(plan.design.attrs))
            regressions.append(plan)
        population = replace(self.population, person_group=readonly(groups), predictors=predictors)
        return replace(self, population=population, regressions=tuple(regressions)), variables

    @property
    def theta_regression(self) -> PreparedRegression | None:
        name = self.population.regression_name
        return next((plan for plan in self.regressions if plan.name == name), None)


def _prepared_regression(name, design, blocks, positions, standardized, targets):
    metadata = design.attrs
    coefficient_block, *residual_blocks = blocks
    return PreparedRegression(
        name=name,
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
        dif_strength=metadata.get("dif_strength"),
        coefficient_positions=positions,
        coefficient_entries=readonly(coefficient_block.entry_index.ravel()[positions]),
        targets=targets,
        standardized_coefficients=standardized,
    )


def compile_parameters(
    draft: DesignDraft, snapshot: ParameterDeclarations, invariants: Mapping
) -> tuple[CompiledParameters, dict[str, Dataset], ParameterDeclarations]:
    """Build all parameter entries and relationships from the effective declarations."""
    constant = draft.arrays
    _ordinary_layout(draft, snapshot)
    theta = next((d for d in snapshot.regressions if d.theta), None)
    if theta is not None:
        del constant.variables["predictors"]
        del constant.variables["theta_predictor"]
        del constant.sizes["theta_predictor"]

    regressions, entries, regression_priors, entry_ids = [], [], {}, {}
    offset = draft.population.parameter_set_index + 1
    for declaration in snapshot.regressions:
        name = declaration.name
        pools = declaration.original_pools
        layouts, positions, pool_labels, standardized, design = _coefficient_layout(
            draft, declaration, pools
        )
        regression_priors.update(
            (layout.binding_id, design.attrs["resolved_priors"]) for layout in layouts
        )
        for target in declaration.targets:
            variable = f"{name}_target_{target.index}"
            if target.positions is None:
                dims = ("person", "trait")
                constant.add_coords({dim: constant.variables[dim] for dim in dims})
            else:
                dims = (f"{variable}_position",)
                constant.add_coords({dims[0]: target.positions})
            constant[variable] = (
                ("regression_target_field", *dims),
                np.stack((target.rows, target.pools)),
            )
        for index, labels in enumerate(declaration.entry_ids):
            entry_ids[declaration.binding_start + index] = (
                labels if declaration.theta else labels[pools].ravel()
            )
        if not declaration.theta:
            draft.regressions.append(
                RegressionDraft(
                    name, offset + declaration.index, layouts, declaration.person_effects
                )
            )
        entries.append(
            RegressionEntries(
                declaration.index,
                layouts[0].binding_id,
                layouts[1].binding_id if len(layouts) == 2 else None,
                positions,
                design.term.values,
                pool_labels,
                tuple(target.unit_pools for target in declaration.targets),
            )
        )
        regressions.append((name, design, layouts, positions, standardized, declaration.targets))
    if theta is not None and not theta.entry_ids:
        check_population_directions(draft)
    catalogue = finalize_parameters(draft, entry_ids, invariants, entries, regression_priors)
    blocks = {
        block.binding_id: block for group in catalogue.blocks_by_scope.values() for block in group
    }
    plans = tuple(
        _prepared_regression(
            name,
            design,
            tuple(blocks[layout.binding_id] for layout in layouts),
            positions,
            standardized,
            tuple(
                target.resolve(None if target.positions is None else blocks[target.binding_id])
                for target in targets
            ),
        )
        for name, design, layouts, positions, standardized, targets in regressions
    )
    scope = draft.population
    recipe = scope.recipe
    population = PopulationLayout(
        specification=scope.specification,
        blocks=catalogue.blocks_by_scope[scope.name],
        recipe=MappingProxyType(dict(recipe, groups=list(recipe["groups"]))),
        theta_parameterization=scope.theta_parameterization,
        person_group=readonly(constant["person_group"].values),
        predictors=readonly(
            constant["predictors"].values if theta is None else theta.design.X.values
        ),
        centered_index=readonly(constant["centered_index"].values),
        noncentered_index=readonly(constant["noncentered_index"].values),
    )
    by_term = defaultdict(dict)
    for _, role, formula, labels in snapshot.dif_anchors:
        by_term[role, formula].update(dict.fromkeys(labels))
    compiled = CompiledParameters(
        catalogue,
        plans,
        population,
        MappingProxyType({term: tuple(labels) for term, labels in by_term.items()}),
        snapshot.marginal_correlation,
    )
    groups = {
        **{f"/covariates/{plan.name}": plan.design for plan in plans},
        "/constant_data": draft.build_arrays(),
    }
    published = []
    for declaration in snapshot.regressions:
        if not declaration.entry_ids:
            start = declaration.binding_start
            coefficients = entry_ids[start]
            if not declaration.theta:
                coefficients = coefficients.reshape(declaration.law.roles.shape)
            ids = (coefficients,)
            if declaration.law.residual_roles is not None:
                ids += (entry_ids[start + 1],)
            for labels in ids:
                labels.flags.writeable = False
            declaration = replace(declaration, entry_ids=ids)
        published.append(declaration)
    return compiled, groups, replace(snapshot, regressions=tuple(published))


def _require_mutable(state, *, marginal=False):
    if any(group in state for group in ("posterior", "fixed_parameters", "estimates")):
        if marginal:
            raise ValueError("marginal_correlation is fixed after estimation or fixing parameters")
        raise ValueError("Update priors and regressions before estimation or fixing parameters")


def prepare_regressions(
    prepared: PreparedInputs,
    regressions: Sequence[tuple[str | tuple[str, str], Regression]] | None = None,
    *,
    marginal_correlation: bool | None = None,
    qualified_priors: Mapping | None = None,
    person_effects: bool = False,
    dif_options: Mapping[tuple[DifTarget, str], DifDeclaration] | None = None,
) -> PreparedInputs:
    """Validate and replace declarations, then compile a complete candidate."""
    if marginal_correlation is not None and not isinstance(marginal_correlation, bool):
        raise TypeError("marginal_correlation must be a bool or None")
    if regressions is None:
        declarations = []
    elif isinstance(regressions, Mapping):
        declarations = list(regressions.items())
    elif isinstance(regressions, Sequence) and not isinstance(regressions, str):
        declarations = list(regressions)
    else:
        raise TypeError("regressions must be an ordered sequence of declarations")
    changed = (
        marginal_correlation is not None and marginal_correlation != prepared.marginal_correlation
    )
    if not declarations and not changed:
        return prepared
    _require_mutable(prepared.data, marginal=not declarations)
    source = prepared._parameter_source
    frozen, snapshot = source.design, source.declarations
    if declarations:
        snapshot = declare_regressions(
            frozen.draft,
            snapshot,
            declarations,
            qualified_priors=qualified_priors,
            person_effects=person_effects,
            dif_options=dif_options,
        )
    if changed:
        snapshot = replace(snapshot, marginal_correlation=marginal_correlation)
    return prepared._compile(snapshot)


def prepare_priors(prepared: PreparedInputs, priors):
    """Validate native replacements and take ownership of their selected roles."""
    if not isinstance(priors, Mapping) or not priors:
        raise TypeError("priors must be a nonempty selector-to-native-prior mapping")
    _require_mutable(prepared.data)
    source = prepared._parameter_source
    frozen, snapshot = source.design, source.declarations
    declarations = [
        (tuple(key.split(".")) if isinstance(key, str) else (), prior)
        for key, prior in priors.items()
    ]
    active, replaced = _active_updates(snapshot.catalogue, declarations)
    ordinary = dict(snapshot.ordinary)
    for _, prior, selected in active:
        for (_, role), (_, layout) in selected.items():
            block = layout.copy()
            freeze_prior_shapes(frozen.draft.arrays, block, {role: prior}, only_roles={role})
            strict = (block.orientation_strict or {}).get(role.removeprefix("location_"))
            ordinary[block.binding_id, role] = _OrdinaryPrior(
                prior, tuple(block.prior_shapes[role]), strict
            )
    return prepared._compile(
        replace(snapshot.without(replaced), ordinary=MappingProxyType(ordinary))
    )
