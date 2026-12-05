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
from pyfcirt.covariates.specification import Regression, measurement_level, validate_formula
from pyfcirt.data.arrays import LayoutBuilder, freeze_arrays, readonly
from pyfcirt.data.constraints import (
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
    parameter_scopes,
)
from pyfcirt.data.grouping import theta_target_indices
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
    from pyfcirt.models.specification import MeasurementSpec


class _SelectedRole(NamedTuple):
    scope: dict | None
    owner: dict | None
    layout: dict | None
    role: str


class _RegressionTarget(NamedTuple):
    layout: dict
    role: str
    positions: np.ndarray | None
    rows: np.ndarray
    pools: np.ndarray
    conditional: dict


class _ItemTargets(NamedTuple):
    entities: list[tuple]
    defaults: list[tuple[MeasurementSpec, str]]
    targets: list[_RegressionTarget]
    pool_rows: list[set[int]]
    labels: list[tuple[str, str, int]]
    anchors: tuple[tuple[int, str, tuple], ...]


class _MeasurementRegressionDesign(NamedTuple):
    spec: Regression
    design: Dataset
    defaults: list[tuple[MeasurementSpec, str]]
    targets: list[_RegressionTarget]
    labels: list[tuple[str, str, int]]


class _PersonEffectDesign(NamedTuple):
    design: Dataset
    defaults: list[tuple[MeasurementSpec, str]]
    targets: list[_RegressionTarget]
    labels: list[tuple[str, str, int]]
    joint_prior: TensorVariable | None
    anchors: tuple[tuple[int, str, tuple], ...]


def _measurement_scopes(constant):
    owners = {owner["name"]: owner for owner in constant.attrs["owners"]}
    yield from ((owner, owner) for owner in owners.values())
    for measurement in constant.attrs["measurements"]:
        yield measurement, owners[measurement["owner"]]


def _selector_roles(layout, selector):
    roles = layout["prior_groups"]
    if layout["key"] == selector:
        return roles
    if layout["orientation"] is not None and selector in layout["prior_roles"].values():
        return (selector,) if selector in roles else ()
    return None


def _regression_target_problem(constant, layout, roles, target, *, person_effects):
    if not (layout["regression"] or (person_effects and layout.get("person_link") is not None)):
        return ValueError(f"Unsupported parameter target: {target!r}")
    if layout.get("shared") and layout["prior_groups"]:
        return ValueError("1PL common loading does not support item-specific regressions")
    if (
        roles
        and layout["ordered"]
        and constant[layout["free_flat"]].size != np.prod(layout["shape"])
    ):
        return NotImplementedError("Regression requires complete free ordered threshold vectors")
    return None


def available_covariate_targets(prepared, *, level, kind):
    """List the selector and predictor table for each eligible prepared target."""
    if level not in (None, "person", "statement", "pair", "item", "measurement"):
        raise ValueError("level must be person, statement, pair, item, measurement or None")
    if kind not in (None, "regression", "dif"):
        raise ValueError("kind must be regression, dif or None")
    constant = prepared._parameter_source.design.layout
    candidates = defaultdict(lambda: defaultdict(list))
    for scope, owner in _measurement_scopes(constant):
        family = type(scope["specification"]).__name__
        for layout in scope["blocks"]:
            selectors = (layout["key"],)
            if layout["orientation"] is not None:
                selectors += tuple(layout["prior_roles"].values())
            for selector in selectors:
                roles = _selector_roles(layout, selector)
                candidates[owner["channel"], selector][family].append((layout, roles))

    columns = ["target", "model", "level", "kind", "predictor_level"]
    rows = []
    if level in (None, "person") and kind in (None, "regression"):
        rows.append(("theta", None, "person", "regression", "person"))
    for (channel, selector), families in candidates.items():
        for family, matches in families.items():
            layout = matches[0][0]
            axis = measurement_level(channel, layout["key"]) if layout["dims"] else "measurement"
            if level is not None and level != axis:
                continue
            target = (channel, family, selector) if len(families) > 1 else (channel, selector)
            for usage in ("regression", "dif") if kind is None else (kind,):
                if not any(roles for _, roles in matches) or any(
                    _regression_target_problem(
                        constant, layout, roles, target, person_effects=usage == "dif"
                    )
                    for layout, roles in matches
                ):
                    continue
                label = target if usage == "regression" and len(target) == 3 else ".".join(target)
                rows.append((label, family, axis, usage, "person" if usage == "dif" else axis))
    return pd.DataFrame(rows, columns=columns)


def _active_updates(constant, declarations, *, regression=False, person_effects=False):
    """Resolve each selector once against the candidate; the last owner wins."""
    scopes = {"fc": [], "items": [], "population": [(constant.attrs["population"], None)]}
    if any(
        isinstance(target, tuple) and target and target[0] in ("fc", "items")
        for target, _ in declarations
    ):
        for scope, owner in _measurement_scopes(constant):
            scopes[owner["channel"]].append((scope, owner))

    resolved = {"theta": [_SelectedRole(None, None, None, "theta")]} if regression else {}
    for target, _ in declarations:
        if target == "theta":
            if not regression:
                raise ValueError("The Gaussian theta law has no ordinary-prior selector")
            continue
        if not isinstance(target, tuple) or len(target) not in (2, 3):
            raise ValueError(f"Unsupported parameter target: {target!r}")
        if target in resolved:
            continue
        channel, *family, selector = target
        if channel not in scopes or (
            channel == "population"
            and (
                regression
                or family
                or selector not in {"population_mean", "population_sd", "trait_correlation"}
            )
        ):
            raise ValueError(f"Unsupported parameter target: {target!r}")
        entries = []
        for scope, owner in scopes[channel]:
            if family and type(scope["specification"]).__name__ != family[0]:
                continue
            for layout in scope["blocks"]:
                roles = _selector_roles(layout, selector)
                if roles is None:
                    continue
                if regression and (
                    problem := _regression_target_problem(
                        constant, layout, roles, target, person_effects=person_effects
                    )
                ):
                    raise problem
                entries.extend(_SelectedRole(scope, owner, layout, str(role)) for role in roles)
        if not entries:
            raise ValueError(f"Parameter target {target!r} has no applicable free parameters")
        resolved[target] = entries

    claimed, active = set(), []
    for target, declaration in reversed(declarations):
        selected = []
        for entry in resolved[target]:
            binding_id = -1 if entry.layout is None else entry.layout["binding_id"]
            binding_role = (binding_id, entry.role)
            if person_effects:
                binding_role += (declaration.formula.strip(),)
            if binding_role not in claimed:
                selected.append(entry)
                claimed.add(binding_role)
        if selected:
            active.append((target, declaration, selected))
    active.reverse()
    return active, claimed


def _pair_keys(constant, scope):
    block = constant["unit_id"].values[scope["unit_index"]]
    indices = constant[scope["pair_indices"]].values
    labels = constant["statement_label"].values
    first, second = (labels[constant[f"pair_statement_{side}"].values[indices]] for side in (1, 2))
    return [(block, a, b) for a, b in zip(first, second, strict=True)]


def _canonical_pairs(spec, entities):
    columns = spec.id if isinstance(spec.id, tuple) else (spec.id,)
    if len(columns) != 3:
        raise ValueError("Threshold regression requires id=(block, statement_1, statement_2)")
    canonical = {}
    for key in entities:
        canonical[key] = key
        canonical[(key[0], key[2], key[1])] = key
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


def _item_targets(constant, selected, key, *, person_effects=False, shared=False, anchors=()):
    entities, pools = {}, {}
    defaults, targets, pool_rows, labels = [], [], [], []
    requested = {_anchor_key(key, value): value for value in anchors}
    anchored, anchors_by_target = set(), []
    for scope, owner, layout, role in selected:
        spec = scope["specification"]
        conditional = (
            person_effect_defaults(spec, role, link=layout.get("person_link"))
            if person_effects
            else conditional_defaults(spec, role)
        )
        kind = layout["kind"]
        link = conditional["link"]
        scale = "log_loading" if kind == "loading" and link == "log" else link
        shape = tuple(layout["shape"])
        free = constant[layout["free_flat"]].values
        ordered = layout["ordered"]
        if not person_effects or (requested and shape):
            local_keys = (
                _pair_keys(constant, scope)
                if key == "thresholds"
                else [(label,) for label in constant[layout["dims"][0]].values]
            )
        positions = np.take(free, layout["prior_groups"][role])
        if ordered:
            positions = np.unique(positions // shape[-1])
        dimensions = shape[:-1] if ordered else shape
        if requested and dimensions:
            entry = positions // int(np.prod(dimensions[1:]))
            mask = np.ones(len(local_keys), dtype=bool)
            labels_for_target = []
            for index in np.unique(entry):
                label = local_keys[index] if key == "thresholds" else local_keys[index][0]
                canonical = _anchor_key(key, label)
                if canonical in requested:
                    mask[index] = False
                    anchored.add(canonical)
                    labels_for_target.append(label)
            positions = positions[mask[entry]]
            if labels_for_target:
                anchors_by_target.append((layout["binding_id"], role, tuple(labels_for_target)))
        if not len(positions):
            continue
        rows, indices = np.empty_like(positions), np.empty_like(positions)
        count = shape[-1] if key == "thresholds" else None
        trait_axis = layout["dims"].index("trait") if "trait" in layout["dims"] else None
        coordinates = (
            zip(*np.unravel_index(positions, dimensions), strict=True)
            if dimensions
            else [()] * len(positions)
        )
        for index, position in enumerate(coordinates):
            trait = position[trait_axis] if trait_axis is not None else -1
            if person_effects:
                signature = (
                    (kind, role, link) if shared else (layout["binding_id"], positions[index])
                )
                row = 0
            else:
                signature = owner["name"], key, role, trait, count
                row = entities.setdefault(local_keys[position[0]], len(entities))
            if signature not in pools:
                pools[signature] = len(pools)
                defaults.append((scope["specification"], role))
                pool_rows.append(set())
                labels.append((kind, scale, trait))
            pool = pools[signature]
            rows[index], indices[index] = row, pool
            pool_rows[pool].add(row)
        targets.append(_RegressionTarget(layout, role, positions, rows, indices, conditional))
    if missing := [value for key, value in requested.items() if key not in anchored]:
        raise ValueError(f"DIF anchors do not match free targets: {missing!r}")
    if not targets:
        raise ValueError("DIF anchors leave no free targets for the declared parameter")
    return _ItemTargets(
        list(entities), defaults, targets, pool_rows, labels, tuple(anchors_by_target)
    )


def _rank_check(matrix, label):
    """Check the final training columns, after Formulae coding and pooling."""
    rank = np.linalg.matrix_rank(np.asarray(matrix, dtype=np.float64))
    if rank != matrix.shape[1]:
        raise ValueError(f"{label}: regression design columns are linearly dependent")


def _resolve_coefficients(
    spec,
    design,
    pool_defaults,
    qualified_priors=None,
    *,
    person_effects=False,
    laplace=False,
    learn_strength=False,
):
    qualified_priors = qualified_priors or {}
    if unknown := qualified_priors.keys() - {type(model).__name__ for model, _ in pool_defaults}:
        raise ValueError(f"No applicable free parameter targets for models: {sorted(unknown)}")
    terms = design.term.values
    for family, overrides in qualified_priors.items():
        if unknown := overrides.keys() - {*terms, "common"}:
            raise ValueError(f"{family}: priors for unknown design columns: {sorted(unknown)}")
    native, roles, standardized, registered = [], [], [], {}

    def register(prior, *, term=None, family=None):
        # A non-scalar model override describes only that model's pools.
        scope = family if family is not None and any(prior_shape(prior)) else None
        key = term, scope, PriorPreparation.key(prior)
        if key not in registered:
            registered[key] = f"prior_{len(native)}"
            native.append(prior)
        return registered[key]

    for model, role in pool_defaults:
        intercept, _, slope_sigma = (
            (None, None, 1.0) if person_effects else regression_defaults(model, role)
        )
        row, automatic = [], []
        family = type(model).__name__
        by_model = qualified_priors.get(family, {})
        for term in terms:
            fallback = None if term == "Intercept" else "common"
            prior = by_model.get(term, by_model.get(fallback))
            model_override = prior is not None
            if prior is None:
                prior = spec.priors.get(term, spec.priors.get(fallback))
            automatic.append(person_effects and not laplace and prior is None)
            if prior is None:
                if term == "Intercept":
                    prior = intercept
                else:
                    sigma = slope_sigma / design.attrs["prior_scale_divisors"][term]
                    if not isfinite(sigma) or sigma <= 0:
                        raise ValueError(f"Regression {term}: invalid automatic prior SD")
                    if laplace:
                        # Loading effects live on the log scale. Continuous terms
                        # use the scale of their frozen formula design columns.
                        b = (
                            1
                            if learn_strength
                            else (1 / 6 if role == "loading_magnitude" else 1 / 3)
                        )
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
            row.append(register(prior, term=str(term), family=family if model_override else None))
        roles.append(row)
        standardized.append(automatic)
    return native, np.asarray(roles, dtype=object), register, np.asarray(standardized)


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
    native, roles, register, standardized = _resolve_coefficients(
        spec,
        design,
        defaults,
        overrides,
        person_effects=person_effects,
        laplace=laplace,
        learn_strength="dif_strength" in design.attrs,
    )
    residual_roles, fixed = None, None
    if not theta and (not person_effects or standardized.any()):
        residual_roles = []
        for model, role in defaults:
            prior = spec.parameter_residual_sd
            if isinstance(prior, Real):
                fixed = prior
                residual_roles.append("residual_sd")
            else:
                if prior is None:
                    prior = (
                        PriorPreparation.default(pm.HalfNormal.dist, sigma=0.5)
                        if person_effects
                        else regression_defaults(model, role)[1]
                    )
                require_proper(prior, role="Regression residual_sd")
                residual_roles.append(register(prior))
        residual_roles = np.asarray(residual_roles, dtype=object)
    return _CoefficientLaw(
        {f"prior_{index}": prior for index, prior in enumerate(native)},
        roles,
        standardized,
        residual_roles,
        fixed,
        False,
    )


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


def _coefficient_layout(arrays, name, declaration, pools):
    spec, law, design = declaration.spec, declaration.law, declaration.design
    theta = declaration.target == "theta"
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
        population = arrays.attrs["population"]
        population["recipe"]["regression"] = name
        by_group = population["recipe"]["regression_by_group"]
        coordinates["theta_predictor"] = terms
        dims = (
            ("population_group", "theta_predictor", "trait")
            if by_group
            else ("theta_predictor", "trait")
        )
        coordinates.update({dim: arrays.variables[dim] for dim in dims if dim != "theta_predictor"})
    arrays.add_coords(coordinates)
    for field, values in zip(REGRESSION_POOL_FIELDS, labels, strict=True):
        arrays[f"{pool_dim}_{field}"] = pool_dim, values
    if theta:
        layout = parameter_block_layout(
            arrays,
            "population",
            "B",
            dims,
            str(roles.flat[0]),
            kind="regression_coefficient",
            component="regression",
        )
        shape = tuple(layout["shape"])
        positions = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
        positions = (
            positions.transpose(0, 2, 1).reshape(-1, len(terms)) if by_group else positions.T
        )
        flat_roles = np.empty(np.prod(shape), dtype=object)
        flat_roles[positions.ravel()] = roles.ravel()
        population["blocks"].append(layout)
        records = [dict(scope="population", key="B", binding_id=layout["binding_id"])]
    else:
        layout = parameter_block_layout(
            arrays,
            name,
            "coefficients",
            (pool_dim, term_dim),
            str(roles.flat[0]),
            fixed_for_scoring=person_effects,
            kind="regression_coefficient",
            component="regression",
        )
        positions = np.arange(roles.size, dtype=np.int64).reshape(roles.shape)
        flat_roles = roles.ravel()
        records = [layout]
    layout["noncentered"] = spec.coefficient_noncentered
    if law.joint:
        layout["joint_per_pool"] = True
    if spec.coefficient_noncentered and "Intercept" in terms:
        layout["centered_roles"] = tuple(dict.fromkeys(roles[:, terms.index("Intercept")]))
    role_variable = f"{name}_coefficient_prior_role"
    arrays[role_variable] = arrays[layout["free_flat"]].dims, flat_roles
    layout["prior_role_index"] = role_variable
    position_variable = f"{name}_coefficient_positions"
    arrays[position_variable] = (pool_dim, term_dim), positions
    if person_effects:
        arrays[f"{name}_standardized"] = (pool_dim, term_dim), standardized
    actual_layouts = [layout]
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
            sources=None if fixed is None else np.full(fixed.shape, "fixed", dtype="U16"),
            fixed_for_scoring=person_effects,
            kind="regression_sd",
            component="regression",
            domain="positive",
        )
        if len(set(law.residual_roles)) > 1:
            role_variable = f"{name}_residual_sd_prior_role"
            arrays[role_variable] = (
                arrays[residual["free_flat"]].dims,
                np.asarray(residual_roles, dtype=object),
            )
            residual["prior_role_index"] = role_variable
        records.append(residual)
        actual_layouts.append(residual)
    priors = _pool_priors(law, pools)
    records_by_role = {}
    for current in actual_layouts:
        records_by_role.update(freeze_prior_shapes(arrays, current, priors))
    # One coefficient/scale prior record mapping is the persisted source of truth.
    return (
        records,
        readonly(positions),
        labels,
        readonly(standardized) if person_effects else None,
        design.assign_attrs(resolved_priors=records_by_role),
    )


@dataclass(frozen=True)
class _TargetBinding:
    binding_id: int
    role: str
    positions: np.ndarray | None
    rows: np.ndarray
    pools: np.ndarray
    conditional: Mapping
    noncentered: bool
    unit_pools: tuple[tuple[int, int], ...]

    def resolve(self, blocks):
        return RegressionTarget(
            block=None if self.binding_id == -1 else blocks[self.binding_id],
            prior_role=self.role,
            row_index=self.rows,
            pool_index=self.pools,
            conditional=self.conditional,
            noncentered=self.noncentered,
            local_position=self.positions,
            unit_indices=tuple(sorted({unit for unit, _ in self.unit_pools})),
        )


def _target_variable(name, index):
    return f"{name}_target_{index}"


def _store_targets(arrays, name, targets, spec, slots_by_binding):
    records, bindings = [], []
    for index, (layout, role, positions, rows, pools, conditional) in targets:
        requires_centered = conditional["family"] == "TruncatedNormal" or layout["ordered"]
        if spec.deviation_noncentered is True and requires_centered:
            raise NotImplementedError(
                "Truncated or ordered conditionals require centered parameters"
            )
        binding = layout["binding_id"]
        noncentered = spec.deviation_noncentered
        if binding == -1:
            noncentered = False
        elif noncentered is None:
            noncentered = not requires_centered
        index_variable = _target_variable(name, index)
        unit_pools = []
        if positions is None:
            dims = ("person", "trait")
            arrays.add_coords({dim: arrays.variables[dim] for dim in dims})
        else:
            dims = (f"{index_variable}_position",)
            arrays.add_coords({dims[0]: positions})
            # For ordered thresholds, one regression target supplies the entire vector.
            stride = layout["shape"][-1] if layout["ordered"] else 1
            lookup = np.full(int(np.prod(layout["shape"])) // stride, -1, dtype=np.int64)
            lookup[positions] = pools
            for unit, local in slots_by_binding[binding]:
                indices = lookup[arrays[local].values.ravel() // stride]
                unit_pools.extend(
                    (unit, pool) for pool in np.unique(indices[indices >= 0]).tolist()
                )
        arrays[index_variable] = ("regression_target_field", *dims), np.stack((rows, pools))
        conditional = dict(conditional)
        if "Intercept" in spec.priors:
            conditional["intercept_source"] = "user"
        if spec.parameter_residual_sd is not None:
            conditional["residual_sd_source"] = (
                "fixed" if isinstance(spec.parameter_residual_sd, Real) else "user"
            )
        records.append(
            dict(
                binding_id=binding,
                prior_role=role,
                indices=index_variable,
                unit_pools=tuple(unit_pools),
                conditional=conditional,
                noncentered=noncentered,
            )
        )
        bindings.append(
            _TargetBinding(
                binding,
                role,
                None if positions is None else readonly(positions),
                readonly(rows),
                readonly(pools),
                MappingProxyType(conditional),
                noncentered,
                tuple(unit_pools),
            )
        )
    return records, tuple(bindings)


def _align_people(constant, spec, *, cache):
    columns = (spec.id,) if isinstance(spec.id, str) else spec.id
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


def _person_design(
    spec,
    feature_columns,
    *,
    aligned_rows,
    reference_rows=None,
    group_columns=(),
    reference_levels=None,
    population_reference=(None, None),
):
    """Fit a person-level formula against prepared respondent rows."""
    return fit_design(
        spec,
        None,
        reference_rows=reference_rows,
        include_intercept=False,
        group_columns=group_columns,
        aligned_rows=aligned_rows,
        feature_columns=feature_columns,
        reference_levels=reference_levels,
        population_reference=population_reference,
    )


def _theta_design(constant, spec, feature_columns, *, aligned_rows=None):
    if spec.parameter_residual_sd is not None or spec.deviation_noncentered is not None:
        raise ValueError("Theta regression uses the existing population scale and parameterization")
    population = constant.attrs["population"]
    recipe = population["recipe"]
    reference = None
    if recipe["groups"]:
        reference = constant["person_group"].values == recipe["groups"].index(
            recipe["reference_group"]
        )
    design = _person_design(
        spec,
        feature_columns,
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
    target = dict(binding_id=-1, kind="theta", dims=["person", "trait"], ordered=False)
    defaults = [(population["specification"], "population_mean")] * pool_count
    return design, defaults, [_RegressionTarget(target, "theta", None, rows, pools, conditional)]


def _measurement_regression_design(constant, target, spec, selected, feature_columns):
    """Align target entities and fit one common design before constructing prior pools."""
    key = selected[0].layout["key"]
    items = _item_targets(constant, selected, key)
    columns = (spec.id,) if isinstance(spec.id, str) else spec.id
    if key == "thresholds":
        spec = _canonical_pairs(spec, items.entities)
    elif len(columns) != 1:
        raise ValueError("Statement/item regression requires one ID column")
    frame = pd.DataFrame(
        {
            column: pd.Series([entity[j] for entity in items.entities], dtype=object)
            for j, column in enumerate(columns)
        }
    )
    design = fit_design(spec, frame, feature_columns=feature_columns)
    for pool, rows in enumerate(items.pool_rows):
        _rank_check(design.X.values[sorted(rows)], f"{target!r}, pool {pool}")
    return _MeasurementRegressionDesign(spec, design, items.defaults, items.targets, items.labels)


def _resolve_regressions(constant, declarations, *, person_effects=False):
    """Check every formula's syntax, then resolve the effective target declarations."""
    features_by_formula = {}
    for target, spec in declarations:
        if person_effects and target == "theta":
            raise ValueError("Person measurement effects require a measurement target")
        if not isinstance(spec, Regression):
            raise TypeError("regressions values must be Regression declarations")
        if spec.formula not in features_by_formula:
            features_by_formula[spec.formula] = validate_formula(spec.formula)
    active, replaced = _active_updates(
        constant, declarations, regression=True, person_effects=person_effects
    )
    return [
        (target, spec, selected, features_by_formula[spec.formula])
        for target, spec, selected in active
    ], replaced


def _check_person_effect_designs(declarations, changed):
    """Check training formulas acting on the same free entry."""
    affected = {key[:2] for key in changed}
    designs = defaultdict(list)
    for declaration in declarations:
        if not declaration.person_effects:
            continue
        for _, target in declaration.targets:
            key = target.layout["binding_id"], target.role
            if key in affected:
                for position in target.positions:
                    designs[(*key, position)].append(declaration.index)
    by_index = {declaration.index: declaration.design for declaration in declarations}
    for indices in dict.fromkeys(map(tuple, designs.values())):
        matrices = [by_index[index].X.values for index in indices]
        labels = ", ".join(by_index[index].attrs["formula"] for index in indices)
        _rank_check(np.column_stack((np.ones(len(matrices[0])), *matrices)), labels)


def _person_effect_design(constant, spec, selected, features, aligned_rows, options, overrides):
    """Prepare one respondent encoder and the coefficient law for its target pools."""
    target = selected[0].layout["key"]
    population = constant.attrs["population"]["recipe"]
    design = _person_design(
        spec,
        features,
        aligned_rows=aligned_rows,
        group_columns=options.get("group_columns", ()),
        reference_levels=options.get("reference_levels"),
        population_reference=(population["group"], population["reference_group"]),
    )
    categorical = all(record["kind"] == "category" for record in design.attrs["feature_records"])
    if options.get("categorical") and not categorical:
        raise ValueError("DIF groups require categorical columns; cast numeric group labels")
    joint_prior = None
    reference, bounded = sqrt(10), False
    if categorical and (pairwise := options.get("pairwise")) is not None:
        if (
            spec.priors
            or overrides
            or spec.parameter_residual_sd is not None
            or spec.coefficient_noncentered
        ):
            raise ValueError("PairwiseL1 supplies the entire joint coefficient prior")
        design = pairwise_design(design)
        group_count = len(design.attrs["group_basis"])
        bounded = pairwise.get("cutoff") is not None
        reference = 1.5 if bounded else 3.0
        if bounded and target == "loading_magnitude":
            reference = 3.0 * sqrt(design.sizes["row"] / 800) * (2 / group_count)
        settings = {key: value for key, value in pairwise.items() if key != "strength_prior"}
        settings.setdefault("strength", reference)
        joint_prior = PairwiseL1.dist(group_count, **settings)
    items = _item_targets(
        constant,
        selected,
        target,
        person_effects=True,
        shared=options.get("shared", False),
        anchors=options.get("anchors", ()),
    )
    if items.defaults and options.get("learn_strength"):
        prior = options["strength_prior"]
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
            truncated_normalizer(group_count, upper, pairwise["cutoff"], pairwise["base_sd"])
        design.attrs["dif_strength"] = DifStrengthSpec(prior=prior, squared=squared, upper=upper)
    return _PersonEffectDesign(
        design, items.defaults, items.targets, items.labels, joint_prior, items.anchors
    )


class _OrdinaryPrior(NamedTuple):
    prior: TensorVariable
    shape: tuple[int, ...]
    strict: bool | None


@dataclass(frozen=True)
class _RegressionDeclaration:
    """A formula with frozen training inputs, its full pool law and current targets."""

    index: int
    binding_start: int
    target: str | tuple
    spec: Regression
    design: Dataset
    law: _CoefficientLaw
    labels: tuple
    targets: tuple[tuple[int, _RegressionTarget], ...]
    keys: frozenset
    person_effects: bool
    entry_ids: tuple[np.ndarray, ...] = ()

    @property
    def name(self):
        return f"r{self.index}"

    def pools(self):
        if self.target == "theta":
            # The population coefficient grid includes groups absent from a new sample.
            return np.arange(len(self.labels), dtype=np.int64)
        return np.unique(np.concatenate([target.pools.ravel() for _, target in self.targets]))


@dataclass(frozen=True)
class ParameterDeclarations:
    """Effective ordinary and conditional declarations for one frozen design."""

    ordinary: Mapping = dataclass_field(default_factory=lambda: MappingProxyType({}))
    regressions: tuple[_RegressionDeclaration, ...] = ()
    dif_anchors: tuple | None = None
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
                (index, target)
                for index, target in declaration.targets
                if (target.layout["binding_id"], target.role) in role_keys
            )
            if targets:
                regressions.append(replace(declaration, targets=targets, keys=retained))
        anchors = self.dif_anchors
        if person_effects and anchors is not None:
            anchors = tuple(anchor for anchor in anchors if anchor[:3] not in keys)
        return replace(self, regressions=tuple(regressions), dif_anchors=anchors)

    def for_people(self, layout, labels, predictors, effects, resized):
        """Rebind person-dependent declarations to replayed predictor rows."""
        ordinary = dict(self.ordinary)
        for binding, block, defaults in resized:
            role = block["prior_role"]
            override = ordinary.pop((binding, role), None)
            freeze_prior_shapes(
                layout, block, defaults if override is None else {role: override.prior}
            )
            if override is not None:
                ordinary[block["binding_id"], role] = replace(
                    override, shape=tuple(block["prior_shapes"][role])
                )

        regressions = []
        for declaration in self.regressions:
            theta = declaration.target == "theta"
            if theta or declaration.name in effects:
                design = declaration.design.drop_dims("row").assign(
                    row=np.arange(len(labels), dtype=np.int64),
                    X=(("row", "term"), predictors if theta else effects[declaration.name]),
                    key_0=("row", labels),
                )
                freeze_arrays(design)
                targets = declaration.targets
                if theta:
                    recipe = layout.attrs["population"]["recipe"]
                    rows, pools = theta_target_indices(
                        layout["person_group"].values,
                        layout.sizes["trait"],
                        by_group=recipe["regression_by_group"],
                    )
                    ((index, target),) = targets
                    targets = ((index, target._replace(rows=rows, pools=pools)),)
                declaration = replace(declaration, design=design, targets=targets)
            regressions.append(declaration)
        return replace(
            self,
            regressions=tuple(regressions),
            ordinary=MappingProxyType(ordinary),
            next_binding_id=layout.attrs["next_binding_id"],
        )


def declare_regressions(
    constant,
    snapshot,
    declarations,
    *,
    qualified_priors=None,
    theta_alignment=None,
    person_effects=False,
    dif_options=None,
):
    """Freeze the new training encoders and the native prior laws in their original pools."""
    active, replaced = _resolve_regressions(constant, declarations, person_effects=person_effects)
    qualified_priors = dict(qualified_priors or {})
    if dif_options:
        predictors = {name for _, _, _, features in active for name in features}
        reference_names = {
            name for options in dif_options.values() for name in options.get("reference_levels", {})
        }
        if unknown := reference_names - predictors:
            raise ValueError(f"Unknown DIF reference predictors: {sorted(unknown)!r}")

    snapshot = snapshot.without(replaced, person_effects=person_effects)
    index = snapshot.next_regression_id
    binding = max(snapshot.next_binding_id, constant.attrs["next_binding_id"])
    person_rows, new = {}, []
    anchor_records = list(snapshot.dif_anchors or ())
    for target, spec, selected, features in active:
        theta = target == "theta"
        options = (dif_options or {}).get((target, spec.formula.strip()), {})
        overrides = qualified_priors.pop(target, None)
        joint_prior, anchors = None, ()
        if theta:
            design, defaults, targets = _theta_design(
                constant, spec, features, aligned_rows=theta_alignment
            )
            labels = [("theta", "trait", -1)] * len(defaults)
        elif person_effects:
            effect = _person_effect_design(
                constant,
                spec,
                selected,
                features,
                _align_people(constant, spec, cache=person_rows),
                options,
                overrides,
            )
            design, defaults, targets = effect.design, effect.defaults, effect.targets
            labels, joint_prior, anchors = effect.labels, effect.joint_prior, effect.anchors
        else:
            spec, design, defaults, targets, labels = _measurement_regression_design(
                constant, target, spec, selected, features
            )
        law = _coefficient_law(
            spec,
            design,
            defaults,
            overrides,
            theta=theta,
            person_effects=person_effects,
            joint_prior=joint_prior,
            laplace=options.get("laplace", False)
            or (options.get("pairwise") is not None and joint_prior is None),
        )
        keys = frozenset(
            ((-1 if entry.layout is None else entry.layout["binding_id"]), entry.role)
            + ((spec.formula.strip(),) if person_effects else ())
            for entry in selected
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
                target,
                spec,
                design,
                law,
                tuple(labels),
                tuple(enumerate(targets)),
                keys,
                person_effects,
            )
        )
        index += 1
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
        dif_anchors=tuple(anchor_records) if anchor_records else snapshot.dif_anchors,
        next_regression_id=index,
        next_binding_id=binding,
    )


def _ordinary_layout(constant, snapshot):
    """Assign a single ordinary or conditional owner to each base prior role."""
    conditional = {
        key
        for declaration in snapshot.regressions
        if not declaration.person_effects
        for key in declaration.keys
    }
    for scope in parameter_scopes(constant):
        spec = scope["specification"]
        priors = dict(spec.priors)
        for block in scope["blocks"]:
            for role in block["prior_groups"]:
                key = block["binding_id"], role
                if key in conditional:
                    priors.pop(role, None)
                    block["prior_shapes"].pop(role, None)
                    _set_orientation(block, role, True)
                elif (override := snapshot.ordinary.get(key)) is not None:
                    priors[role] = override.prior
                    block["prior_shapes"][role] = list(override.shape)
                    _set_orientation(block, role, override.strict)
        if priors != spec.priors:
            check_asymptote_priors(scope["blocks"], priors)
            scope["specification"] = replace(spec, priors=priors)


def _set_orientation(block, role, strict):
    if role in {"location_positive", "location_negative"}:
        block["orientation_strict"][role.removeprefix("location_")] = strict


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
        designs = {declaration.name: declaration for declaration in declarations.regressions}
        theta_name = self.population.regression_name
        regressions = []
        predictors = readonly(predictors)
        variables = {"predictors": (("person", "theta_predictor"), predictors)}
        for plan in self.regressions:
            if plan.name == theta_name or plan.person_effects:
                declaration = designs[plan.name]
                targets = plan.targets
                if plan.name == theta_name:
                    ((index, target),) = declaration.targets
                    targets = (
                        replace(
                            targets[0],
                            row_index=readonly(target.rows),
                            pool_index=readonly(target.pools),
                        ),
                    )
                    variables = {
                        _target_variable(plan.name, index): (
                            ("regression_target_field", "person", "trait"),
                            np.stack((targets[0].row_index, targets[0].pool_index)),
                        )
                    }
                design = declaration.design.assign_attrs(plan.design.attrs)
                plan = replace(plan, design=design, targets=targets)
            regressions.append(plan)
        population = replace(self.population, person_group=readonly(groups), predictors=predictors)
        return replace(self, population=population, regressions=tuple(regressions)), variables

    @property
    def theta_regression(self) -> PreparedRegression | None:
        name = self.population.regression_name
        return next((plan for plan in self.regressions if plan.name == name), None)


def _prepared_regression(name, design, blocks, positions, standardized, targets):
    metadata = design.attrs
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
        priors=blocks[0].priors,
        dif_strength=metadata.get("dif_strength"),
        coefficient_positions=positions,
        coefficient_entries=readonly(blocks[0].entry_index.ravel()[positions]),
        targets=targets,
        standardized_coefficients=standardized,
    )


def compile_parameters(
    constant: LayoutBuilder, snapshot: ParameterDeclarations, invariants: Mapping
) -> tuple[CompiledParameters, dict[str, Dataset], ParameterDeclarations]:
    """Build all parameter entries and relationships from the effective declarations."""
    constant.attrs["marginal_correlation"] = snapshot.marginal_correlation
    _ordinary_layout(constant, snapshot)
    if any(declaration.target == "theta" for declaration in snapshot.regressions):
        del constant.variables["predictors"]
        del constant.variables["theta_predictor"]
        del constant.sizes["theta_predictor"]

    slots_by_binding = defaultdict(list)
    for measurement in constant.attrs["measurements"]:
        for slot in measurement["slots"]:
            slots_by_binding[slot["binding_id"]].append(
                (measurement["unit_index"], slot["positions"])
            )

    regressions, entries, regression_priors, entry_ids = [], [], {}, {}
    offset = constant.attrs["population"]["parameter_set_index"] + 1
    for declaration in snapshot.regressions:
        constant.attrs["next_binding_id"] = declaration.binding_start
        name = declaration.name
        pools = declaration.pools()
        layouts, positions, pool_labels, standardized, design = _coefficient_layout(
            constant, name, declaration, pools
        )
        regression_priors.update(
            (layout["binding_id"], design.attrs["resolved_priors"]) for layout in layouts
        )
        targets = declaration.targets
        if len(pools) != len(declaration.labels):
            remap = np.full(len(declaration.labels), -1, dtype=np.int64)
            remap[pools] = np.arange(len(pools))
            targets = tuple(
                (index, target._replace(pools=remap[target.pools])) for index, target in targets
            )
        for index, labels in enumerate(declaration.entry_ids):
            entry_ids[declaration.binding_start + index] = (
                labels if declaration.target == "theta" else labels[pools].ravel()
            )
        records, target_bindings = _store_targets(
            constant, name, targets, declaration.spec, slots_by_binding
        )
        constant.attrs["regression_scopes"].append(
            dict(
                name=name,
                target=declaration.target,
                person_effects=declaration.person_effects,
                regression_index=declaration.index,
                parameter_set_index=offset + declaration.index,
                path=f"covariates/{name}",
                blocks=layouts,
                coefficient_positions=f"{name}_coefficient_positions",
                targets=records,
            )
        )
        entries.append(
            RegressionEntries(
                declaration.index,
                layouts[0]["binding_id"],
                layouts[1]["binding_id"] if len(layouts) == 2 else None,
                positions,
                design.term.values,
                pool_labels,
                tuple(target.unit_pools for target in target_bindings),
            )
        )
        regressions.append((name, design, layouts, positions, standardized, target_bindings))
    constant.attrs["next_binding_id"] = max(
        constant.attrs["next_binding_id"], snapshot.next_binding_id
    )
    constant.attrs["next_regression_id"] = snapshot.next_regression_id
    if snapshot.dif_anchors is not None:
        constant.attrs["dif_anchors"] = list(snapshot.dif_anchors)
    if any(d.target == "theta" and not d.entry_ids for d in snapshot.regressions):
        check_population_directions(constant)
    catalogue = finalize_parameters(constant, entry_ids, invariants, entries, regression_priors)
    blocks = {
        block.binding_id: block for group in catalogue.blocks_by_scope.values() for block in group
    }
    plans = tuple(
        _prepared_regression(
            name,
            design,
            tuple(blocks[layout["binding_id"]] for layout in layouts),
            positions,
            standardized,
            tuple(target.resolve(blocks) for target in targets),
        )
        for name, design, layouts, positions, standardized, targets in regressions
    )
    scope = constant.attrs["population"]
    recipe = scope["recipe"]
    theta = next((plan for plan in plans if plan.name == recipe["regression"]), None)
    population = PopulationLayout(
        specification=scope["specification"],
        blocks=catalogue.blocks_by_scope[scope["name"]],
        recipe=MappingProxyType(dict(recipe, groups=list(recipe["groups"]))),
        theta_parameterization=scope["theta_parameterization"],
        person_group=readonly(constant["person_group"].values),
        predictors=readonly(
            constant["predictors"].values if theta is None else theta.design.X.values
        ),
        centered_index=readonly(constant["centered_index"].values),
        noncentered_index=readonly(constant["noncentered_index"].values),
    )
    by_term = defaultdict(dict)
    for _, role, formula, labels in snapshot.dif_anchors or ():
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
        "/constant_data": constant.build(),
    }
    published = []
    for declaration in snapshot.regressions:
        if not declaration.entry_ids:
            start = declaration.binding_start
            coefficients = entry_ids[start]
            if declaration.target != "theta":
                coefficients = coefficients.reshape(declaration.law.roles.shape)
            ids = (coefficients,)
            if declaration.law.residual_roles is not None:
                ids += (entry_ids[start + 1],)
            for labels in ids:
                labels.flags.writeable = False
            declaration = replace(declaration, entry_ids=ids)
        published.append(declaration)
    return compiled, groups, replace(snapshot, regressions=tuple(published))


def _require_mutable(state):
    if any(group in state for group in ("posterior", "fixed_parameters", "estimates")):
        raise ValueError("Update priors and regressions before estimation or fixing parameters")


def prepare_regressions(
    prepared: PreparedInputs,
    regressions: Sequence[tuple[str | tuple[str, str], Regression]] | None = None,
    *,
    marginal_correlation: bool | None = None,
    qualified_priors: Mapping | None = None,
    person_effects: bool = False,
    dif_options: Mapping | None = None,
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
    if declarations:
        _require_mutable(prepared.data)
    elif any(group in prepared.data for group in ("posterior", "fixed_parameters", "estimates")):
        raise ValueError("marginal_correlation is fixed after estimation or fixing parameters")
    source = prepared._parameter_source
    frozen, snapshot = source.design, source.declarations
    if declarations:
        snapshot = declare_regressions(
            frozen.layout,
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
    active, replaced = _active_updates(
        frozen.layout,
        [
            (tuple(selector.split(".")) if isinstance(selector, str) else (), prior)
            for selector, prior in priors.items()
        ],
    )
    ordinary = dict(snapshot.ordinary)
    for _, prior, selected in active:
        for selection in selected:
            role, block = selection.role, dict(selection.layout)
            if block["orientation_strict"] is not None:
                block["orientation_strict"] = dict(block["orientation_strict"])
            freeze_prior_shapes(frozen.layout, block, {role: prior}, only_roles={role})
            strict = (block["orientation_strict"] or {}).get(role.removeprefix("location_"))
            ordinary[block["binding_id"], role] = _OrdinaryPrior(
                prior, tuple(block["prior_shapes"][role]), strict
            )
    return prepared._compile(
        replace(snapshot.without(replaced), ordinary=MappingProxyType(ordinary))
    )
