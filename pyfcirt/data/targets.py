"""Concrete free-role selectors, active fitted declarations and ordinary prior overrides."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from pyfcirt.covariates.specification import measurement_level
from pyfcirt.data.constraints import (
    ORIENTATION_ROLES,
    MeasurementScope,
    Structure,
    check_asymptote_priors,
    freeze_prior_shapes,
)
from pyfcirt.data.design import readonly

if TYPE_CHECKING:
    from pytensor.tensor.variable import TensorVariable
    from xarray import Dataset

    from pyfcirt.covariates.priors import CoefficientLaw


class TargetCatalogue:
    """Free roles and exclusions indexed once in frozen measurement order."""

    def __init__(self, structure: Structure):
        self.slots = defaultdict(list)
        self.roles = {"theta": {(-1, "theta"): (None, None)}}
        self.problems = {}
        for block in structure.population.blocks:
            if block.key in {"population_mean", "population_sd", "trait_correlation"}:
                self.roles["population", block.key] = {
                    (block.binding_id, role): (structure.population, block)
                    for role in block.prior_groups
                }
        families = defaultdict(dict)
        for scope in (*structure.owners, *structure.measurements):
            if isinstance(scope, MeasurementScope):
                for slot in scope.slots:
                    self.slots[slot.binding_id].append((scope.unit_index, slot.positions))
            channel, family = scope.specification.channel, type(scope.specification).__name__
            for block in scope.blocks:
                axis = measurement_level(channel, block.key) if block.dims else "measurement"
                roles = block.prior_groups.keys()
                selectors = {block.key: roles}
                if block.orientation is not None:
                    selectors.update((side, roles & {side}) for side in ORIENTATION_ROLES.values())
                excluded = {}
                if block.shared and roles:
                    reason = "1PL common loading does not support item-specific regressions"
                    excluded = dict.fromkeys(("regression", "dif"), (ValueError, reason))
                elif block.ordered and roles and block.free_flat.size != np.prod(block.shape):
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

        self.roles = MappingProxyType(
            {key: MappingProxyType(roles) for key, roles in self.roles.items()}
        )
        self.slots = MappingProxyType({key: tuple(uses) for key, uses in self.slots.items()})
        self.problems = MappingProxyType(self.problems)
        self.rows = tuple(self.rows)


def available_covariate_targets(state: SpecState, *, level, kind):
    """List the selector and predictor table for each eligible prepared target."""
    if level not in (None, "person", "statement", "pair", "item", "measurement"):
        raise ValueError("level must be person, statement, pair, item, measurement or None")
    if kind not in (None, "regression", "dif"):
        raise ValueError("kind must be regression, dif or None")
    rows = state.catalogue.rows
    return pd.DataFrame(
        [row for row in rows if level in (None, row[2]) and kind in (None, row[3])],
        columns=["target", "model", "level", "kind", "predictor_level"],
    )


def active_updates(catalogue, declarations, *, usage="prior"):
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


@dataclass(frozen=True, slots=True)
class FittedBinding:
    """A fitted role in original pool coordinates, independent of the candidate blocks."""

    binding_id: int
    role: str
    positions: np.ndarray | None
    rows: np.ndarray
    pools: np.ndarray
    conditional: Mapping
    noncentered: bool
    unit_pools: tuple[tuple[int, int], ...] = ()
    traits: np.ndarray | None = None


class _OrdinaryPrior(NamedTuple):
    prior: TensorVariable
    shape: tuple[int, ...]
    strict: bool | None


@dataclass(frozen=True)
class FittedRegression:
    """Fitted encoder and full pool law with compact bindings into the surviving grid.

    original_pools maps compact pools to the original labels, priors and sparse IDs.
    The theta grid always includes training groups absent from the replay cohort.
    """

    index: int
    binding_start: int
    theta: bool
    design: Dataset
    law: CoefficientLaw
    labels: tuple[tuple[str, str], ...]
    original_pools: np.ndarray
    targets: tuple[FittedBinding, ...]
    keys: frozenset[tuple]
    person_effects: bool
    entry_ids: tuple[np.ndarray, ...] = ()

    @property
    def name(self):
        return f"r{self.index}"

    def pool_labels(self):
        """Report a trait only when all surviving members of the pool agree."""
        traits = {}
        for target in self.targets:
            if target.traits is not None:
                for pool, trait in zip(target.pools, target.traits, strict=True):
                    if traits.setdefault(pool, trait) != trait:
                        traits[pool] = -1
        for pool, original in enumerate(self.original_pools):
            yield (*self.labels[original], traits.get(pool, -1))


@dataclass(frozen=True)
class SpecState:
    """Effective ordinary and conditional declarations for one frozen design."""

    catalogue: TargetCatalogue
    ordinary: Mapping = field(default_factory=lambda: MappingProxyType({}))
    regressions: tuple[FittedRegression, ...] = ()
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
        ordinary = self.ordinary
        if not person_effects and keys & ordinary.keys():
            ordinary = MappingProxyType(
                {key: prior for key, prior in ordinary.items() if key not in keys}
            )
        return replace(self, ordinary=ordinary, regressions=tuple(regressions), dif_anchors=anchors)


def apply_prior_overrides(structure: Structure, snapshot: SpecState) -> Structure:
    """Bind effective priors without mutating the structural defaults."""
    conditional = set().union(*(d.keys for d in snapshot.regressions if not d.person_effects))
    if not conditional and not snapshot.ordinary:
        return structure

    def apply(scope):
        spec = scope.specification
        priors = dict(spec.priors)
        blocks = []
        for block in scope.blocks:
            shapes, orientation = dict(block.prior_shapes), dict(block.orientation_strict)
            for role in block.prior_groups:
                key = block.binding_id, role
                if key in conditional:
                    priors.pop(role, None)
                    shapes.pop(role, None)
                    strict = True
                elif (override := snapshot.ordinary.get(key)) is not None:
                    priors[role] = override.prior
                    shapes[role] = override.shape
                    strict = override.strict
                else:
                    continue
                if role in {"location_positive", "location_negative"}:
                    orientation[role.removeprefix("location_")] = strict
            if shapes != block.prior_shapes or orientation != block.orientation_strict:
                block = replace(
                    block,
                    prior_shapes=MappingProxyType(shapes),
                    orientation_strict=MappingProxyType(orientation),
                )
            blocks.append(block)
        if priors != spec.priors:
            check_asymptote_priors(blocks, priors)
            spec = replace(spec, priors=priors)
        return replace(scope, specification=spec, blocks=tuple(blocks))

    return Structure(
        tuple(map(apply, structure.owners)),
        tuple(map(apply, structure.measurements)),
        apply(structure.population),
    )


def declare_priors(snapshot: SpecState, priors) -> SpecState:
    if not isinstance(priors, Mapping) or not priors:
        raise TypeError("priors must be a nonempty selector-to-native-prior mapping")
    declarations = [
        (tuple(key.split(".")) if isinstance(key, str) else (), prior)
        for key, prior in priors.items()
    ]
    active, replaced = active_updates(snapshot.catalogue, declarations)
    snapshot = snapshot.without(replaced)
    ordinary = dict(snapshot.ordinary)
    for _, prior, selected in active:
        for (_, role), (_, layout) in selected.items():
            block = freeze_prior_shapes(layout, {role: prior}, only_roles={role})
            strict = (block.orientation_strict or {}).get(role.removeprefix("location_"))
            ordinary[block.binding_id, role] = _OrdinaryPrior(
                prior, tuple(block.prior_shapes[role]), strict
            )
    return replace(snapshot, ordinary=MappingProxyType(ordinary))


def resize_priors(structure: Structure, state: SpecState) -> tuple[Structure, SpecState]:
    """Check the effective prior against each resized person effect."""
    ordinary = dict(state.ordinary)
    measurements = []
    for scope in structure.measurements:
        blocks = []
        for block in scope.blocks:
            if block.dims == ("person",):
                key = block.binding_id, block.prior_role
                override = ordinary.get(key)
                if override is None:
                    block = freeze_prior_shapes(block, scope.specification.priors)
                else:
                    checked = freeze_prior_shapes(block, {block.prior_role: override.prior})
                    ordinary[key] = override._replace(shape=checked.prior_shapes[block.prior_role])
            blocks.append(block)
        measurements.append(replace(scope, blocks=tuple(blocks)))
    structure = replace(structure, measurements=tuple(measurements))
    return structure, replace(
        state, ordinary=MappingProxyType(ordinary), catalogue=TargetCatalogue(structure)
    )
