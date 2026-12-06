"""Typed handoffs for the local design before parameter compilation."""

from dataclasses import dataclass, field, replace
from typing import Literal, TypedDict

import xarray as xr

from pyfcirt.data.arrays import LayoutBuilder
from pyfcirt.models.specification import MeasurementSpec, PopulationSpec


class UnitScaleMetadata(TypedDict):
    kind: str
    higher_prefers: str | None
    categories: list[str | int]
    labels: list[str] | None


class UnitMetadata(TypedDict):
    channel: Literal["fc", "items"]
    unit_index: int
    response_format: str | None
    size: int
    input_format: str | None
    scale: UnitScaleMetadata
    likelihood_kind: str


class StatementFeatureMetadata(TypedDict):
    name: str | int
    variable: str


@dataclass(slots=True)
class BlockDraft:
    """Local parameter constraints and references to labelled arrays."""

    binding_id: int
    key: str
    kind: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    prior_role: str | None
    free_flat: str
    fixed_flat: str
    fixed: str
    fixed_source: str
    component: str
    domain: str
    fixed_for_scoring: bool
    summary_default: bool
    ordered: bool
    regression: bool
    orientation: str | None = None
    orientation_strict: dict[str, bool] = field(default_factory=dict)
    prior_role_index: str | None = None
    prior_groups: dict[str, range | tuple[int, ...]] = field(default_factory=dict)
    prior_shapes: dict[str, list[int]] = field(default_factory=dict)
    bounds: tuple[int, float] | None = None
    person_link: str | None = None
    shared: bool = False
    joint_per_pool: bool = False
    noncentered: bool = False
    centered_roles: tuple[str, ...] = ()
    scale_kind: str | None = None
    scale_power: float = 1.0

    def copy(self) -> "BlockDraft":
        """Detach the maps that can change during prior resolution."""
        return replace(
            self,
            prior_shapes=dict(self.prior_shapes),
            orientation_strict=dict(self.orientation_strict),
        )


@dataclass(slots=True)
class SlotDraft:
    key: str
    binding_id: int
    positions: str
    axis: str | None


@dataclass(slots=True, kw_only=True)
class OwnerDraft:
    name: str
    channel: Literal["fc", "items"]
    specification: MeasurementSpec
    units: tuple[int, ...]
    parameter_set_index: int = -1
    blocks: list[BlockDraft] = field(default_factory=list)
    statement_indices: str = ""
    item_indices: str | None = None
    component: str | None = None
    overlap_roles: tuple[str, ...] = ()


@dataclass(slots=True, kw_only=True)
class MeasurementDraft:
    name: str
    unit_index: int
    specification: MeasurementSpec
    owner: str = ""
    parameter_set_index: int = -1
    blocks: list[BlockDraft] = field(default_factory=list)
    slots: list[SlotDraft] = field(default_factory=list)
    pair_indices: str | None = None
    category_dim: str | None = None


@dataclass(slots=True, kw_only=True)
class PopulationDraft:
    specification: PopulationSpec
    recipe: dict
    theta_parameterization: str
    name: str = "population"
    parameter_set_index: int = -1
    blocks: list[BlockDraft] = field(default_factory=list)


@dataclass(slots=True)
class RegressionDraft:
    name: str
    parameter_set_index: int
    blocks: list[BlockDraft]
    person_effects: bool


@dataclass(slots=True)
class DesignDraft:
    """Base design and compilation state, separate from labelled arrays."""

    arrays: LayoutBuilder | xr.Dataset
    owners: tuple[OwnerDraft, ...]
    measurements: tuple[MeasurementDraft, ...]
    population: PopulationDraft
    units: tuple[UnitMetadata, ...]
    statement_features: list[StatementFeatureMetadata] | None
    next_binding_id: int = 0
    regressions: list[RegressionDraft] = field(default_factory=list)

    @property
    def scopes(self):
        return (*self.owners, *self.measurements, self.population, *self.regressions)

    def allocate_binding(self) -> int:
        binding = self.next_binding_id
        self.next_binding_id += 1
        return binding

    def build_arrays(self) -> xr.Dataset:
        attrs = {"units": list(self.units)}
        if self.statement_features is not None:
            attrs["statement_features"] = self.statement_features
        return self.arrays.build(attrs=attrs)

    def fork(self, arrays: LayoutBuilder | xr.Dataset) -> "DesignDraft":
        """Detach a candidate from the frozen design before changing constraints."""
        return DesignDraft(
            arrays,
            tuple(
                replace(owner, blocks=[block.copy() for block in owner.blocks])
                for owner in self.owners
            ),
            tuple(
                replace(
                    measurement,
                    blocks=[block.copy() for block in measurement.blocks],
                    slots=[replace(slot) for slot in measurement.slots],
                )
                for measurement in self.measurements
            ),
            replace(
                self.population,
                blocks=[block.copy() for block in self.population.blocks],
                recipe=dict(self.population.recipe),
            ),
            self.units,
            self.statement_features,
            self.next_binding_id,
        )
