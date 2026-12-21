"""Prepare validated runtime inputs for construction, scoring and generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from pandas.api.typing import NAType

from pyfcirt.common.validation import identifiers
from pyfcirt.covariates.specification import (
    DifDeclaration,
    DifTarget,
    Regression,
    regression_declarations,
)
from pyfcirt.data import projection, validation
from pyfcirt.data.constraints import pair_catalog, rebuild_person_blocks, resolve_structure
from pyfcirt.data.design import (
    Cohort,
    MeasurementDesign,
    fit_groups,
    freeze_arrays,
    indexed_units,
    normalize_design,
    prepare_design,
    readonly,
)
from pyfcirt.data.encoding import (
    ObservationPlan,
    PreparedBatch,
    bind_batches,
    encode_observations,
    index_response_rows,
    response_category_count,
    warn_unobserved_statements,
)
from pyfcirt.data.inputs import FCInput, ItemInput, ResponseTable
from pyfcirt.data.parameters import ParameterPlan, compile_parameters, rebind_cohort
from pyfcirt.data.regressions import (
    SpecState,
    TargetCatalogue,
    declare_priors,
    declare_regressions,
    rebind_predictors,
    replay_predictors,
    resize_priors,
)
from pyfcirt.data.responses import normalize_channel, normalize_new_channels
from pyfcirt.models.population import PopulationFactory
from pyfcirt.models.priors import PriorPreparation
from pyfcirt.models.specification import PopulationSpec


@dataclass(frozen=True)
class IncomingEvidence:
    """History bound to the incoming prior independently of the new response batch."""

    fit_id: str
    people: frozenset[str]
    batches: frozenset[str]


@dataclass(frozen=True)
class Calibration:
    """Fixed final parameters and the provenance of their conditioning law."""

    fixed_parameters: xr.Dataset
    uncertainty: str | None = None
    point_source: str | None = None
    incoming: IncomingEvidence | None = None
    requires_transforms: bool = False


@dataclass(frozen=True)
class PreparedData:
    """Frozen measurement, respondent, parameter and response components."""

    design: MeasurementDesign
    cohort: Cohort
    parameters: ParameterPlan
    observations: ObservationPlan
    calibration: Calibration | None = None
    intervention_values: Mapping[str, np.ndarray] = field(init=False, repr=False, compare=False)

    @property
    def fixed_parameters(self) -> xr.Dataset | None:
        return None if self.calibration is None else self.calibration.fixed_parameters

    def __post_init__(self):
        """Check shared population constraints before publishing a fixed candidate."""
        fixed = self.fixed_parameters
        values = {}
        if fixed is not None:
            freeze_arrays(fixed)
            values = {name: value.values for name, value in fixed.data_vars.items()}
        if "covariance" in values:
            template = self.parameters.layouts
            values.update(
                PopulationFactory.fixed_covariance_values(
                    values["covariance"],
                    shared_correlation="population_group" not in template["trait_correlation"].dims,
                    sd_shape=template["population_sd"].shape,
                )
            )
        frozen = MappingProxyType({name: readonly(value) for name, value in values.items()})
        object.__setattr__(self, "intervention_values", frozen)

    @classmethod
    def from_inputs(
        cls,
        data: FCInput | ItemInput | tuple[FCInput | ItemInput, ...],
        *,
        population: PopulationSpec | None = None,
        person_data: pd.DataFrame | None = None,
        regressions: str | Mapping | None = None,
        statement_data: pd.DataFrame | None = None,
        item_data: pd.DataFrame | None = None,
        pair_data: pd.DataFrame | None = None,
        id_columns: Mapping | None = None,
        regression_options: Mapping | None = None,
        purpose: Literal["observed", "generate"] = "observed",
        theta_parameterization: Literal["centered", "noncentered", "conditional"] = "centered",
        centered_traits: tuple | list | None = None,
        fixed_parameters: xr.Dataset | None = None,
    ) -> PreparedData:
        """Prepare declarations, coordinates and optional regressions before graph creation.

        Data preparation resolves response encoding and identification; the
        covariate modules fit formulas using those coordinates. No probability
        graph or posterior is created. Fixed values are checked against the
        complete layout after regressions have introduced their parameter nodes.
        """
        if purpose not in {"observed", "generate"}:
            raise ValueError("purpose must be observed or generate")
        if theta_parameterization not in {"centered", "noncentered", "conditional"}:
            raise ValueError("theta_parameterization must be centered, noncentered or conditional")
        if centered_traits is not None and theta_parameterization != "conditional":
            raise ValueError("centered_traits requires theta_parameterization='conditional'")
        if isinstance(centered_traits, (str, bytes)):
            raise TypeError("centered_traits must be a sequence of trait IDs")
        if regressions is None and any(
            value is not None
            for value in (statement_data, item_data, pair_data, id_columns, regression_options)
        ):
            raise ValueError("Regression tables and options require regressions")
        sources = data if isinstance(data, tuple) else (data,)
        if not sources or any(not isinstance(source, (FCInput, ItemInput)) for source in sources):
            raise TypeError("data must contain FCInput or ItemInput declarations")
        if len({type(source) for source in sources}) != len(sources):
            raise ValueError("Declare at most one FC channel and one item channel")
        if population is not None and not isinstance(population, PopulationSpec):
            raise TypeError("population must be a PopulationSpec")
        declarations = None
        population_data = person_data
        person_id = "person_id"
        if regressions is not None:
            declarations, qualified_priors = regression_declarations(
                regressions,
                person_data=person_data if isinstance(regressions, str) else None,
                statement_data=statement_data,
                item_data=item_data,
                pair_data=pair_data,
                id_columns=id_columns,
                options=regression_options,
            )
            if isinstance(regressions, str) and person_data is not None and id_columns:
                # Population grouping uses the canonical person ID, formula tables retain theirs.
                person_id = id_columns.get("person", "person_id")
                if isinstance(person_id, tuple):
                    if len(person_id) != 1:
                        raise ValueError("Population person ID requires one column")
                    (person_id,) = person_id
                population_data = person_data.rename(columns={person_id: "person_id"})
        with PriorPreparation():
            designs = tuple(normalize_design(source) for source in sources)
            channels = tuple(
                normalize_channel(source, purpose=purpose, design=design)
                for source, design in zip(sources, designs, strict=True)
            )
            people = tuple(
                dict.fromkeys(person for channel in channels for person in channel.people)
            )
            identifiers(people, "person_id across channels")
            domain, groups, person_alignment = fit_groups(
                population_data,
                people,
                population or PopulationSpec(),
                theta_parameterization=theta_parameterization,
            )
            units = indexed_units(designs)
            design = prepare_design(
                designs, units, domain, pair_catalog(units), centered_traits=centered_traits
            )
            cohort = Cohort(
                np.asarray(people, dtype=object), tuple(map(projection.person_key, people)), groups
            )
            structure = resolve_structure(design, len(people))
            snapshot = SpecState(
                TargetCatalogue(structure),
                next_binding_id=sum(len(scope.blocks) for scope in structure.scopes),
            )
            if declarations:
                theta = next(
                    (spec for target, spec in reversed(declarations) if target == "theta"), None
                )
                # Renaming an ID for population grouping preserves source row positions.
                same_person_table = (
                    theta is not None
                    and theta.data is person_data
                    and theta.id in (person_id, (person_id,))
                )
                snapshot = declare_regressions(
                    design,
                    cohort,
                    snapshot,
                    declarations,
                    qualified_priors=qualified_priors,
                    theta_alignment=person_alignment if same_person_table else None,
                )
            parameters = compile_parameters(design, structure, cohort, snapshot)
        rows = index_response_rows(cohort.people, design.units_by_channel, channels)
        prepared = with_observations(design, cohort, parameters, rows, purpose=purpose)
        if fixed_parameters is not None:
            fixed = validation.calibration_values(prepared, fixed_parameters)
            prepared = replace(prepared, calibration=Calibration(fixed))
        elif purpose == "observed":
            warn_unobserved_statements(design, prepared.observations.batches)
        return prepared

    @cached_property
    def coords(self) -> Mapping[str, np.ndarray]:
        return MappingProxyType(projection.graph_coords(self))

    @cached_property
    def observed_data(self) -> xr.Dataset:
        return self.observations.observed_data.copy(deep=False)

    @cached_property
    def _measurement_catalog(self):
        return projection.measurement_catalog(self.design)

    @cached_property
    def _categories(self):
        return projection.category_catalog(self.design)

    design_dataset = cached_property(projection.design_dataset)
    output_coords = cached_property(projection.output_coords)
    result_metadata = cached_property(projection.result_metadata)
    calibration_identity = cached_property(projection.calibration_identity)
    scoring_batch_identity = cached_property(projection.scoring_batch_identity)

    def annotate_coordinates(
        self,
        dataset: xr.Dataset,
        *,
        positions: Mapping[str, np.ndarray] | None = None,
        require: bool = False,
    ) -> xr.Dataset:
        return projection.annotate_coordinates(
            self.output_coords, dataset, positions=positions, require=require
        )

    @cached_property
    def observed_person_keys(self) -> frozenset[str]:
        if self.observations.purpose != "observed":
            return frozenset()
        return frozenset(
            self.cohort.person_keys[i] for i in np.unique(self.observations.index.person)
        )

    @cached_property
    def batches(self) -> tuple[PreparedBatch, ...]:
        return bind_batches(self.observations, self.parameters)

    @cached_property
    def batches_by_unit(self) -> tuple[tuple[PreparedBatch, ...], ...]:
        """Group the existing batches in measurement and observation order."""
        by_unit = [[] for _ in self.design.units]
        for batch in self.batches:
            by_unit[batch.unit_index].append(batch)
        return tuple(map(tuple, by_unit))

    @cached_property
    def measurement_overview(
        self,
    ) -> tuple[
        tuple[int, str | None, float | None, int | tuple[int, ...] | NAType, int | NAType], ...
    ]:
        """Return unit size, declared link and both support counts in unit order."""
        rows = []
        for unit, measurement, batches in zip(
            self.design.units, self.parameters.measurements, self.batches_by_unit, strict=True
        ):
            spec = measurement.specification
            declared = response_category_count(unit)
            nominal = 2 if spec.comparison_based and unit.response_format else declared
            actual = sorted({len(batch.events.labels) for batch in batches})
            if declared is None or not actual:
                categories = nominal
            else:
                categories = actual[0] if len(actual) == 1 else tuple(actual)
            link = getattr(spec, "link", spec.response_link)
            multiplier = spec.link_multipliers.get(link)
            if link in {"probit", "logit"} and len(unit.scale.categories) > 2:
                link = f"ordered_{link}"
            rows.append((unit.size, link, multiplier, categories or pd.NA, declared or pd.NA))
        return tuple(rows)

    @cached_property
    def has_composite_rank(self) -> bool:
        """Whether any declared unit encodes a ranking task with pairwise likelihoods."""
        return any(
            measurement.specification.comparison_based
            and unit.response_format in {"rank", "pick", "mole"}
            and unit.size > 2
            for unit, measurement in zip(
                self.design.units, self.parameters.measurements, strict=True
            )
        )

    def parameter_unit_table(self, units=None) -> pd.DataFrame:
        """Project distinct entry memberships for the requested unit positions."""
        uses = self.parameters.uses[["kind", "entry_index", "unit_index"]]
        if units is not None:
            uses = uses.isel(parameter_use=np.flatnonzero(np.isin(uses.unit_index.values, units)))
        return uses.to_dataframe().drop_duplicates().set_index(["kind", "entry_index"])


def _compile_candidate(prepared: PreparedData, state: SpecState) -> PreparedData:
    plan = compile_parameters(
        prepared.design,
        prepared.parameters.structure,
        prepared.cohort,
        state,
        prev_plan=prepared.parameters,
    )
    return replace(prepared, parameters=plan)


def _require_mutable(prepared: PreparedData, *, marginal=False):
    if prepared.calibration is not None:
        if marginal:
            raise ValueError("marginal_correlation is fixed after estimation or fixing parameters")
        raise ValueError("Update priors and regressions before estimation or fixing parameters")


def prepare_regressions(
    prepared: PreparedData,
    regressions: Sequence[tuple[str | tuple[str, str], Regression]] | None = None,
    *,
    marginal_correlation: bool | None = None,
    qualified_priors: Mapping | None = None,
    person_effects: bool = False,
    dif_options: Mapping[tuple[DifTarget, str], DifDeclaration] | None = None,
) -> PreparedData:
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
        marginal_correlation is not None
        and marginal_correlation != prepared.parameters.marginal_correlation
    )
    if not declarations and not changed:
        return prepared
    _require_mutable(prepared, marginal=not declarations)
    snapshot = prepared.parameters.spec_state
    if declarations:
        snapshot = declare_regressions(
            prepared.design,
            prepared.cohort,
            snapshot,
            declarations,
            qualified_priors=qualified_priors,
            person_effects=person_effects,
            dif_options=dif_options,
        )
    if changed:
        snapshot = replace(snapshot, marginal_correlation=marginal_correlation)
        if not declarations:
            return replace(prepared, parameters=replace(prepared.parameters, spec_state=snapshot))
    return _compile_candidate(prepared, snapshot)


def prepare_priors(prepared: PreparedData, priors: Mapping) -> PreparedData:
    """Validate ordinary replacements before publishing a complete candidate."""
    _require_mutable(prepared)
    return _compile_candidate(prepared, declare_priors(prepared.parameters.spec_state, priors))


def _scheduled_person_inputs(reference, people, schedule):
    """Validate and copy saved encodings in their frozen respondent order."""
    recipe = reference.design.population.recipe(reference.parameters.population.regression_name)
    person_effects = reference.parameters.person_effect_regressions
    theta = reference.parameters.theta_regression
    if schedule.attrs.get("population_recipe") != recipe:
        raise ValueError("The generation schedule must use the frozen population recipe")
    if tuple(schedule.person.values) != tuple(people):
        raise ValueError("Schedule person order must match the new response people")
    predictors, groups = schedule.predictors, schedule.person_group
    if (
        predictors.dims != ("person", "theta_predictor")
        or not np.array_equal(predictors.theta_predictor, reference.coords["theta_predictor"])
        or groups.dims != ("person",)
        or not np.issubdtype(groups.dtype, np.integer)
        or not np.issubdtype(predictors.dtype, np.number)
        or not np.isrealobj(predictors.values)
        or not np.isfinite(predictors.values).all()
        or np.any(
            (groups.values < 0) | (groups.values >= len(reference.coords["population_group"]))
        )
    ):
        raise ValueError("The generation schedule has invalid frozen population arrays")
    if (theta is not None or person_effects or "calibration_identity" in schedule.attrs) and (
        schedule.attrs.get("calibration_identity") != reference.calibration_identity
    ):
        raise ValueError("The generation schedule uses a different frozen design")
    effects = {}
    for plan in person_effects:
        name = f"{plan.name}_person_predictors"
        values = schedule.get(name)
        term = f"{plan.name}_term"
        if (
            values is None
            or values.dims != ("person", term)
            or not np.array_equal(values[term], plan.design.term)
            or values.dtype.kind != "f"
            or not np.isfinite(values.values).all()
        ):
            raise ValueError("The generation schedule has invalid frozen measurement predictors")
        effects[plan.name] = values.values.copy()
    if theta is not None:
        effects[theta.name] = predictors.values.copy()
    return groups.values.copy(), effects


def replay_cohort(
    reference: PreparedData, people, *, person_data=None, administration=None
) -> tuple[Cohort, ParameterPlan]:
    """Bind new people to the same calibration, rebuilding only resized measurement effects."""
    plan = reference.parameters
    design = reference.design
    labels = np.array(people, dtype=object, copy=True)
    if (
        person_data is None
        and isinstance(administration, xr.Dataset)
        and "predictors" in administration
    ):
        groups, matrices = _scheduled_person_inputs(reference, labels, administration)
    elif person_data is None and np.array_equal(labels, reference.cohort.people):
        return reference.cohort, plan
    else:
        groups, matrices = replay_predictors(design, plan.spec_state, labels, person_data)
    cohort = Cohort(labels, tuple(map(projection.person_key, labels)), groups)
    state = rebind_predictors(design, cohort, plan.spec_state, matrices)
    structure = plan.structure
    if len(labels) != len(reference.cohort.people):
        structure = rebuild_person_blocks(structure, len(labels))
    if structure is plan.structure:
        return cohort, rebind_cohort(plan, cohort, state)
    with PriorPreparation():
        structure, state = resize_priors(structure, state)
        parameters = compile_parameters(design, structure, cohort, state, prev_plan=plan)
    return cohort, parameters


def with_observations(
    design: MeasurementDesign,
    cohort: Cohort,
    parameters: ParameterPlan,
    rows,
    *,
    purpose: str,
    calibration: Calibration | None = None,
) -> PreparedData:
    observations = encode_observations(design, cohort, parameters, rows, purpose=purpose)
    return PreparedData(design, cohort, parameters, observations, calibration)


def prepare_scoring(
    reference: PreparedData,
    new_responses: pd.DataFrame | ResponseTable | Mapping[str, ResponseTable],
    *,
    format: str | None = None,
    calibration: Calibration | None = None,
    partial: bool = False,
    excluded_people: frozenset[str] = frozenset(),
    person_data=None,
    administration=None,
) -> PreparedData:
    """Prepare an independent scoring analysis against the exact frozen measurement design."""
    if isinstance(new_responses, pd.DataFrame):
        if format is None:
            raise TypeError("format is required for a new response DataFrame")
        new_responses = ResponseTable(new_responses, format=format)
    elif format is not None:
        raise TypeError("format applies to a new response DataFrame")
    design = reference.design
    channels, people, omitted = normalize_new_channels(
        design, reference.cohort.people, new_responses, administration
    )
    if excluded_people and any(projection.person_key(label) in excluded_people for label in people):
        raise ValueError("Posterior scoring requires respondents absent from prior evidence")
    if calibration is not None:
        fixed = calibration.fixed_parameters
        if partial or fixed is not reference.fixed_parameters:
            calibration = replace(
                calibration,
                fixed_parameters=validation.calibration_values(reference, fixed, partial=partial),
            )
    cohort, parameters = replay_cohort(
        reference, people, person_data=person_data, administration=administration
    )
    rows = index_response_rows(people, design.units_by_channel, channels, omitted=omitted)
    return with_observations(
        design, cohort, parameters, rows, purpose="observed", calibration=calibration
    )
