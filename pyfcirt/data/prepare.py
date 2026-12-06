"""Prepare validated runtime inputs for construction, scoring and generation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from functools import cached_property
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from pandas.api.typing import NAType

from pyfcirt.common.validation import align_rows
from pyfcirt.covariates.specification import regression_declarations
from pyfcirt.data import validation
from pyfcirt.data.arrays import LayoutBuilder, freeze_arrays, readonly
from pyfcirt.data.constraints import freeze_layout, parameter_block_layout
from pyfcirt.data.coordinates import (
    ParameterBlock,
    ParameterLayout,
    PersonEffect,
    PopulationLayout,
    PreparedBatch,
    PreparedRegression,
    prepare_layout,
)
from pyfcirt.data.design import FCInput, ItemInput, ResponseTable
from pyfcirt.data.drafts import DesignDraft
from pyfcirt.data.encoding import (
    encode_batches,
    index_response_rows,
    response_category_count,
    warn_unobserved_statements,
)
from pyfcirt.data.metadata import (
    calibration_identity,
    measurement_catalog,
    output_coords,
    person_key,
    response_metadata,
    result_metadata,
    scoring_batch_identity,
)
from pyfcirt.data.normalization import (
    OBSERVED_STATUSES,
    UNIT_COLUMNS,
    NormalizedChannel,
    frozen_statement_order,
    has_statement_rows,
    normalize_administration,
    normalize_channel,
    normalize_indexed_administration,
    normalize_responses,
)
from pyfcirt.data.regressions import (
    CompiledParameters,
    ParameterDeclarations,
    compile_parameters,
    declare_regressions,
)
from pyfcirt.models.population import PopulationFactory
from pyfcirt.models.priors import PriorPreparation
from pyfcirt.models.specification import MeasurementSpec, PopulationSpec


def _channel_units(constant):
    units = {}
    for label, record in zip(constant.unit_id.values, constant.attrs["units"], strict=True):
        units.setdefault(record["channel"], {})[label] = record
    return units


@dataclass(frozen=True)
class _FrozenDesign:
    draft: DesignDraft
    invariants: Mapping[str | tuple[int, str], np.ndarray] = dataclass_field(default_factory=dict)

    def candidate(self, layout=None):
        layout = self.draft.arrays if layout is None else layout
        arrays = LayoutBuilder(coords={})
        arrays.update(layout)
        return self.draft.fork(arrays)

    def with_invariants(self, compiled: CompiledParameters):
        """Share canonical fixed values and slot gathers across full compiles."""
        catalogue = compiled.catalogue
        invariants = {
            kind: layout.fixed
            for kind, layout in catalogue.layouts.items()
            if kind not in {"regression_coefficient", "regression_sd"}
        }
        invariants.update(
            ((unit, slot.key), slot.entry_index)
            for unit, measurement in enumerate(catalogue.measurements)
            for slot in measurement.slots
        )
        return replace(self, invariants=MappingProxyType(invariants))


@dataclass(frozen=True)
class _ParameterSource:
    design: _FrozenDesign
    declarations: ParameterDeclarations
    compiled: CompiledParameters
    batches: tuple[PreparedBatch, ...] = ()

    def __deepcopy__(self, memo):
        # Runtime-only metadata is shared when xarray copies a tree. The source
        # owns frozen buffers and native templates with identity semantics.
        return self


@dataclass(frozen=True)
class PreparedInputs:
    """Validated runtime inputs; native declarations and encoders are never persisted.

    Compiled parameters and encoded batches provide the native runtime views.
    The labelled tree exposes their projections and carries the runtime handoff.
    """

    data: xr.DataTree
    _response_projection: Mapping[str, xr.Dataset] | None = dataclass_field(
        default=None, repr=False, compare=False, kw_only=True
    )
    intervention_values: Mapping[str, np.ndarray] = dataclass_field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self):
        fixed = self.fixed_parameters
        values = {name: value.values for name, value in fixed.data_vars.items()} if fixed else {}
        if "covariance" in values:
            template = self.parameter_layouts
            values.update(
                PopulationFactory.fixed_covariance_values(
                    values["covariance"],
                    shared_correlation="population_group" not in template["trait_correlation"].dims,
                    sd_shape=template["population_sd"].shape,
                )
            )
        object.__setattr__(self, "intervention_values", MappingProxyType(values))
        for node in self.data.subtree:
            freeze_arrays(node.dataset)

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
    ) -> PreparedInputs:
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
            channels = tuple(normalize_channel(source, purpose=purpose) for source in sources)
            draft, person_alignment = prepare_layout(
                channels,
                population=PopulationSpec() if population is None else population,
                person_data=population_data,
                theta_parameterization=theta_parameterization,
                centered_traits=centered_traits,
            )
            freeze_layout(draft)
            base = draft.build_arrays()
            freeze_arrays(base)
            frozen = _FrozenDesign(draft.fork(base))
            snapshot = ParameterDeclarations(next_binding_id=draft.next_binding_id)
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
                    frozen.draft,
                    snapshot,
                    declarations,
                    qualified_priors=qualified_priors,
                    theta_alignment=person_alignment if same_person_table else None,
                )
            compiled, groups, snapshot = compile_parameters(draft, snapshot, frozen.invariants)
            constant = groups["/constant_data"]
            frozen = frozen.with_invariants(compiled)
            source = _ParameterSource(frozen, snapshot, compiled)
            if fixed_parameters is not None:
                # Validate external values against the completed parameter catalogue.
                tree = xr.DataTree.from_dict(groups)
                tree.encoding["_pyfcirt_parameter_source"] = source
                design = cls(tree)
                groups["/fixed_parameters"] = validation.calibration_values(
                    design, fixed_parameters
                )
            rows = index_response_rows(constant.person.values, _channel_units(constant), channels)
            prepared = cls._from_rows(groups, rows, purpose=purpose, source=source)
            if purpose == "observed" and fixed_parameters is None:
                warn_unobserved_statements(
                    prepared.constant_data, prepared._parameter_source.batches
                )
            return prepared

    @classmethod
    def _from_rows(cls, groups, rows, *, purpose, source):
        """Publish one complete candidate using its prepared design and indexed rows."""
        constant, observed, batches = encode_batches(
            groups["/constant_data"],
            *rows,
            purpose=purpose,
            measurements=source.compiled.catalogue.measurements,
        )
        root = groups.get("/")
        groups.update({"/constant_data": constant, "/observed_data": observed})
        groups["/"] = (xr.Dataset() if root is None else root).assign_attrs(
            purpose=purpose,
            theta_parameterization=source.compiled.population.theta_parameterization,
        )
        tree = xr.DataTree.from_dict(groups)
        tree.encoding["_pyfcirt_parameter_source"] = replace(source, batches=batches)
        return cls(tree)

    @property
    def _parameter_source(self) -> _ParameterSource:
        return self.data.encoding["_pyfcirt_parameter_source"]

    def _compile(self, declarations):
        """Publish a full parameter candidate with the existing response buffers."""
        frozen = self._parameter_source.design
        compiled, groups, declarations = compile_parameters(
            frozen.candidate(), declarations, frozen.invariants
        )
        current = self.constant_data
        variables = current.attrs["observation_variables"]
        response = current[list(variables)]
        constant = xr.merge(
            [groups.pop("/constant_data"), response], join="exact", combine_attrs="override"
        )
        constant.attrs["observation_variables"] = variables
        result = self.data.to_dict()
        result = {
            path: dataset
            for path, dataset in result.items()
            if path != "/covariates" and not path.startswith("/covariates/")
        }
        result.update(groups)
        result["/constant_data"] = constant
        tree = xr.DataTree.from_dict(result, name=self.data.name)
        tree.encoding["_pyfcirt_parameter_source"] = replace(
            self._parameter_source, declarations=declarations, compiled=compiled
        )
        return type(self)(tree, _response_projection=self.response_metadata)

    def _design_groups(self):
        """Borrow the frozen design and fitted covariate encodings for a new response set."""
        constant = self.constant_data
        attrs = dict(constant.attrs)
        design = constant.drop_vars(attrs.pop("observation_variables"))
        design.attrs = attrs
        return {
            "/constant_data": design,
            **{f"/covariates/{plan.name}": plan.design for plan in self.regressions},
        }

    @cached_property
    def constant_data(self) -> xr.Dataset:
        return self.data["constant_data"].dataset

    @cached_property
    def _units_by_channel(self):
        return _channel_units(self.constant_data)

    @cached_property
    def observed_data(self) -> xr.Dataset:
        return self.data["observed_data"].dataset

    @cached_property
    def fixed_parameters(self) -> xr.Dataset | None:
        """The validated conditioning values owned by this prepared analysis."""
        node = self.data.get("fixed_parameters")
        return None if node is None else node.dataset

    @cached_property
    def coords(self) -> Mapping[str, np.ndarray]:
        return MappingProxyType(
            {
                name: self._array(name)
                for name, value in self.constant_data.coords.variables.items()
                if value.dims == (name,)
            }
        )

    def _array(self, name):
        return readonly(self.constant_data.variables[name].values)

    @cached_property
    def parameters(self) -> tuple[ParameterLayout, ...]:
        """Final parameter layouts in preparation order."""
        return tuple(self.parameter_layouts.values())

    @property
    def parameter_layouts(self) -> Mapping[str, ParameterLayout]:
        """The prepared final parameter layouts keyed by kind."""
        return self._parameter_source.compiled.catalogue.layouts

    @cached_property
    def blocks(self) -> tuple[ParameterBlock, ...]:
        return tuple(
            block
            for blocks in self._parameter_source.compiled.catalogue.blocks_by_scope.values()
            for block in blocks
        )

    @cached_property
    def blocks_by_kind(self) -> MappingProxyType[str, tuple[ParameterBlock, ...]]:
        groups = defaultdict(list)
        for block in self.blocks:
            groups[block.kind].append(block)
        return MappingProxyType({kind: tuple(blocks) for kind, blocks in groups.items()})

    @property
    def parameter_uses(self) -> xr.Dataset:
        return self._parameter_source.compiled.catalogue.uses

    @cached_property
    def parameter_units(self) -> pd.DataFrame:
        """Reuse the full projection across model and coefficient summaries."""
        return self.parameter_unit_table()

    def parameter_unit_table(self, units=None) -> pd.DataFrame:
        """Project distinct entry memberships for the requested unit positions."""
        uses = self.parameter_uses[["kind", "entry_index", "unit_index"]]
        if units is not None:
            uses = uses.isel(parameter_use=np.flatnonzero(np.isin(uses.unit_index.values, units)))
        return uses.to_dataframe().drop_duplicates().set_index(["kind", "entry_index"])

    output_coords = cached_property(output_coords)

    def annotate_coordinates(
        self,
        dataset: xr.Dataset,
        *,
        positions: Mapping[str, np.ndarray] | None = None,
        require: bool = False,
    ) -> xr.Dataset:
        """Attach prepared identities using labels or already resolved positions."""
        identities = self.output_coords
        names = [name for name in identities if identities.variables[name].dims[0] in dataset.dims]
        if require:
            for name in names:
                if name not in dataset.coords:
                    raise ValueError(f"Missing prepared parameter identity coordinate: {name}")
        selected = identities[names]
        if positions is None:
            if missing := selected.sizes.keys() - dataset.coords.keys():
                raise ValueError(
                    f"Result labels must match the frozen design: missing {sorted(missing)}"
                )
            try:
                selected = selected.sel({dim: dataset[dim].values for dim in selected.dims})
            except KeyError as error:
                raise ValueError(
                    f"Result labels must match the frozen design: {error.args[0]}"
                ) from None
        elif positions:
            selected = selected.isel(
                {dim: positions[dim] for dim in positions if dim in selected.dims}
            )
        coordinates = {name: selected.variables[name] for name in names}
        for name, expected in coordinates.items():
            if name in dataset.coords and not dataset.variables[name].equals(expected):
                raise ValueError(
                    f"{name}: coordinate conflicts with the prepared parameter contract"
                )
        return dataset.assign_coords(coordinates)

    @cached_property
    def person_keys(self) -> tuple[str, ...]:
        """Stable typed identities for the recursive scoring evidence history."""
        return tuple(person_key(label) for label in self.coords["person"])

    @cached_property
    def observed_person_keys(self) -> frozenset[str]:
        """People contributing actual likelihood factors in this prepared batch."""
        if "obs_person" not in self.constant_data or self.data.attrs["purpose"] != "observed":
            return frozenset()
        return frozenset(
            self.person_keys[position] for position in np.unique(self.constant_data.obs_person)
        )

    @cached_property
    def point_layouts(self) -> Mapping[str, ParameterLayout]:
        """Canonical final parameters for posterior point extraction and simulation truth."""
        return MappingProxyType(
            {layout.kind: layout for layout in self.parameters if layout.point_parameter}
        )

    @cached_property
    def shared_parameters(self) -> tuple[ParameterLayout, ...]:
        """Calibration entries with identity independent of the current people."""
        return tuple(
            layout
            for layout in self.parameters
            if layout.fixed.size and not (layout.entry_data.person_index.values >= 0).any()
        )

    scoring_batch_identity = cached_property(scoring_batch_identity)

    calibration_identity = cached_property(calibration_identity)

    _measurement_catalog = cached_property(measurement_catalog)

    result_metadata = cached_property(result_metadata)

    response_metadata = cached_property(response_metadata)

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
                    lookups[key] = np.full(
                        self.parameter_layouts[block.kind].fixed.size, -1, dtype=np.int64
                    )
                lookups[key][entries.ravel()] = pools.ravel()
            for (kind, link), lookup in lookups.items():
                lookup.flags.writeable = False
                by_kind[kind].append((plan, lookup, link))
        return MappingProxyType({kind: tuple(bindings) for kind, bindings in by_kind.items()})

    def _batch_slot(self, slot, people):
        entries = slot.entry_index
        effects = []
        for plan, lookup, link in self.person_effect_pools.get(slot.kind, ()):
            pools = lookup[entries.ravel()]
            position = np.flatnonzero(pools >= 0)
            if position.size:
                stride = int(np.prod(entries.shape[1:]))
                effects.append(
                    PersonEffect(
                        regression_name=plan.name,
                        position=readonly(position),
                        person=readonly(people[position // stride]),
                        pool=readonly(pools[position]),
                        link=link,
                    )
                )
        return replace(slot, effects=tuple(effects))

    @cached_property
    def batches(self) -> tuple[PreparedBatch, ...]:
        """Native batches in global observation order."""
        observed = self.data.attrs["purpose"] == "observed"
        return tuple(
            replace(
                batch,
                specification=self.measurement_specs[batch.unit_index],
                slots=tuple(self._batch_slot(slot, batch.person) for slot in batch.slots)
                if self.person_effect_regressions
                else batch.slots,
                y=batch.y if observed else None,
            )
            for batch in self._parameter_source.batches
        )

    @cached_property
    def batches_by_unit(self) -> tuple[tuple[PreparedBatch, ...], ...]:
        """Group the existing batches in measurement and observation order."""
        by_unit = [[] for _ in range(self.constant_data.sizes["unit"])]
        for batch in self.batches:
            by_unit[batch.unit_index].append(batch)
        return tuple(map(tuple, by_unit))

    @cached_property
    def measurement_specs(self) -> tuple[MeasurementSpec, ...]:
        """Declared measurement laws in unit order, including unanswered units."""
        return tuple(
            measurement.specification
            for measurement in self._parameter_source.compiled.catalogue.measurements
        )

    @cached_property
    def measurement_overview(
        self,
    ) -> tuple[
        tuple[int, str | None, float | None, int | tuple[int, ...] | NAType, int | NAType], ...
    ]:
        """Return unit size, declared link and both support counts in unit order."""
        constant = self.constant_data
        rows = []
        for unit, spec, batches in zip(
            constant.attrs["units"], self.measurement_specs, self.batches_by_unit, strict=True
        ):
            declared = response_category_count(unit)
            nominal = 2 if spec.comparison_based and unit["response_format"] else declared
            actual = sorted({len(batch.events.labels) for batch in batches})
            if declared is None or not actual:
                categories = nominal
            else:
                categories = actual[0] if len(actual) == 1 else tuple(actual)
            link = getattr(spec, "link", spec.response_link)
            multiplier = spec.link_multipliers.get(link)
            if link in {"probit", "logit"} and len(unit["scale"]["categories"]) > 2:
                link = f"ordered_{link}"
            rows.append((unit["size"], link, multiplier, categories or pd.NA, declared or pd.NA))
        return tuple(rows)

    @property
    def regressions(self) -> tuple[PreparedRegression, ...]:
        return self._parameter_source.compiled.regressions

    @cached_property
    def person_effect_regressions(self) -> tuple[PreparedRegression, ...]:
        """The regressions whose design rows correspond to current people."""
        return tuple(plan for plan in self.regressions if plan.person_effects)

    @property
    def dif_anchors(
        self,
    ) -> Mapping[tuple[str, str], tuple[str | int | tuple[str | int, ...], ...]]:
        """Report resolved anchor labels by baseline role and respondent formula."""
        return self._parameter_source.compiled.dif_anchors

    @property
    def theta_regression(self) -> PreparedRegression | None:
        return self._parameter_source.compiled.theta_regression

    @property
    def marginal_correlation(self) -> bool:
        return self._parameter_source.compiled.marginal_correlation

    @cached_property
    def has_composite_rank(self) -> bool:
        """Whether any declared unit encodes a ranking task with pairwise likelihoods."""
        return any(
            spec.comparison_based
            and unit["response_format"] in {"rank", "pick", "mole"}
            and unit["size"] > 2
            for unit, spec in zip(
                self.constant_data.attrs["units"], self.measurement_specs, strict=True
            )
        )

    @property
    def population(self) -> PopulationLayout:
        return self._parameter_source.compiled.population


def _labelled_administration(value, channels):
    if value is None:
        return {}
    if isinstance(value, pd.DataFrame):
        if "channel" in value:
            if set(value.channel) - set(channels):
                raise ValueError("administration contains an unknown channel")
            return {
                name: rows.drop(columns="channel")
                for name, rows in value.groupby("channel", sort=False)
            }
        if len(channels) != 1:
            raise ValueError("Mixed administration requires a channel column or fc/items mapping")
        return {channels[0]: value}
    if not isinstance(value, Mapping) or set(value) - set(channels):
        raise TypeError("administration must be a Dataset, DataFrame or fc/items table mapping")
    return value


def _new_channels(reference, responses, administration):
    constant, units = reference.constant_data, reference._units_by_channel
    names = tuple(units)
    if isinstance(responses, ResponseTable):
        if len(names) != 1:
            raise ValueError("Mixed new responses require an fc/items mapping")
        responses = {names[0]: responses}
    if not isinstance(responses, Mapping) or set(responses) - set(names):
        raise TypeError("new responses must be ResponseTable or an fc/items mapping")
    if any(not isinstance(value, ResponseTable) for value in responses.values()):
        raise TypeError("Each response channel must be a ResponseTable")
    indexed = isinstance(administration, xr.Dataset)
    if indexed:
        rows, people, _ = normalize_indexed_administration(
            administration, constant, purpose="observed"
        )
        # Labels match raw answers. The validated positions stay attached to each row.
        rows = rows.assign(
            person_id=np.asarray(people, dtype=object)[rows.person],
            unit_id=constant.unit_id.values[rows.unit],
        )
        channels = constant.unit_channel.values[rows.unit]
        administration = {name: rows.loc[channels == name] for name in names}
    else:
        administration = {
            name: normalize_administration(
                rows,
                units[name],
                unit_column=UNIT_COLUMNS[name],
                allowed_statuses=OBSERVED_STATUSES,
            )
            for name, rows in _labelled_administration(administration, names).items()
        }
        people = ()
    people = dict.fromkeys(people)
    channels = []
    for name in names:
        fc = name == "fc"
        source = responses.get(name)
        input_format = None if source is None else source.format
        order = (
            frozen_statement_order(constant) if fc and has_statement_rows(input_format) else None
        )
        rows, admin, channel_people = normalize_responses(
            source,
            units[name],
            unit_column=UNIT_COLUMNS[name],
            purpose="observed",
            order=order,
            administration=administration.get(name),
        )
        people.update(dict.fromkeys(channel_people))
        channels.append(
            NormalizedChannel(
                channel=name,
                tables=dict(responses=rows, administration=admin),
                input_format=input_format,
                people=channel_people,
            )
        )
    if not people:
        raise ValueError("New responses or administration must identify at least one person")
    return channels, tuple(people), units.keys() - responses.keys()


def _scheduled_person_inputs(reference, people, schedule):
    """Validate and copy saved encodings in their frozen respondent order."""
    constant = reference.constant_data
    recipe = reference.population.recipe
    person_effects = reference.person_effect_regressions
    if schedule.attrs.get("population_recipe") != recipe:
        raise ValueError("The generation schedule must use the frozen population recipe")
    if tuple(schedule.person.values) != tuple(people):
        raise ValueError("Schedule person order must match the new response people")
    predictors, groups = schedule.predictors, schedule.person_group
    if (
        predictors.dims != ("person", "theta_predictor")
        or not predictors.theta_predictor.equals(constant.theta_predictor)
        or groups.dims != ("person",)
        or not np.issubdtype(groups.dtype, np.integer)
        or not np.issubdtype(predictors.dtype, np.number)
        or not np.isrealobj(predictors.values)
        or not np.isfinite(predictors.values).all()
        or np.any((groups.values < 0) | (groups.values >= constant.sizes["population_group"]))
    ):
        raise ValueError("The generation schedule has invalid frozen population arrays")
    if (person_effects or "calibration_identity" in schedule.attrs) and (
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
    return predictors.values.copy(), groups.values.copy(), effects


def _person_inputs(reference: PreparedInputs, people, *, person_data=None, administration=None):
    """Resolve respondent inputs from a saved schedule or new covariates."""
    from pyfcirt.covariates.design import apply_design
    from pyfcirt.data.grouping import apply_groups

    if (
        person_data is None
        and isinstance(administration, xr.Dataset)
        and "predictors" in administration
    ):
        return _scheduled_person_inputs(reference, people, administration)

    constant = reference.constant_data
    recipe = reference.population.recipe
    theta = reference.theta_regression
    design = None if theta is None else theta.design
    person_effects = reference.person_effect_regressions
    if person_data is None and tuple(people) == tuple(constant.person.values):
        return None
    grouped = recipe["group"] is not None
    if person_data is None:
        if grouped:
            raise ValueError("person_data is required for the population group column")
        if person_effects:
            raise ValueError("person_data is required for person measurement effects")

    alignments = {}

    def rows(column):
        if column not in alignments:
            keys = pd.DataFrame({column: pd.Series(people, dtype=object)})
            alignments[column] = align_rows(person_data, keys, (column,), "person_data")
        return alignments[column]

    def replay(current):
        (column,) = current.attrs["id_columns"]
        return apply_design(current, person_data, *rows(column)).values

    groups = (
        apply_groups(
            recipe,
            person_data,
            *rows("person_id" if design is None else design.attrs["id_columns"][0]),
        )
        if grouped
        else np.zeros(len(people), dtype=np.int64)
    )
    predictors = np.empty((len(people), 0)) if design is None else replay(design)
    effects = {plan.name: replay(plan.design) for plan in person_effects}
    return predictors, groups, effects


def _replace_people(
    reference: PreparedInputs, people, *, person_data=None, administration=None
) -> tuple[dict[str, xr.Dataset], _ParameterSource]:
    """Bind a replacement person axis in the candidate design groups."""
    population_inputs = _person_inputs(
        reference, people, person_data=person_data, administration=administration
    )
    if population_inputs is None:
        return reference._design_groups(), reference._parameter_source
    predictors, person_groups, effects = population_inputs
    source = reference._parameter_source
    frozen, snapshot = source.design, source.declarations
    old = frozen.draft.arrays
    resize = len(people) != old.sizes["person"]
    drop = {"person"} if resize else set()
    person_blocks = []
    invalidated = set()
    if resize:
        for scope in frozen.draft.measurements:
            slots = {slot.binding_id: index for index, slot in enumerate(scope.slots)}
            for block_index, layout in enumerate(scope.blocks):
                if "person" in layout.dims:
                    slot_index = slots[layout.binding_id]
                    slot = scope.slots[slot_index]
                    person_blocks.append((scope.unit_index, slot_index, block_index))
                    for variable in (layout.free_flat, layout.fixed_flat):
                        drop.update(old[variable].dims)
                    invalidated.update(
                        (
                            layout.kind,
                            (scope.unit_index, slot.key),
                        )
                    )
    labels = np.asarray(people, dtype=object)
    base = (old.drop_dims(drop) if drop else old).assign_coords(person=labels)
    draft = frozen.candidate(base)
    arrays = draft.arrays
    arrays["person_group"] = "person", person_groups
    arrays["predictors"] = ("person", "theta_predictor"), np.empty((len(labels), 0))
    draft.next_binding_id = max(draft.next_binding_id, snapshot.next_binding_id)
    resized = []
    with PriorPreparation():
        for unit, slot_index, block_index in person_blocks:
            scope = draft.measurements[unit]
            slot = scope.slots[slot_index]
            old_block = scope.blocks[block_index]
            layout = parameter_block_layout(
                arrays,
                scope.name,
                old_block.key,
                tuple(old_block.dims),
                old_block.prior_role,
                fixed_for_scoring=old_block.fixed_for_scoring,
                domain=old_block.domain,
                kind=old_block.kind,
                component=old_block.component,
                summary_default=old_block.summary_default,
                binding_id=draft.allocate_binding(),
            )
            resized.append((old_block.binding_id, layout, scope.specification.priors))
            scope.blocks[block_index] = layout
            slot.binding_id = layout.binding_id
            arrays[slot.positions] = "person", np.arange(len(people), dtype=np.int64)
        snapshot = snapshot.for_people(draft, predictors, effects, resized)
        layout = draft.build_arrays()
        freeze_arrays(layout)
        frozen = _FrozenDesign(
            replace(draft, arrays=layout),
            MappingProxyType(
                {
                    name: value
                    for name, value in frozen.invariants.items()
                    if name not in invalidated
                }
            ),
        )
        if person_blocks:
            compiled, groups, snapshot = compile_parameters(
                frozen.candidate(), snapshot, frozen.invariants
            )
            frozen = frozen.with_invariants(compiled)
        else:
            # Only row bindings change. The compiled parameter catalogues and
            # measurement gathers belong to the same calibration design.
            groups = reference._design_groups()
            constant = groups["/constant_data"]
            constant = (constant.drop_dims("person") if resize else constant).assign_coords(
                person=labels
            )
            compiled, variables = source.compiled.for_people(snapshot, person_groups, predictors)
            constant = constant.assign(
                person_group=("person", compiled.population.person_group), **variables
            )
            groups.update(
                {f"/covariates/{plan.name}": plan.design for plan in compiled.regressions}
            )
            groups["/constant_data"] = constant
    return groups, _ParameterSource(frozen, snapshot, compiled)


def prepare_scoring(
    reference: PreparedInputs,
    new_responses: pd.DataFrame | ResponseTable | Mapping[str, ResponseTable],
    *,
    format: str | None = None,
    fixed_parameters: xr.Dataset | None = None,
    partial: bool = False,
    excluded_people: frozenset[str] = frozenset(),
    person_data=None,
    administration=None,
) -> PreparedInputs:
    """Prepare an independent scoring analysis against the exact frozen measurement design."""
    if isinstance(new_responses, pd.DataFrame):
        if format is None:
            raise TypeError("format is required for a new response DataFrame")
        new_responses = ResponseTable(new_responses, format=format)
    elif format is not None:
        raise TypeError("format applies to a new response DataFrame")
    channels, people, omitted = _new_channels(reference, new_responses, administration)
    if excluded_people and any(person_key(label) in excluded_people for label in people):
        raise ValueError("Posterior scoring requires respondents absent from prior evidence")
    if fixed_parameters is not None and (
        partial or fixed_parameters is not reference.fixed_parameters
    ):
        fixed_parameters = validation.calibration_values(
            reference, fixed_parameters, partial=partial
        )
    groups, source = _replace_people(
        reference, people, person_data=person_data, administration=administration
    )
    if fixed_parameters is not None:
        groups["/fixed_parameters"] = fixed_parameters
    rows = index_response_rows(people, reference._units_by_channel, channels, omitted=omitted)
    return PreparedInputs._from_rows(groups, rows, purpose="observed", source=source)
