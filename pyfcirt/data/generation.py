"""Build simulation schedules and publish generated responses through preparation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Protocol

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.common.validation import identifier
from pyfcirt.data.design import model_declaration
from pyfcirt.data.encoding import generated_rows
from pyfcirt.data.inputs import FCInput, ResponseTable
from pyfcirt.data.prepare import Calibration, PreparedData, replay_cohort, with_observations
from pyfcirt.data.regressions import replay_predictors
from pyfcirt.data.responses import normalize_indexed_administration
from pyfcirt.data.validation import calibration_values


class _PreparedView(Protocol):
    @property
    def prepared(self) -> PreparedData: ...


def generation_schedule(
    model: _PreparedView,
    person_ids: Sequence[str | int],
    *,
    person_data: pd.DataFrame | None = None,
) -> xr.Dataset:
    """Return complete unobserved events and frozen population inputs for new people.

    Args:
        model: Model whose prepared design and fitted encoders define the schedule.
        person_ids: Unique respondent IDs in the requested schedule order.
        person_data: Predictor and group rows keyed by the fitted person ID columns.

    Returns:
        A detached dataset of scheduled events and population inputs. Comparison
        events carry global statement indices. Other events use -1.

    Raises:
        TypeError: Person IDs or predictor inputs have invalid types.
        ValueError: IDs are empty or duplicated, or required predictors cannot be aligned.
    """
    if isinstance(person_ids, (str, bytes)):
        raise TypeError("person_ids must be a sequence of string or integer labels")
    people = tuple(identifier(person, "person_ids") for person in person_ids)
    if not people or len(set(people)) != len(people):
        raise ValueError("person_ids must be nonempty and unique")
    prepared = model.prepared
    design, plan = prepared.design, prepared.parameters
    if person_data is None and tuple(prepared.cohort.people) == people:
        groups = prepared.cohort.person_group
        effects = {
            reg.name: reg.design.X.values
            for reg in plan.regressions
            if reg.person_effects or reg.name == plan.population.regression_name
        }
    else:
        groups, effects = replay_predictors(
            design, plan.spec_state, np.asarray(people, dtype=object), person_data
        )
    theta = plan.theta_regression
    predictors = np.empty((len(people), 0)) if theta is None else effects.pop(theta.name)
    pair_units = design.pair_unit
    pairs = np.column_stack((pair_units, design.pair_statement_1, design.pair_statement_2))
    whole_units = np.flatnonzero(~np.isin(prepared.coords["unit"], pair_units))
    whole = np.column_stack((whole_units, np.full((len(whole_units), 2), -1, dtype=np.int64)))
    events = np.concatenate((pairs, whole))
    events = events[np.argsort(events[:, 0], kind="stable")]
    schedule = xr.Dataset(
        coords={
            "person": np.asarray(people, dtype=object),
            "unit": prepared.coords["unit"].copy(),
            "unit_id": ("unit", design.unit_ids.copy()),
            "unit_channel": ("unit", design.unit_channels.copy()),
            "theta_predictor": prepared.coords["theta_predictor"].copy(),
        },
        attrs=dict(
            schema="pyfcirt-generation-schedule",
            schema_version=1,
            population_recipe=design.population.recipe(plan.population.regression_name),
        ),
    )
    if theta is not None or effects:
        schedule.attrs["calibration_identity"] = prepared.calibration_identity
    for regression in plan.person_effect_regressions:
        term = f"{regression.name}_term"
        schedule = schedule.assign_coords({term: regression.design.term.values.copy()})
        schedule[f"{regression.name}_person_predictors"] = (
            ("person", term),
            effects[regression.name].copy(),
        )
    return schedule.assign(
        schedule_person=(
            "schedule",
            np.repeat(np.arange(len(people), dtype=np.int64), len(events)),
        ),
        **{
            f"schedule_{key}": ("schedule", np.tile(values, len(people)))
            for key, values in zip(("unit", "statement_1", "statement_2"), events.T, strict=True)
        },
        schedule_status=("schedule", np.full(len(people) * len(events), "scheduled")),
        predictors=(("person", "theta_predictor"), predictors.copy()),
        person_group=("person", groups.copy()),
    )


def prepare_automatic_generation(
    specification, *, n_persons, n_traits, n_blocks, block_size, response_format, seed
):
    """Generate ordinary FC declarations and prepare their unobserved response rows."""
    counts = (n_persons, n_traits, n_blocks, block_size)
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1
        for value in counts
    ):
        raise ValueError("n_persons, n_traits, n_blocks and block_size must be positive integers")
    if not 2 <= block_size <= n_traits <= n_blocks * block_size:
        raise ValueError("Require 2 <= block_size <= n_traits <= n_blocks * block_size")

    spec = model_declaration("MGPPM" if specification is None else specification, channel="fc")
    rng = np.random.default_rng(seed)
    usage = np.zeros(n_traits, dtype=np.int64)
    members = np.empty((n_blocks, block_size), dtype=np.int64)
    for row in members:
        # Use the least represented traits, with independent tie and position randomization.
        row[:] = np.lexsort((rng.random(n_traits), usage))[:block_size]
        rng.shuffle(row)
        usage[row] += 1

    blocks = [f"B{i + 1}" for i in range(n_blocks)]
    statements = np.array([f"S{i + 1}" for i in range(n_blocks * block_size)]).reshape(
        members.shape
    )
    people = pd.DataFrame({"person_id": [f"P{i + 1}" for i in range(n_persons)]})
    design = pd.DataFrame(
        {
            "block_id": np.repeat(blocks, block_size),
            "position": np.tile(np.arange(1, block_size + 1), n_blocks),
            "statement_id": statements.ravel(),
            "trait": [f"T{i + 1}" for i in members.ravel()],
            "keying": 1,
        }
    )
    if any(parameter.key == "location" for parameter in spec.parameter_declarations()):
        design["location_side"] = 1
    if n_traits == block_size == 2 and spec.loading_identification in {"automatic", "required"}:
        anchors = spec.loading_anchors
        if not any(all(label in anchors for label in row) for row in statements):
            design.loc[:1, "fix_loading"] = [anchors.get(label, 1.0) for label in statements[0]]

    if spec.comparison_based:
        first, second = np.triu_indices(block_size, k=1)
        events = pd.DataFrame(
            {
                "block_id": np.repeat(blocks, len(first)),
                "statement_1": statements[:, first].ravel(),
                "statement_2": statements[:, second].ravel(),
            }
        )
        storage = "comparison_schedule"
    else:
        events = pd.DataFrame({"block_id": blocks})
        storage = "block_schedule"
        if response_format is None:
            response_format = "rank"
    inputs = FCInput(
        design,
        ResponseTable(people.merge(events, how="cross"), format=storage),
        model=spec,
        response_format=response_format,
    )
    return PreparedData.from_inputs(inputs, purpose="generate")


def simulation_parameter_point(prepared, parameters):
    """Label positional inputs with the same axes as an explicit simulation point."""
    if isinstance(parameters, xr.Dataset):
        return parameters
    if not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a labelled Dataset or a parameter mapping")
    shapes = {name: layout.dims for name, layout in prepared.parameters.point_layouts.items()}
    shapes["theta"] = ("person", "trait")
    if unknown := parameters.keys() - shapes.keys():
        raise ValueError(f"Unknown final simulation parameters: {sorted(map(repr, unknown))}")
    values, coords = {}, {}
    labels = prepared.coords
    for name, value in parameters.items():
        dims = shapes[name]
        shape = tuple(len(labels[dim]) for dim in dims)
        value = np.asarray(value)
        if value.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, received {value.shape}")
        values[name] = dims, value
        coords.update((dim, labels[dim]) for dim in dims)
    return xr.Dataset(values, coords=coords)


def prepare_generated(template: PreparedData, responses: xr.Dataset) -> PreparedData:
    """Encode the generated answers without fixing a future fit."""
    return with_observations(
        template.design,
        template.cohort,
        template.parameters,
        generated_rows(template, responses),
        purpose="observed",
    )


def prepare_generation(
    reference: PreparedData,
    administration: xr.Dataset,
    *,
    fixed_parameters: xr.Dataset | None = None,
) -> PreparedData:
    """Normalize actual unobserved schedules against the already frozen design.

    Each unit keeps its native block, comparison or item event representation.
    Only person-dependent layouts and input indices change; no defaults, priors
    or identification constraints are resolved again, and no answers are invented.
    Validate and detach any supplied calibration point before replay.
    """
    if not isinstance(administration, xr.Dataset) or (
        administration.attrs.get("schema"),
        administration.attrs.get("schema_version"),
    ) != ("pyfcirt-generation-schedule", 1):
        raise ValueError("administration must be a current generation_schedule Dataset")
    indexed, people, scheduled = normalize_indexed_administration(
        administration, reference.design, purpose="generate", default_people=reference.cohort.people
    )
    cohort, parameters = replay_cohort(reference, people, administration=administration)
    calibration = reference.calibration
    if fixed_parameters is not None:
        fixed = calibration_values(reference, fixed_parameters, existing=reference.fixed_parameters)
        calibration = Calibration(fixed)
    return with_observations(
        reference.design,
        cohort,
        parameters,
        (indexed, scheduled),
        purpose="generate",
        calibration=calibration,
    )
