"""Generation schedules, structural compatibility and round trips."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.data.generation import prepare_generated, prepare_generation
from pyfcirt.data.validation import validate_parameters
from tests.assertions import runtime_snapshot
from tests.factories.inputs import (
    generated_pair_frame,
    item_design,
    item_input,
    mixed_model,
    pair_input,
)


def test_generation_factory_binds_regressions_simulates_and_validates_final_point(formulae):
    source = item_input(item_design("abc"))
    source = replace(
        source,
        responses=fc.ResponseTable(
            pd.DataFrame(
                [(p, item) for p in [1, 2, 3, 4] for item in "abc"],
                columns=["person_id", "item_id"],
            ),
            format="item_schedule",
        ),
    )
    options = dict(
        regressions="theta ~ age\nitems.loading_magnitude ~ length",
        person_data=pd.DataFrame({"person_id": [1, 2, 3, 4], "age": [10.0, 20.0, 30.0, 40.0]}),
        item_data=pd.DataFrame({"item_id": list("abc"), "length": [2.0, 3.0, 4.0]}),
        purpose="generate",
    )
    prepared = fc.PreparedData.from_inputs(source, **options)
    model = fc.Model(prepared)
    generated = fc.simulate(model, random_seed=21)
    assert generated.prepared.observations.purpose == "observed"
    assert len(generated.prepared.parameters.regressions) == 2
    assert len(fc.response_data(generated)) == 12
    point = generated.idata["parameters/generation"].to_dataset()
    assert "regression_coefficient" in point
    fixed = fc.Model(fc.PreparedData.from_inputs(source, fixed_parameters=point, **options))
    assert {rv.name for rv in fixed.build().free_RVs} == {"theta"}
    with pytest.raises(ValueError, match="before fitting or attaching"):
        fixed.add_regressions("theta ~ age", person_data=options["person_data"])
    with pytest.raises(ValueError, match="Generate real responses"):
        model.fit()


@pytest.mark.parametrize(
    "people,error", [("p", TypeError), ([], ValueError), ([1, 1], ValueError), ([True], ValueError)]
)
def test_generation_person_axis_requires_unique_explicit_labels(reference, people, error):
    with pytest.raises(error):
        fc.generation_schedule(reference[0], people)


def test_complete_mixed_schedule_roundtrip_preserves_frozen_design(reference):
    model, point = reference
    before = model.idata.copy(deep=True)
    schedule = fc.generation_schedule(model, [7, 8]).isel(schedule=slice(None, None, -1))
    parameters = validate_parameters(model.prepared, point.drop_dims("person"), scoring=True)
    state = prepare_generation(model.prepared, schedule, fixed_parameters=parameters)
    xr.testing.assert_identical(state.fixed_parameters, parameters)
    assert state.observations.purpose == "generate"
    assert state.cohort.people.tolist() == [7, 8]
    assert state.design_dataset.sizes["obs"] == 10
    assert state.observed_data.data_vars.keys() >= {"response_status"}
    values = xr.Dataset(
        {
            b.response_name: (
                b.obs_dim,
                np.zeros(len(state.coords[b.obs_dim]), dtype=int),
            )
            for b in state.batches
        }
    )
    result = prepare_generated(state, values)
    assert result.design_dataset.sizes["obs"] == 10
    for prepared in (state, result):
        observed = prepared.observed_data
        parents = observed.response_administration_index.values
        np.testing.assert_array_equal(
            observed.administration_person.values[parents], observed.response_person
        )
        np.testing.assert_array_equal(
            observed.administration_unit.values[parents], observed.response_unit
        )
        constant = prepared.design_dataset
        np.testing.assert_array_equal(
            parents[constant.observation_source_response_row_index.values],
            constant.obs_input_event_index.values[constant.observation_source_obs_index.values],
        )
    assert "parameters" not in result.result_metadata
    xr.testing.assert_identical(model.idata, before)
    item = next(
        b
        for b in state.batches
        if state.design_dataset.unit_channel.values[b.unit_index] == "items"
    )
    with pytest.raises(ValueError, match="Generated values are missing"):
        prepare_generated(state, values.drop_vars(item.response_name))


@pytest.mark.parametrize("regression", [False, True])
@pytest.mark.parametrize("same_people", [False, True])
def test_generation_schedule_detaches_borrowed_state(regression, same_people):
    model = mixed_model()
    if regression:
        model.add_regressions(
            "theta ~ x", person_data=pd.DataFrame({"person_id": [1, 2], "x": [1.0, 3.0]})
        )
    prepared = model.prepared
    before = runtime_snapshot(prepared)
    people = [1, 2] if same_people else [7, 8]
    person_data = (
        pd.DataFrame({"person_id": people, "x": [5.0, 9.0]})
        if regression and not same_people
        else None
    )
    schedule = fc.generation_schedule(model, people, person_data=person_data)
    recipe = prepared.design.population.recipe(prepared.parameters.population.regression_name)
    assert schedule.attrs["population_recipe"] == recipe
    for name, values in {
        "unit": prepared.coords["unit"],
        "unit_id": prepared.design.unit_ids,
        "unit_channel": prepared.design.unit_channels,
        "theta_predictor": prepared.coords["theta_predictor"],
        "person_group": prepared.cohort.person_group,
    }.items():
        assert not np.shares_memory(schedule[name].values, values)
    if regression:
        assert not np.shares_memory(
            schedule.predictors.values, prepared.parameters.theta_regression.design.X.values
        )
        schedule.predictors.values[:] = 99.0
    schedule.person_group.values[:] = -1
    schedule.unit_id.values[0] = "changed"
    schedule.unit_channel.values[0] = "changed"
    schedule.attrs["population_recipe"]["groups"].append("changed")
    xr.testing.assert_identical(runtime_snapshot(prepared), before)

    drifted = fc.generation_schedule(model, people, person_data=person_data)
    drifted.attrs["population_recipe"]["groups"].append("changed")
    with pytest.raises(ValueError, match="frozen population recipe"):
        prepare_generation(model.prepared, drifted)
    xr.testing.assert_identical(runtime_snapshot(prepared), before)


def test_mixed_native_and_comparison_schedules_preserve_full_event_support():
    source = fc.FCInput(
        {
            "traits": {"A": list("acegik"), "B": list("bdfhjl")},
            "blocks": {
                "rank": list("abc"),
                "pick": list("def"),
                "mole": list("ghij"),
                "pair": list("kl"),
            },
        },
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p"] * 4,
                    "block_id": ["rank", "pick", "mole", "pair"],
                    "response": [[2, 1, 3], [1, None, None], [1, None, None, 4], 0],
                }
            ),
            format="block_long",
        ),
        blocks={
            "pick": {"response_format": "pick"},
            "mole": {"response_format": "mole"},
            "pair": {
                "model": fc.TIRT(loading_anchors={"k": 1, "l": 1}),
                "response_format": None,
                "scale": fc.CategoryScale((0, 1)),
            },
        },
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    state = prepare_generation(model.prepared, fc.generation_schedule(model, ["new", "new2"]))
    expected_support = {"rank": 6, "pick": 3, "mole": 12, "pair": 2}
    values = {}
    for batch in state.batches:
        unit = state.design.unit_ids[batch.unit_index]
        assert len(batch.events.labels) == expected_support[unit]
        if unit != "pair":
            assert batch.projected_pairs is None
        values[batch.response_name] = (batch.obs_dim, np.zeros(2, dtype=int))
    decoded = generated_pair_frame(state, xr.Dataset(values)).rename(
        columns={"unit_id": "block_id"}
    )
    expected = {
        ("rank", "a", "b", 1),
        ("rank", "a", "c", 1),
        ("rank", "b", "c", 1),
        ("pick", "d", "e", 1),
        ("pick", "d", "f", 1),
        ("mole", "g", "h", 1),
        ("mole", "g", "i", 1),
        ("mole", "g", "j", 1),
        ("mole", "h", "i", 0),
        ("mole", "h", "j", 0),
        ("pair", "k", "l", 0),
    }
    for person in ("new", "new2"):
        actual = decoded.loc[
            decoded.person_id == person, ["block_id", "statement_1", "statement_2", "response"]
        ]
        assert set(actual.itertuples(index=False, name=None)) == expected


@pytest.mark.parametrize(
    "problem,match",
    [
        ("schema", "current generation_schedule"),
        ("missing_status", "index arrays"),
        ("status_dimension", "row dimension"),
        ("units", "unit coordinates"),
        ("missing_pair", "both statement"),
        ("pair_dimension", "statement indices"),
        ("person_index", "invalid person"),
        ("unit_index", "invalid person"),
        ("pair_type", "must be integers"),
        ("item_pair", "Item schedules"),
        ("same_statement", "distinct unit members"),
        ("duplicate", "duplicate events"),
        ("recipe", "frozen population recipe"),
        ("predictors", "invalid frozen population"),
        ("status", "status must be"),
    ],
)
def test_generation_schedule_rejects_structural_drift(reference, problem, match):
    model, _ = reference
    schedule = fc.generation_schedule(model, [7, 8]).copy(deep=True)
    if problem == "schema":
        schedule.attrs["schema_version"] = 0
    elif problem == "missing_status":
        schedule = schedule.drop_vars("schedule_status")
    elif problem == "status_dimension":
        schedule["schedule_status"] = "other", schedule.schedule_status.values
    elif problem == "units":
        schedule = schedule.assign_coords(unit_id=("unit", ["bad"] * 5))
    elif problem == "missing_pair":
        schedule = schedule.drop_vars("schedule_statement_1")
    elif problem == "pair_dimension":
        schedule["schedule_statement_1"] = "other", schedule.schedule_statement_1.values
    elif problem in {"person_index", "unit_index"}:
        schedule[f"schedule_{problem.removesuffix('_index')}"].values[0] = 99
    elif problem == "pair_type":
        schedule["schedule_statement_1"] = schedule.schedule_statement_1.astype(float)
    elif problem == "item_pair":
        schedule.schedule_statement_1.values[3] = 0
        schedule.schedule_statement_2.values[3] = 1
    elif problem == "same_statement":
        schedule.schedule_statement_1.values[0] = 0
        schedule.schedule_statement_2.values[0] = 0
    elif problem == "duplicate":
        schedule = schedule.isel(schedule=[0, 0, *range(1, 10)])
    elif problem == "recipe":
        schedule.attrs["population_recipe"] = {}
    elif problem == "predictors":
        schedule.person_group.values[0] = -1
    else:
        schedule.schedule_status.values[0] = "answered"
    with pytest.raises(ValueError, match=match):
        prepare_generation(model.prepared, schedule)


@pytest.mark.parametrize("model", [fc.TIRT(), fc.GTUM(block_effect=True)])
@pytest.mark.filterwarnings("ignore:^Statements without observed comparisons:UserWarning")
def test_comparison_generation_schedules_keep_all_pairs_and_fresh_person_layouts(model):
    source = fc.FCInput(
        "[traits]\nA~ a c\nB~ b\n[blocks]\ntriple ~ a b c\nside +~ a b c",
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p"],
                    "block_id": ["triple"],
                    "statement_1": ["a"],
                    "statement_2": ["b"],
                    "response": [1],
                }
            ),
            format="comparison_long",
        ),
        model=model,
        response_format=None,
        scale=fc.CategoryScale((0, 1, 2)),
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    schedule = fc.generation_schedule(model, [7, 8])
    assert schedule.sizes["schedule"] == 6
    np.testing.assert_array_equal(schedule.schedule_person, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(schedule.schedule_statement_1, [0, 0, 1, 0, 0, 1])
    np.testing.assert_array_equal(schedule.schedule_statement_2, [1, 2, 2, 1, 2, 2])
    state = prepare_generation(model.prepared, schedule)
    assert state.design_dataset.sizes["obs"] == 6
    assert len(state.batches) == 1
    if isinstance(source.model, fc.GTUM):
        (effect,) = state.parameters.blocks_by_kind["person_block_effect"]
        assert effect.free_flat.size == 2
        assert tuple(effect.prior_shapes["person_block_effect"]) == (2,)
        assert np.shares_memory(
            state.parameters.layouts["loading"].fixed,
            model.prepared.parameters.layouts["loading"].fixed,
        )
        xr.testing.assert_identical(
            state.parameters.uses.where(
                state.parameters.uses.kind != "person_block_effect", drop=True
            ),
            model.prepared.parameters.uses.where(
                model.prepared.parameters.uses.kind != "person_block_effect", drop=True
            ),
        )
        relabelled = prepare_generation(model.prepared, fc.generation_schedule(model, [7]))
        (original,) = model.prepared.parameters.blocks_by_kind["person_block_effect"]
        (reused,) = relabelled.parameters.blocks_by_kind["person_block_effect"]
        assert relabelled.cohort.people.tolist() == [7]
        assert model.prepared.cohort.people.tolist() == ["p"]
        assert np.shares_memory(reused.entry_index, original.entry_index)
    reversed_schedule = schedule.copy(deep=True)
    reversed_schedule.schedule_statement_1.values[0] = 1
    reversed_schedule.schedule_statement_2.values[0] = 0
    reversed_state = prepare_generation(model.prepared, reversed_schedule)
    rows = reversed_state.observed_data
    assert rows.response_statement_1.values[0] == 0
    assert rows.response_statement_2.values[0] == 1
    assert rows.response_source_statement_1.values[0] == 1
    assert rows.response_source_statement_2.values[0] == 0
    broken = schedule.copy(deep=True)
    broken.schedule_statement_1.values[0] = -1
    broken.schedule_statement_2.values[0] = -1
    with pytest.raises(ValueError, match="require scheduled statement pairs"):
        prepare_generation(model.prepared, broken)


@pytest.mark.filterwarnings("ignore:^Statements without observed comparisons:UserWarning")
def test_partial_comparison_schedule_retains_only_its_actual_edge():
    source = pair_input()
    source = replace(
        source,
        design="[traits]\nA~ a c\nB~ b\n[blocks]\npair ~ a b c",
        responses=fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p"],
                    "block_id": ["pair"],
                    "statement_1": ["c"],
                    "statement_2": ["a"],
                    "response": [0],
                }
            ),
            format="comparison_long",
        ),
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    existing = model.prepared
    batch = model.prepared.batches[0]
    decoded = generated_pair_frame(
        existing, xr.Dataset({batch.response_name: (batch.obs_dim, [1])})
    )
    assert list(
        decoded[["statement_1", "statement_2", "response"]].itertuples(index=False, name=None)
    ) == [("a", "c", 1)]
    assert decoded[["source_statement_1", "source_statement_2"]].values.tolist() == [["c", "a"]]
    schedule = fc.generation_schedule(model, ["new"])
    schedule.schedule_statement_1.values[0] = 2
    schedule.schedule_statement_2.values[0] = 0
    state = prepare_generation(model.prepared, schedule)
    batch = state.batches[0]
    assert len(batch.events.labels) == 2
    answers = generated_pair_frame(state, xr.Dataset({batch.response_name: (batch.obs_dim, [0])}))
    assert list(
        answers[["statement_1", "statement_2", "response"]].itertuples(index=False, name=None)
    ) == [("a", "c", 0)]
    assert answers[["source_statement_1", "source_statement_2"]].values.tolist() == [["c", "a"]]
    mixed = fc.generation_schedule(model, ["new", "other"])
    mixed.schedule_statement_1.values[0] = 0
    mixed.schedule_statement_2.values[0] = 2
    with pytest.raises(ValueError, match="cannot mix block events"):
        prepare_generation(model.prepared, mixed)
