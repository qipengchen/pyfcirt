"""Ranking event partitions and decoding generated responses."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.data import design, encoding, responses
from pyfcirt.data.encoding import generated_rows
from pyfcirt.data.generation import prepare_generated
from tests.factories.inputs import generated_pair_frame, graded_input


def test_integer_categories_with_missing_cells_keep_declared_support():
    import pandas as pd

    import pyfcirt as fc

    source = fc.ItemInput(
        {"traits": {"A": [1]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1, 2], "item_id": [1, 1], "response": [1.0, np.nan]}),
            format="item_long",
        ),
    )
    state = fc.PreparedData.from_inputs(source)
    assert state.cohort.people.tolist() == [1, 2]
    assert state.design_dataset.sizes["obs"] == 1
    assert state.observed_data.response_status.values.tolist() == ["answered", "missing"]


def test_supported_formats_and_tasks_have_no_compatibility_aliases():
    assert design._RESPONSE_FORMATS == {"rank", "pick", "mole", None}
    assert "comparison" not in design._RESPONSE_FORMATS
    assert {"block_long", "comparison_long", "item_long"} <= responses._FORMATS


def test_calibration_identity_covers_structural_fixed_values_and_typed_people():
    import pandas as pd

    import pyfcirt as fc

    def prepared(fixed, person):
        design = pd.DataFrame(
            {
                "item_id": ["a", "b"],
                "trait": ["A", "A"],
                "fix_loading": [fixed, np.nan],
            }
        )
        responses = fc.ResponseTable(
            pd.DataFrame(
                {"person_id": [person, person], "item_id": ["a", "b"], "response": [1, 0]}
            ),
            format="item_long",
        )
        return (
            fc.Model()
            .add_items(design, responses.frame, format=responses.format)
            .prepare()
            .prepared
        )

    first = prepared(0.7, 1)
    changed_fixed = prepared(1.2, 1)
    new_person = prepared(0.7, "1")
    assert first.calibration_identity != changed_fixed.calibration_identity
    assert first.calibration_identity == new_person.calibration_identity
    assert first.cohort.person_keys != new_person.cohort.person_keys
    assert first.scoring_batch_identity != new_person.scoring_batch_identity


@pytest.mark.filterwarnings("ignore:^Statements without observed comparisons:UserWarning")
def test_scoring_evidence_distinguishes_changed_partial_ranking_constraints():
    import pandas as pd

    import pyfcirt as fc

    design = {"traits": {"A": ["a", "c"], "B": ["b"]}, "blocks": {"B": ["a", "b", "c"]}}

    def prepare(other):
        responses = fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["P"],
                    "block_id": ["B"],
                    "statement_1": ["a"],
                    "statement_2": [other],
                    "response": [1],
                }
            ),
            format="comparison_long",
        )
        return fc.PreparedData.from_inputs(
            fc.FCInput(design, responses, model=fc.TIRTRank(loading_anchors={"a": 1.0}))
        )

    first, changed = prepare("b"), prepare("c")
    assert first.observed_person_keys == changed.observed_person_keys
    assert first.scoring_batch_identity == prepare("b").scoring_batch_identity
    assert first.scoring_batch_identity != changed.scoring_batch_identity


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("response_format", ["rank", "pick", "mole"])
def test_native_catalog_partitions_complete_orders_without_completing_middle(size, response_format):
    from itertools import permutations

    catalog = encoding.ResponseEncoding().catalog(size, response_format)
    orders = list(permutations(range(1, size + 1)))
    expected = []
    for event in catalog["labels"]:
        expected.append(
            [
                all(value is None or order[pos] == value for pos, value in enumerate(event))
                for order in orders
            ]
        )
    membership = catalog.get("membership", np.eye(len(orders), dtype=bool))
    np.testing.assert_array_equal(membership, expected)
    np.testing.assert_array_equal(np.asarray(expected).sum(axis=0), 1)
    expected_count = (
        len(orders)
        if response_format == "rank"
        else size
        if response_format == "pick"
        else size * (size - 1)
    )
    assert len(expected) == expected_count


@pytest.mark.parametrize("size", [2, 3, 4])
def test_every_recorded_pair_subset_is_an_exact_partition(size):
    from itertools import combinations, permutations

    all_pairs = list(combinations(range(size), 2))
    orders = list(permutations(range(size)))
    cache = encoding.ResponseEncoding()
    full = cache.catalog(size, "rank")
    for count in range(1, len(all_pairs) + 1):
        for pairs in combinations(all_pairs, count):
            catalog = cache.catalog(size, "rank", pairs)
            assert catalog["orders"] is full["orders"]
            assert catalog["contrasts"] is full["contrasts"]
            pick = cache.catalog(size, "pick", pairs)
            assert pick["membership"] is catalog["membership"]
            assert pick["response_format"] == "pick"
            signatures = [
                tuple(int(order.index(a) < order.index(b)) for a, b in pairs) for order in orders
            ]
            expected = [
                [signature == event for signature in signatures] for event in catalog["labels"]
            ]
            np.testing.assert_array_equal(catalog["membership"], expected)
            np.testing.assert_array_equal(np.asarray(expected).sum(axis=0), 1)


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("response_format", ["rank", "pick", "mole"])
@pytest.mark.parametrize("family", ["TIRTRank", "MGPPM", "TwoPLRank", "GGUMRank"])
def test_ranking_prepares_basis_only_for_augmented_observations(size, response_format, family):
    import pandas as pd

    import pyfcirt as fc

    names = [f"S{i}" for i in range(1, size + 1)]
    if response_format == "rank":
        response = tuple(range(1, size + 1))
    elif response_format == "pick":
        response = (1, *([None] * (size - 1)))
    else:
        response = (1, *([None] * (size - 2)), size)
    design = pd.DataFrame(
        {
            "statement_id": names,
            "block_id": "B",
            "trait": "theta",
            "position": range(1, size + 1),
            "keying": 1,
            "location_side": 1,
            "fix_loading": [1.0, *([np.nan] * (size - 1))],
        }
    )
    spec = getattr(fc, family)()
    responses = [response]
    if family == "TIRTRank":
        reversed_positions = tuple(
            None if value is None else size + 1 - value for value in response
        )
        responses += [reversed_positions, response]
    inputs = fc.FCInput(
        design,
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": range(len(responses)), "block_id": "B", "response": responses}
            ),
            format="block_long",
        ),
        model=spec,
        response_format=response_format,
    )
    prepared = fc.PreparedData.from_inputs(inputs)
    (batch,) = prepared.batches
    category = batch.events.labels.index(response)
    np.testing.assert_array_equal(batch.y, [batch.events.labels.index(row) for row in responses])
    np.testing.assert_array_equal(batch.events.orders[0], np.arange(size))
    np.testing.assert_array_equal(batch.events.scores[0], np.arange(size - 1, -1, -1))
    if response_format != "rank":
        assert batch.events.membership[category, 0]
    if family != "TIRTRank":
        assert batch.events.basis is None and batch.events.mask is None
        if size == 4:
            graph = fc.Model(prepared).build()
            observed = graph[batch.response_name]
            np.testing.assert_array_equal(graph.rvs_to_values[observed].eval(), batch.y)
            assert np.isfinite(graph.compile_logp()(graph.initial_point()))
        return
    basis = batch.events.basis[0]
    assert basis.shape == (size - 1, size)
    np.testing.assert_array_equal(basis @ np.ones(size), 0)
    assert np.linalg.matrix_rank(basis) == size - 1
    complete = response_format == "rank" or size == 2 or (response_format == "mole" and size == 3)
    assert (batch.events.mask is None) == complete
    np.testing.assert_array_equal(batch.events.basis[2], basis)
    assert not np.array_equal(batch.events.basis[1], basis)
    if complete:
        np.testing.assert_array_equal(basis @ np.arange(size, 0, -1), 1)
    else:
        np.testing.assert_array_equal(batch.events.mask[0], batch.events.mask[2])


def test_complete_six_statement_rank_does_not_materialize_identity_partition():
    from math import factorial

    catalog = encoding.ResponseEncoding().catalog(6, "rank")
    assert len(catalog["labels"]) == factorial(6)
    assert "membership" not in catalog
    assert catalog["orders"].shape == (factorial(6), 6)


@pytest.mark.parametrize("pairs", [[(0, -1)], [(-1, 1)], [(0, 1), (-1, -1)]])
def test_unit_events_reject_partially_specified_or_mixed_comparisons(pairs):
    import pandas as pd

    from pyfcirt.data.parameters import MeasurementLayout
    from pyfcirt.models.specification import TIRTRank

    rows = pd.DataFrame(pairs, columns=["position_1", "position_2"])
    rows["parent_index"] = np.arange(len(rows))
    rows["response"] = None
    unit = design.UnitRecord(
        channel="fc",
        unit_id="B",
        model=TIRTRank(),
        response_format="rank",
        size=3,
        scale=design.ScaleSpec("none"),
        likelihood_kind="rank",
    )
    with pytest.raises(ValueError, match="cannot mix block events and comparison rows"):
        encoding._unit_events(
            MeasurementLayout(unit, unit.model, (), None),
            rows,
            generate=True,
            encoding=encoding.ResponseEncoding(),
        )


@pytest.mark.parametrize(
    "problem", ["missing", "extra_dimension", "short", "wrong_label", "outside_support"]
)
def test_generated_response_values_must_match_frozen_event_arrays(reference, problem):
    state = reference[0].prepared
    values = xr.Dataset(
        {
            batch.response_name: (
                batch.obs_dim,
                np.zeros(len(state.coords[batch.obs_dim]), dtype=int),
            )
            for batch in state.batches
        }
    )
    first = state.batches[0].response_name
    if problem == "missing":
        values = values.drop_vars(first)
    elif problem == "extra_dimension":
        values[first] = values[first].expand_dims(replicate=[0])
    elif problem == "short":
        (dimension,) = values[first].dims
        values = values.isel({dimension: slice(0, 0)})
    elif problem == "wrong_label":
        (dimension,) = values[first].dims
        values = values.assign_coords({dimension: np.arange(values.sizes[dimension])})
    else:
        values[first].values[0] = 99
    with pytest.raises(ValueError):
        generated_rows(state, values)


def test_decoded_pick_does_not_answer_an_explicitly_refused_comparison():
    source = fc.FCInput(
        "[traits]\nA ~ a c\nB ~ b\n[blocks]\ntriplet ~ a b c",
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p"] * 3,
                    "block_id": ["triplet"] * 3,
                    "statement_1": ["a", "a", "c"],
                    "statement_2": ["b", "c", "b"],
                    "response": [1, 1, None],
                    "status": ["answered", "answered", "refused"],
                }
            ),
            format="comparison_long",
        ),
        model=fc.MGPPM(),
        response_format="pick",
    )
    state = fc.PreparedData.from_inputs(source)
    (batch,) = state.batches
    code = batch.events.labels.index((2, None, None))
    result = prepare_generated(state, xr.Dataset({batch.response_name: (batch.obs_dim, [code])}))
    observed = result.observed_data
    design = result.design_dataset
    assert sorted(observed.response_status.values) == ["answered", "refused"]
    assert design.sizes["obs"] == 1 and design.sizes["observation_source"] == 2
    (encoded,) = result.batches
    assert encoded.events.labels[encoded.y[0]] == (0,)
    refused = int(np.flatnonzero(observed.response_status.values == "refused")[0])
    for side, label in ((1, "c"), (2, "b")):
        position = observed[f"response_source_statement_{side}"].values[refused]
        assert design.statement_label.values[position] == label


@pytest.mark.parametrize(("continuous", "direct"), [(False, False), (False, True), (True, True)])
def test_generated_rows_keep_canonical_values_and_original_pair_direction(continuous, direct):
    source = replace(
        graded_input(0.25 if continuous else "high", beta=continuous),
        design="[traits]\nA~ a\nB~ b\n[blocks]\ngraded ~ a b\nside +~ a\nside -~ b",
    )
    if direct and not continuous:
        source = replace(source, model=fc.GTUM())
    table = pd.DataFrame(
        {
            "person_id": ["p"],
            "block_id": ["graded"],
            "statement_1": ["b"],
            "statement_2": ["a"],
            "response": [0.25 if continuous else "high"],
        }
    )
    state = fc.PreparedData.from_inputs(
        replace(source, responses=fc.ResponseTable(table, format="comparison_long"))
    )
    batch = state.batches[0]
    raw = [0.25] if continuous else [0]
    values = xr.Dataset({batch.response_name: (batch.obs_dim, raw)})
    _, rows = generated_rows(state, values)
    assert rows.native_response.tolist() == [direct]
    assert rows.response.tolist() == (raw if direct else ["low"])
    generated = prepare_generated(state, values)
    assert generated.batches[0].y.tolist() == raw
    assert generated.design_dataset.observation_source_response_row_index.values.tolist() == [0]
    decoded = generated_pair_frame(state, values)
    assert decoded.statement_1.tolist() == ["a"]
    assert decoded.statement_2.tolist() == ["b"]
    assert decoded.source_statement_1.tolist() == ["b"]
    assert decoded.source_statement_2.tolist() == ["a"]
    assert decoded.response.tolist() == [0.75 if continuous else "low"]
    if continuous:
        for raw in ([0.0], [1.0], [np.nan], [np.nextafter(0.0, 1.0)]):
            with pytest.raises(ValueError, match="outside"):
                generated_rows(
                    state,
                    xr.Dataset({batch.response_name: (batch.obs_dim, raw)}),
                )


def test_generated_item_keeps_native_code_and_recorded_nonresponse():
    source = fc.ItemInput(
        pd.DataFrame({"item_id": ["a"], "trait": ["T"]}),
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p1", "p2"], "item_id": ["a", "a"], "response": [3, None]}),
            format="item_long",
        ),
        model=fc.GPCM(),
        categories=(1, 2, 3),
    )
    state = fc.PreparedData.from_inputs(source)
    (batch,) = state.batches
    values = xr.Dataset({batch.response_name: (batch.obs_dim, [2])})
    _, rows = generated_rows(state, values)
    assert rows.native_response.tolist() == [True, False]
    assert rows.response.tolist() == [2, None]
    generated = prepare_generated(state, values)
    assert generated.batches[0].events.labels == (1, 2, 3)
    assert generated.batches[0].y.tolist() == [2]
    assert generated.observed_data.response_status.values.tolist() == ["answered", "missing"]
    assert generated.design_dataset.observation_source_response_row_index.values.tolist() == [0]
