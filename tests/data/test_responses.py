"""Recorded answer validation, declared support and response direction."""

from dataclasses import replace

import pandas as pd
import pymc as pm
import pytest

import pyfcirt as fc
from tests.assertions import assert_same_preparation
from tests.factories.inputs import graded_input, mixed_inputs, pair_input


@pytest.mark.parametrize(
    "response",
    [[], [1], [1, None], [1, 1], [0, 2], [1, 3], [True, 2], 1, [[1, 2]], "[1.5, 2]"],
)
def test_invalid_rank_events_are_rejected_as_recorded(response):
    source = pair_input()
    source.responses.frame.at[0, "response"] = response
    with pytest.raises((TypeError, ValueError)):
        fc.PreparedData.from_inputs(source)


@pytest.mark.parametrize("identifier", [True, "", "  ", None, 1.5])
def test_person_ids_are_explicit_labels(identifier):
    source = mixed_inputs()[1]
    frame = source.responses.frame.astype({"person_id": object}).copy()
    frame.loc[0, "person_id"] = identifier
    with pytest.raises((ValueError, TypeError)):
        fc.PreparedData.from_inputs(
            replace(source, responses=replace(source.responses, frame=frame))
        )


def test_duplicate_answers_and_unknown_units_are_not_repaired():
    source = mixed_inputs()[1]
    for frame in (
        pd.concat([source.responses.frame, source.responses.frame.iloc[:1]]),
        source.responses.frame.assign(item_id="unknown"),
    ):
        with pytest.raises(ValueError):
            fc.PreparedData.from_inputs(
                replace(source, responses=replace(source.responses, frame=frame))
            )


@pytest.mark.parametrize("response", [0.0, 1.0, -0.1, 1.1])
def test_beta_data_rejects_endpoints_and_outside_support(response):
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(graded_input(response, beta=True))


def test_beta_reversed_pair_uses_the_same_unit_interval_support():
    source = replace(
        graded_input(0.25, beta=True),
        model=fc.TIRT(
            link="beta_logit",
            loading_anchors={"a": 1.0, "b": 1.0},
            priors={"response_precision": pm.Gamma.dist(alpha=2, beta=1)},
        ),
    )
    frame = source.responses.frame.assign(statement_1="a", statement_2="b")
    forward = fc.ResponseTable(frame, format="comparison_long")
    reversed_frame = frame.assign(statement_1="b", statement_2="a", response=0.75)
    reverse = replace(forward, frame=reversed_frame)
    expected = fc.PreparedData.from_inputs(replace(source, responses=forward))
    actual = fc.PreparedData.from_inputs(replace(source, responses=reverse))
    assert actual.batches[0].y.tolist() == expected.batches[0].y.tolist()

    # The smallest positive float rounds to an excluded endpoint when reflected.
    rounded = replace(reverse, frame=reversed_frame.assign(response=float.fromhex("0x1p-1074")))
    with pytest.raises(ValueError, match="reversed response cannot be represented"):
        fc.PreparedData.from_inputs(replace(source, responses=rounded))


def test_graded_scale_direction_and_complete_support_are_explicit():
    state = fc.PreparedData.from_inputs(graded_input("equal"))
    unit = state.design.units[0]
    assert unit.scale.categories == ("low", "equal", "high")
    assert unit.scale.higher_prefers == "second"
    assert fc.data_coverage(state, details=True).iloc[0].n_categories == 3
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(graded_input("unknown"))


def test_csv_json_preference_orders_match_in_memory_orders(tmp_path):
    import json

    source = mixed_inputs()[0]
    source.responses.frame["person_id"] = source.responses.frame.person_id.map(str)
    # CSV has one identifier type; use a distinct explicit label for the second person.
    source.responses.frame["person_id"] = source.responses.frame.person_id.astype(str)
    source.responses.frame.loc[3, "person_id"] = "second"
    source.responses.frame["block_id"] = source.responses.frame.block_id.map(str)
    design = {
        "traits": source.design["traits"],
        "blocks": {"pair": ["a", "b"], "triple": ["c", "d", "e"], "quad": ["f", "g", "h", "i"]},
        "keying": source.design["keying"],
    }
    source.responses.frame["block_id"] = source.responses.frame.block_id.replace({"7": "triple"})
    source = replace(
        source,
        design=design,
        blocks={"triple": {"response_format": "pick"}, "quad": {"response_format": "mole"}},
    )
    encoded = source.responses.frame.copy()
    encoded["response"] = encoded.response.map(json.dumps)
    path = tmp_path / "data.csv"
    encoded.to_csv(path, index=False)
    loaded = pd.read_csv(path, dtype={"person_id": str, "block_id": str})
    assert loaded.response.iloc[2] == "[1, null, null, 4]"
    actual = fc.PreparedData.from_inputs(
        replace(source, responses=fc.ResponseTable(loaded, format="block_long"))
    )
    assert_same_preparation(actual, fc.PreparedData.from_inputs(source))
    loaded.loc[0, "response"] = "[1, broken]"
    with pytest.raises(ValueError, match="JSON arrays"):
        fc.PreparedData.from_inputs(
            replace(source, responses=fc.ResponseTable(loaded, format="block_long"))
        )


@pytest.mark.parametrize("response", [0.5, 2])
def test_absent_response_format_does_not_infer_a_different_scale_from_values(response):
    source = pair_input(response_format=None)
    frame = source.responses.frame.assign(response=[response])
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(
            replace(source, responses=replace(source.responses, frame=frame))
        )


def test_beta_comparisons_still_require_an_explicit_scale():
    source = graded_input(0.5, beta=True)
    with pytest.raises(ValueError, match="scale"):
        fc.PreparedData.from_inputs(replace(source, scale=None))


@pytest.mark.parametrize("response", ["0", "low", True, 0.5])
def test_item_responses_require_integer_codes_from_declared_support(response):
    source = mixed_inputs()[1]
    frame = source.responses.frame.astype({"response": object}).copy()
    frame.loc[2, "response"] = response
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(
            replace(source, responses=replace(source.responses, frame=frame))
        )
