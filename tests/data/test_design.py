"""Design membership, typed entity identities and frozen group alignment."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.common.validation import align_rows
from pyfcirt.data.design import apply_groups, fit_groups
from tests.assertions import assert_same_preparation, runtime_snapshot
from tests.factories.inputs import fixed_tirt_design, mixed_inputs, pair_input, ranking_input


@pytest.mark.parametrize("people", [(101, "102"), (True, 102), (None, 102)])
def test_invalid_identifier_columns_fail_during_preparation(people):
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(ranking_input(people=people))


def test_ids_can_differ_between_entity_domains():
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    assert model.prepared.coords["person"].tolist() == [101, 102]
    assert model.prepared.coords["block"].tolist() == ["B1"]


@pytest.mark.parametrize(
    "options, error",
    [
        ({"group": "person_id"}, ValueError),
        ({"regression_by_group": 1}, TypeError),
        ({"regression_by_group": True}, ValueError),
        ({"reference_group": "A"}, ValueError),
        ({"theta_residual_scale": "free"}, ValueError),
        ({"theta_residual_scale": "group"}, ValueError),
        ({"group": "school", "reference_group": "absent"}, ValueError),
    ],
)
def test_group_recipe_options_fail_before_encoding(options, error):
    people = pd.DataFrame({"person_id": [1, 2], "school": ["A", "B"]})
    with pytest.raises(error):
        fit_groups(people, [1, 2], fc.PopulationSpec(**options))


@pytest.mark.parametrize("problem", ["empty", "duplicate", "no_data", "ids", "missing", "group"])
def test_group_alignment_does_not_invent_people_or_group_labels(problem):
    people = pd.DataFrame({"person_id": [1, 2], "school": ["A", "B"]})
    ids = [1, 2]
    if problem == "empty":
        ids = []
    elif problem == "duplicate":
        ids = [1, 1]
    elif problem == "no_data":
        people = None
    elif problem == "ids":
        people.loc[1, "person_id"] = 1
    elif problem == "missing":
        ids = [1, 3]
    else:
        people.loc[1, "school"] = None
    with pytest.raises(ValueError):
        fit_groups(people, ids, fc.PopulationSpec(group="school"))


@pytest.mark.parametrize("groups", [("A", "B", "unused"), (2**80, 2**80 + 1, 2**80 + 2)])
def test_group_recipe_uses_training_order_and_replays_custom_ids(groups):
    first, reference, unseen = groups
    people = pd.DataFrame({"person_id": [2, 1, 9], "school": [reference, first, unseen]})
    population = fc.PopulationSpec(group="school", reference_group=reference)
    recipe, index, _ = fit_groups(people, [1, 2], population)
    assert recipe.groups == (first, reference)
    assert recipe.reference_group == reference
    np.testing.assert_array_equal(index, [0, 1])
    new = pd.DataFrame({"pid": [7], "school": [reference]})
    positions, identities = align_rows(new, new[["pid"]], ("pid",), "person_data")
    np.testing.assert_array_equal(apply_groups(recipe, new, positions, identities), [1])
    with pytest.raises(ValueError, match="Unknown population groups"):
        apply_groups(recipe, new.assign(school=unseen), positions, identities)
    ungrouped, index, _ = fit_groups(
        pd.DataFrame({"person_id": [2, 1]}), [1, 2], fc.PopulationSpec()
    )
    assert ungrouped.groups == ()
    np.testing.assert_array_equal(index, [0, 0])


@pytest.mark.parametrize(
    "design",
    [
        3,
        {"traits": {"A": ["a"]}},
        {"traits": {}, "blocks": {"pair": ["a", "b"]}},
        {"traits": {"A": []}, "blocks": {"pair": ["a", "b"]}},
        {"traits": {"A": "a"}, "blocks": {"pair": ["a", "b"]}},
        {"traits": {"A": [["a"]]}, "blocks": {"pair": ["a", "b"]}},
        {"traits": {"A": ["a"], "B": ["a"]}, "blocks": {"pair": ["a", "b"]}},
        {"traits": {"A": ["a", "b"]}, "blocks": {}},
        {"traits": {"A": ["a", "b"]}, "blocks": {"pair": ["a"]}},
        {"traits": {"A": ["a"]}, "blocks": {"pair": ["a", "b"]}},
        {"traits": {"A": ["a", "b"]}, "blocks": {"pair": ["a", "b"]}, "keying": []},
        {"traits": {"A": ["a", "b"]}, "blocks": {"pair": ["a", "b"]}, "keying": {"c": -1}},
    ],
)
def test_design_mapping_errors_are_reported_before_layout(design):
    with pytest.raises((TypeError, ValueError)):
        fc.PreparedData.from_inputs(replace(pair_input(), design=design))


@pytest.mark.parametrize(
    "change",
    [
        {"position": [1, 1]},
        {"position": [1.5, 2]},
        {"keying": [1, 0]},
        {"statement_id": ["a", "a"]},
        {"location_side": [2, 0]},
        {"fix_loading": [True, 1.0]},
        {"block_type": ["MGPPM", "MGPPM"]},
        {"model": [fc.MGPPM(), fc.TwoPLRank()]},
    ],
)
def test_dataframe_design_errors_have_no_automatic_repair(change):
    design = fixed_tirt_design().drop(columns=["fix_loading", "fix_var"]).assign(**change)
    source = pair_input()
    responses = source.responses.frame.assign(block_id="b")
    with pytest.raises((TypeError, ValueError)):
        fc.PreparedData.from_inputs(
            replace(source, design=design, responses=replace(source.responses, frame=responses))
        )


@pytest.mark.parametrize("value", ["not numeric", True, float("inf"), [1]])
def test_statement_feature_values_must_be_supported_scalars(value):
    source = pair_input()
    features = pd.DataFrame({"statement_id": ["a"], "feature": [value]})
    if isinstance(value, (str, bool)):
        state = fc.PreparedData.from_inputs(replace(source, statement_features=features))
        values = state.design.statement_features["feature"]
        assert values[0] == value and pd.isna(values[1])
    else:
        with pytest.raises(ValueError):
            fc.PreparedData.from_inputs(replace(source, statement_features=features))


def test_statement_features_preserve_scalars_and_distinguish_absent_values():
    import numpy as np

    source = mixed_inputs()[0]
    features = pd.DataFrame(
        {
            "statement_id": list("abcdefghi"),
            7: [np.float32(2), np.int64(3), None, pd.NA, np.nan, "4", np.bool_(True), 0.0, -1.0],
        },
        dtype=object,
    )
    state = fc.PreparedData.from_inputs(replace(source, statement_features=features))
    assert state.design.statement_features[7].tolist() == [
        2.0,
        3,
        None,
        None,
        None,
        "4",
        True,
        0.0,
        -1.0,
    ]
    for bad in (
        features.rename(columns={7: 1.5}),
        pd.concat([features, features.iloc[:1]]),
        features.assign(statement_id="unknown"),
    ):
        with pytest.raises(ValueError):
            fc.PreparedData.from_inputs(replace(source, statement_features=bad))


def test_shared_design_values_must_be_consistent_across_blocks():
    source = pair_input()
    design = fixed_tirt_design().drop(columns=["fix_var"]).assign(block_id="pair")
    second = design.assign(block_id="other")
    for column, value in (
        ("trait", "C"),
        ("keying", -1),
        ("text", "different"),
        ("fix_loading", 2.0),
    ):
        first = design.copy()
        other = second.copy()
        if column == "text":
            first[column] = "original"
            other[column] = "original"
        other.loc[0, column] = value
        with pytest.raises(ValueError, match="Conflicting|conflicting"):
            fc.PreparedData.from_inputs(replace(source, design=pd.concat([first, other])))
    with pytest.raises(ValueError, match="at least one unit"):
        fc.PreparedData.from_inputs(replace(source, design=design.iloc[:0]))
    items = mixed_inputs()[1]
    duplicate = pd.DataFrame({"item_id": [7, 7], "trait": ["A", "A"]})
    with pytest.raises(ValueError, match="Duplicate item/trait"):
        fc.PreparedData.from_inputs(replace(items, design=duplicate, items={}))


def test_item_fixed_loadings_reject_nonreal_values_and_one_pl_conflicts():
    items = mixed_inputs()[1]
    for value in (True, "1", -1.0, float("inf")):
        design = pd.DataFrame({"item_id": [7], "trait": ["A"], "fix_loading": [value]})
        source = replace(
            items,
            design=design,
            items={},
            model=fc.DichotomousIRT(kind="1PL"),
            responses=replace(items.responses, frame=items.responses.frame.iloc[:2]),
        )
        with pytest.raises(ValueError):
            fc.PreparedData.from_inputs(source)


def test_mixed_catalog_is_typed_complete_and_detached():
    inputs = mixed_inputs()
    state = fc.PreparedData.from_inputs(inputs)
    frozen = runtime_snapshot(state)
    inputs[0].responses.frame.at[0, "response"][0] = 2
    xr.testing.assert_identical(runtime_snapshot(state), frozen)
    c = state.design_dataset
    assert c.person.values.tolist() == [1, 2]
    assert c.block.values.tolist() == ["pair", "7", "quad"]
    assert c.item.values.tolist() == ["pair", "ordinal"]
    assert [u.response_format for u in state.design.units] == ["rank", "pick", "mole", None, None]
    assert all(
        batch.events.response_format is None
        for batch in state.batches
        if c.unit_channel.values[batch.unit_index] == "items"
    )
    assert "posterior" not in state.result_metadata
    assert fc.Model(state).prepared is state


def test_dataframe_fixed_loading_and_residual_declarations_are_frozen():
    import numpy as np

    design = fixed_tirt_design()
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": ["p"], "block_id": ["b"], "response": [[1, 2]]}),
        format="block_long",
    )
    state = fc.PreparedData.from_inputs(fc.FCInput(design, responses, model=fc.TIRT()))
    layouts = state.parameters.layouts
    for key, expected in (("loading", [1.0, 1.2]), ("residual_variance", [0.5, 0.8])):
        layout = layouts[key]
        assert len(layout.free_flat) == 0
        np.testing.assert_array_equal(layout.fixed.ravel(), expected)
    with pytest.raises(ValueError, match="conflicting loading anchors"):
        fc.PreparedData.from_inputs(
            fc.FCInput(design, responses, model=fc.TIRT(loading_anchors={"a": 2.0}))
        )


@pytest.mark.parametrize(
    "column,value",
    [("fix_loading", -1.0), ("fix_loading", float("inf")), ("fix_var", 0.0), ("fix_var", -1.0)],
)
def test_invalid_dataframe_fixed_parameter_domains_fail_before_graph(column, value):
    design = fixed_tirt_design()
    design.loc[0, column] = value
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": ["p"], "block_id": ["b"], "response": [[1, 2]]}),
        format="block_long",
    )
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(fc.FCInput(design, responses, model=fc.TIRT()))


def test_item_dataframe_fixed_active_loadings_are_frozen():
    import numpy as np

    design = pd.DataFrame(
        {"item_id": ["shared", "shared"], "trait": ["A", "B"], "fix_loading": [1.0, 0.7]}
    )
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": ["p"], "item_id": ["shared"], "response": [1]}),
        format="item_long",
    )
    state = fc.PreparedData.from_inputs(fc.ItemInput(design, responses))
    loading = state.parameters.layouts["loading"]
    assert len(loading.free_flat) == 0
    np.testing.assert_array_equal(loading.fixed.ravel(), [1.0, 0.7])


def test_two_trait_tirt_pair_error_names_documented_anchor_inputs():
    design = {
        "traits": {"agency": ["left"], "communion": ["right"]},
        "blocks": {"pair": ["left", "right"]},
    }
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": ["person"], "block_id": ["pair"], "response": [[1, 2]]}),
        format="block_long",
    )
    with pytest.raises(ValueError, match="loading_anchors=.*fix_loading"):
        fc.PreparedData.from_inputs(fc.FCInput(design, responses, model=fc.TIRT()))
    point = fc.TIRT(loading_anchors={"left": 1.0, "right": 1.0})
    prepared = fc.PreparedData.from_inputs(fc.FCInput(design, responses, model=point))
    assert fc.data_coverage(prepared).index.tolist() == ["TIRT / rank"]


@pytest.mark.parametrize(
    "declarations",
    [
        (
            fc.TIRT(loading_anchors={"a": 1.0, "b": 1.0}),
            fc.TIRT(loading_anchors={"a": 2.0, "b": 1.0}),
        ),
        (fc.MGPPM(reference_statements=("a",)), fc.MGPPM(reference_statements=("b",))),
        (
            fc.MGPPM(priors={"ranking_intercept": pm.Normal.dist(sigma=1)}),
            fc.MGPPM(priors={"ranking_intercept": pm.Normal.dist(sigma=2)}),
        ),
        (fc.TIRT(link="probit"), fc.TIRT(link="logit")),
    ],
)
def test_inline_model_conflicts_compare_complete_declarations_in_both_row_orders(declarations):
    source = pair_input()
    frame = pd.DataFrame(
        {
            "block_id": ["pair", "pair"],
            "position": [1, 2],
            "statement_id": ["a", "b"],
            "trait": ["A", "B"],
            "keying": [1, 1],
            "model": declarations,
        }
    )
    for design in (frame, frame.iloc[::-1]):
        with pytest.raises(ValueError, match="conflicting model declarations"):
            fc.PreparedData.from_inputs(replace(source, design=design))


def test_equivalent_native_inline_priors_are_compared_by_law_not_rv_identity():
    frame = pd.DataFrame(
        {
            "block_id": ["pair", "pair"],
            "position": [1, 2],
            "statement_id": ["a", "b"],
            "trait": ["A", "B"],
            "keying": [1, 1],
            "model": [
                fc.MGPPM(
                    reference_statements=("a",),
                    priors={"ranking_intercept": pm.Normal.dist(sigma=2)},
                )
                for _ in range(2)
            ],
        }
    )
    first = fc.PreparedData.from_inputs(replace(pair_input(), design=frame))
    second = fc.PreparedData.from_inputs(replace(pair_input(), design=frame.iloc[::-1]))
    assert_same_preparation(first, second)
