"""Typed measurement labels, pair membership and category display."""

import numpy as np
import pandas as pd
import pytest

import pyfcirt as fc
from tests.factories.samples import attach_stored_draws


@pytest.mark.parametrize("members", [("d", "e", "f"), ("c", "d", "a")])
@pytest.mark.parametrize("response_format", ["rank", "pick", "mole", None])
@pytest.mark.filterwarnings("ignore:^Statements without observed comparisons:UserWarning")
def test_pair_labels_resolve_each_block_membership(members, response_format):
    blocks = {"B1": ["a", "b", "c"], "B2": list(members)}
    statements = list(dict.fromkeys([*blocks["B1"], *blocks["B2"]]))
    responses = {"rank": [1, 2, 3], "pick": [1, None, None], "mole": [1, None, 3]}
    rows = (
        pd.DataFrame(
            [(1, block, values[0], values[1], 1) for block, values in blocks.items()],
            columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
        )
        if response_format is None
        else pd.DataFrame(
            {
                "person_id": [1, 1],
                "block_id": list(blocks),
                "response": [responses[response_format]] * 2,
            }
        )
    )
    source = fc.FCInput(
        {"traits": {"A": statements}, "blocks": blocks},
        fc.ResponseTable(
            rows, format="comparison_long" if response_format is None else "block_long"
        ),
        model="TIRT",
        response_format=response_format,
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    layouts = [p for p in model.prepared.parameters.layouts.values() if p.kind == "threshold"]
    attach_stored_draws(model, layouts, {"threshold": np.zeros((2, 12, *layouts[0].shape))})
    result = fc.coef(model, var_names="threshold", kind="stats")
    for block, (first, second, third) in blocks.items():
        assert result.xs(block, level="unit").index.get_level_values("pair").tolist() == [
            f"{first} > {second}",
            f"{first} > {third}",
            f"{second} > {third}",
        ]


@pytest.mark.parametrize("categories", [(1, "1", "'1'"), (1, "1", "'1'", '"1"')])
def test_response_display_labels_do_not_merge_cascading_collisions(categories):
    responses = [value for count, value in enumerate(categories, 1) for _ in range(count)]
    source = fc.FCInput(
        {"traits": {"A": ["a"], "B": ["b"]}, "blocks": {"pair": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": range(len(responses)),
                    "block_id": "pair",
                    "response": responses,
                }
            ),
            format="block_long",
        ),
        model=fc.TIRT(loading_anchors={"a": 1.0, "b": 1.0}),
        response_format=None,
        scale=fc.CategoryScale(categories),
    )
    state = fc.PreparedData.from_inputs(source)
    long = fc.response_data(state)
    summary = fc.response_counts(long)
    assert summary.category.tolist() == list(categories)
    assert summary.category_label.is_unique
    assert summary["count"].tolist() == list(range(1, len(categories) + 1))
    np.testing.assert_allclose(summary.proportion, summary["count"] / len(responses))
    assert long.category_label.nunique() == len(categories)


def test_graded_dyad_display_projects_whole_block_to_its_single_pair():
    source = fc.FCInput(
        {"traits": {"A": [11], "B": [7]}, "blocks": {"B": [11, 7]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p"], "block_id": ["B"], "response": [4]}),
            format="block_long",
        ),
        model="MGPPM",
        response_format=None,
        scale=fc.CategoryScale((0, 1, 2, 3, 4)),
    )
    prepared = fc.PreparedData.from_inputs(source)
    assert prepared.observations.index.pair.tolist() == [-1]
    display = fc.response_data(prepared, representation="pairwise")
    assert display.pair.tolist() == [(11, 7)]
    assert display.category.tolist() == [4]


@pytest.mark.parametrize("model", ["TIRT", "TIRTRank", "MGPPM"])
def test_rank_categories_recover_from_object_typed_comparisons(model):
    frame = pd.DataFrame(
        [
            (person, "B", first, second, bit)
            for person, bits in [("p1", [1, 1, 1]), ("p2", [0, 0, 0]), ("p3", [1, None, 1])]
            for (first, second), bit in zip([("a", "b"), ("a", "c"), ("b", "c")], bits, strict=True)
        ],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
        dtype=object,
    )
    source = fc.FCInput(
        {"traits": {"A": ["a", "c"], "B": ["b"]}, "blocks": {"B": ["a", "b", "c"]}},
        fc.ResponseTable(frame, format="comparison_long"),
        model=model,
        response_format="rank",
    )
    prepared = fc.PreparedData.from_inputs(source)
    categories = fc.response_data(prepared, representation="categories").set_index("person")
    assert categories.loc["p1", "category"] == ("a", "b", "c")
    assert categories.loc["p2", "category"] == ("c", "b", "a")
    assert categories.loc["p3", "category"] == ("a", "b", "c")
    assert "pair" not in categories
    pd.testing.assert_frame_equal(source.responses.frame, frame)


@pytest.mark.parametrize("categories", [(0, 1, 2), (1, 2, 3)])
def test_compact_measurement_labels_keep_declared_integer_categories_distinct(categories):
    source = fc.ItemInput(
        {"traits": {"A": ["item"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": range(3),
                    "item_id": "item",
                    "response": list(categories),
                }
            ),
            format="item_long",
        ),
        model="GPCM",
        categories=categories,
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    layout = next(
        p for p in model.prepared.parameters.layouts.values() if p.kind == "category_intercept"
    )
    values = np.broadcast_to(np.linspace(0.3, 1.4, 24).reshape(2, 12, 1), (2, 12, *layout.shape))
    attach_stored_draws(model, [layout], {"category_intercept": values})
    result = fc.coef(model, var_names=[layout.kind], kind="stats")
    assert len(result) == 3 and result.index.is_unique
    assert result.index.get_level_values("parameter").tolist() == ["category_intercept"] * 3
    assert result.index.get_level_values("category").tolist() == list(categories)
    assert result.attrs["channel"] == "items" and result.attrs["model_response_format"] == "GPCM"
    assert layout.kind in model.idata["posterior"]


@pytest.mark.parametrize(
    ("value", "label"),
    [((None, None), ""), ((None, "A"), "A (worst)"), (("A", None), "A (best)")],
)
def test_response_label_formats_partial_best_worst_choices(value, label):
    from pyfcirt.analysis.labels import response_label

    assert response_label(value) == label
