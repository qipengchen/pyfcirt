"""Observed responses and coverage before fitting."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from tests.assertions import runtime_snapshot
from tests.factories.inputs import mixed_model


def test_data_summary_without_posterior_or_graph(graph_builds):
    model = mixed_model()
    before = model.idata.copy(deep=True)
    summary = fc.data_coverage(model)
    pd.testing.assert_frame_equal(summary, fc.data_coverage(model))
    assert summary.index.name == "model_response_format"
    assert summary.loc["MGPPM / pick", "n_blocks"] == 1
    blocks = fc.data_coverage(model, by="block", details=True)
    items = fc.data_coverage(model, by="item", details=True)
    assert blocks.index.name == "block" and items.index.name == "item"
    assert blocks.loc["7", "model_response_format"] == "MGPPM / pick"
    assert blocks.loc["7", "n_answered"] == 1
    assert blocks.loc["7", "n_response_categories"] == 3
    assert blocks.loc["quad", "n_response_categories"] == 12
    assert blocks.loc["pair", "n_obs"] == 2
    assert items.loc["ordinal", "n_categories"] == 3
    assert items.loc["pair", "model_response_format"] == "DichotomousIRT"
    assert items.loc["pair", "link"] == "logit"
    assert pd.isna(items.loc["ordinal", "link"])
    assert list(items.columns[:4]) == [
        "model_response_format",
        "link",
        "n_categories",
        "n_response_categories",
    ]
    text = model.summary()
    assert "Population:" in text and "fixed=" in text
    assert "X @" not in text
    assert "DichotomousIRT" in text and "MGPPM / pick" in text
    assert "r_hat" not in text and "hdi95" not in text
    xr.testing.assert_identical(model.idata, before)
    graph_builds.assert_not_called()


def test_data_summary_separates_declared_answers_and_fitted_factor_support():
    import pymc as pm

    units = {"pairwise": 3, "unanswered": 3, "joint": 3, "continuous": 2}
    design = pd.DataFrame(
        [
            (block, f"{block}{position}", position, 1.0 if position == 1 else np.nan)
            for block, size in units.items()
            for position in range(1, size + 1)
        ],
        columns=["block_id", "statement_id", "position", "fix_loading"],
    ).assign(trait="A", keying=1)
    responses = pd.DataFrame(
        [
            (person, block, f"{block}{a}", f"{block}{b}", answer)
            for person, block, pairs, answer in (
                (1, "pairwise", [(1, 2), (1, 3), (2, 3)], 1),
                (1, "joint", [(1, 2)], 1),
                (2, "joint", [(1, 2), (1, 3), (2, 3)], 1),
                (1, "continuous", [(1, 2)], 0.75),
            )
            for a, b in pairs
        ],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
    )
    inputs = fc.FCInput(
        design,
        fc.ResponseTable(responses, format="comparison_long"),
        model="TIRT",
        blocks={
            "joint": {"model": "MGPPM"},
            "continuous": {
                "model": fc.TIRT(
                    link="beta_probit", priors={"response_precision": pm.HalfNormal.dist()}
                ),
                "response_format": None,
                "scale": fc.UnitIntervalScale(),
            },
        },
    )
    with pytest.warns(UserWarning, match="Statements without observed comparisons"):
        prepared = fc.PreparedData.from_inputs(inputs)
    summary = fc.data_coverage(prepared, by="block", details=True)
    assert summary.n_obs.to_dict() == {"pairwise": 3, "unanswered": 0, "joint": 2, "continuous": 1}
    assert summary.n_categories.iloc[:3].tolist() == [2, 2, (2, 6)]
    assert summary.n_response_categories.iloc[:3].tolist() == [6, 6, 6]
    assert pd.isna(summary.loc["continuous", "n_response_categories"])
    assert pd.isna(summary.loc["continuous", "n_categories"])


def test_grouped_counts_deduplicate_people_and_preserve_recorded_statuses():
    data = fc.ItemInput(
        {"traits": {"A": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": [1, 1, 2], "item_id": ["a", "b", "a"], "response": [0, 1, 1]}
            ),
            format="item_long",
        ),
        administration=pd.DataFrame(
            {
                "person_id": [1, 1, 2, 2, 3, 4],
                "item_id": ["a", "b", "a", "b", "b", "b"],
                "status": [
                    "answered",
                    "answered",
                    "answered",
                    "missing",
                    "refused",
                    "not_administered",
                ],
            }
        ),
    )
    model = fc.Model(fc.PreparedData.from_inputs(data))
    row = fc.data_coverage(model, details=True).loc["DichotomousIRT"]
    assert row.n_items == 2 and row.n_persons == 4
    assert row.n_answered == 3 and row.n_missing == 1
    assert row.n_refused == 1 and row.n_not_administered == 1 and row.n_obs == 3
    assert fc.data_coverage(model, by="block").empty
    assert fc.data_coverage(model, by="block").index.name == "block"
    with pytest.raises(ValueError, match="by must"):
        fc.data_coverage(model, by="unknown")


def test_generation_summary_retains_unknown_answers_and_absent_channel():
    data = fc.ItemInput(
        {"traits": {"A": ["a"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1], "item_id": ["a"], "response": [None]}),
            format="item_schedule",
        ),
        administration=pd.DataFrame({"person_id": [1], "item_id": ["a"], "status": ["scheduled"]}),
    )
    state = fc.PreparedData.from_inputs(data, purpose="generate")
    result = fc.data_coverage(state, details=True)
    assert result.n_persons.tolist() == [1] and result.n_obs.tolist() == [0]
    assert result[["n_answered", "n_missing", "n_refused", "n_not_administered"]].isna().all().all()
    assert fc.data_coverage(state, by="block", details=True).empty


@pytest.mark.parametrize("first_id", [1, 2**53])
def test_response_tables_preserve_integer_ids_across_fc_and_items(first_id):
    ids = [first_id, first_id + 1]
    fc_input = fc.FCInput(
        {"traits": {"A": ["a", "b", "c", "d"]}, "blocks": {ids[0]: ["a", "b"], ids[1]: ["c", "d"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p1", "p2", "p3"] * 2,
                    "block_id": np.repeat(ids, 3),
                    "response": [[1, 2], [1, 2], [2, 1], [1, 2], [2, 1], [2, 1]],
                }
            ),
            format="block_long",
        ),
        model="TIRT",
    )
    item_input = fc.ItemInput(
        {"traits": {"A": ids}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p1", "p2", "p3"] * 2,
                    "item_id": np.repeat(ids, 3),
                    "response": [1, 1, 0, 1, 0, 0],
                }
            ),
            format="item_long",
        ),
    )
    state = fc.PreparedData.from_inputs((fc_input, item_input))

    before = runtime_snapshot(state)
    long = fc.response_data(state)
    summary = fc.response_counts(long)
    for axis in ("block", "item"):
        selected = long.loc[long[axis].notna()]
        assert selected[axis].drop_duplicates().tolist() == ids
        assert selected[f"{axis}_label"].drop_duplicates().tolist() == list(map(str, ids))
        counts = summary.loc[summary[axis].notna()].set_index([axis, "category"])
        assert len(counts) == 4
        for index, unit_id in enumerate(ids):
            assert counts.loc[(unit_id, 1), "count"] == 2 - index
            assert counts.loc[(unit_id, 1), "n_valid"] == 3
            assert counts.loc[(unit_id, 1), "proportion"] == pytest.approx((2 - index) / 3)
    xr.testing.assert_identical(runtime_snapshot(state), before)
