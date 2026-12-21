"""Identification, statement sharing and concrete model constraints."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.inputs import generated_pair_frame, pair_input


@pytest.mark.parametrize("model", [fc.TIRT(), fc.TIRTRank()])
@pytest.mark.parametrize("connected", [False, True])
def test_unobserved_statement_warning_preserves_the_design_and_references(model, connected):
    import warnings

    design = pd.DataFrame(
        dict(
            block_id=["b"] * 3,
            position=[1, 2, 3],
            statement_id=["S1", "S2", "S3"],
            trait=["A", "B", "C"],
            keying=[1] * 3,
        )
    )
    pairs = [("S2", "S3")] + ([("S1", "S2")] if connected else [])
    answers = pd.DataFrame(
        [("p", "b", first, second, 1) for first, second in pairs],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        state = fc.PreparedData.from_inputs(
            fc.FCInput(design, fc.ResponseTable(answers, format="comparison_long"), model=model)
        )
    notices = [w for w in recorded if "Statements without observed comparisons" in str(w.message)]
    assert bool(notices) == (not connected)
    if notices:
        assert "['S1']" in str(notices[0].message)
        assert "Remove unused entries" in str(notices[0].message)
    layout = state.parameters.layouts["residual_variance"]
    np.testing.assert_array_equal(layout.fixed_flat, [0])
    np.testing.assert_array_equal(layout.fixed, [0.5, np.nan, np.nan])


def test_explicit_references_do_not_hide_an_unobserved_statement():
    import warnings

    design = pd.DataFrame(
        dict(
            block_id=["b"] * 3,
            position=[1, 2, 3],
            statement_id=["S1", "S2", "S3"],
            trait=["A", "B", "C"],
            keying=[1] * 3,
            fix_var=[np.nan, 0.5, np.nan],
        )
    )
    answers = pd.DataFrame(
        dict(person_id=["p"], block_id=["b"], statement_1=["S2"], statement_2=["S3"], response=[1])
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        fc.PreparedData.from_inputs(
            fc.FCInput(
                design,
                fc.ResponseTable(answers, format="comparison_long"),
                model=fc.TIRTRank(reference_statements=("S2",)),
            )
        )
    assert any(
        "Statements without observed comparisons: ['S1']" in str(w.message) for w in recorded
    )


def test_a_statement_observed_in_another_block_is_not_reported_for_deletion():
    import warnings

    design = pd.DataFrame(
        dict(
            block_id=["b1"] * 3 + ["b2"] * 3,
            position=[1, 2, 3] * 2,
            statement_id=["S1", "S2", "S3", "S1", "S4", "S5"],
            trait=["A", "B", "C", "A", "B", "C"],
            keying=[1] * 6,
        )
    )
    answers = pd.DataFrame(
        [("p", "b1", "S2", "S3", 1), ("p", "b2", "S1", "S4", 1), ("p", "b2", "S4", "S5", 1)],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
    )
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        fc.PreparedData.from_inputs(
            fc.FCInput(
                design,
                fc.ResponseTable(answers, format="comparison_long"),
                model=fc.TIRTRank(),
            )
        )
    assert not any("Statements without observed comparisons" in str(w.message) for w in recorded)


@pytest.mark.parametrize(
    "model",
    [
        fc.MGPPM(reference_statements=("unknown",)),
        fc.MGPPM(reference_statements=("a", "b")),
        fc.TIRT(loading_anchors={"unknown": 1.0}),
        fc.TIRT(loading_anchors={"a": -1.0}),
        fc.TIRT(loading_anchors={"a": float("inf")}),
    ],
)
def test_identification_declarations_must_refer_to_valid_statements(model):
    with pytest.raises(ValueError):
        fc.PreparedData.from_inputs(pair_input(model=model))


def test_same_trait_tirt_anchor_and_theta_residual_scale_rules_are_explicit():
    source = pair_input(model=fc.TIRT())
    source = replace(source, design={"traits": {"A": ["a", "b"]}, "blocks": {"pair": ["a", "b"]}})
    prepared = fc.PreparedData.from_inputs(source)
    layouts = prepared.parameters.layouts
    np.testing.assert_array_equal(layouts["loading"].fixed, [1.0, np.nan])
    np.testing.assert_array_equal(layouts["residual_variance"].fixed, [0.5, 0.5])
    for model in (fc.MGPPM(), fc.TIRTRank()):
        with pytest.raises(ValueError, match="loading anchor"):
            fc.PreparedData.from_inputs(replace(source, model=model))
    fixed = fc.PreparedData.from_inputs(replace(source, model=fc.TIRT(residuals="fixed")))
    assert fixed.parameters.layouts["residual_variance"].fixed.tolist() == [0.5, 0.5]


def test_mixed_rank_and_graded_shared_statements_require_compatible_priors():
    source = fc.FCInput(
        "[traits]\nA~ a c\nB~ b\n[blocks]\nrank ~ a b\ngraded ~ b c",
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p", "p"],
                    "block_id": ["rank", "graded"],
                    "response": [[1, 2], "equal"],
                }
            ),
            format="block_long",
        ),
        blocks={
            "graded": {"response_format": None, "scale": fc.CategoryScale(("low", "equal", "high"))}
        },
    )
    prepared = fc.PreparedData.from_inputs(source)
    (intercept,) = prepared.parameters.blocks_by_kind["statement_intercept"]
    assert intercept.prior_role_index.tolist() == [
        "ranking_intercept",
        "graded_intercept",
    ]
    with pytest.raises(ValueError, match="matching intercept priors"):
        fc.PreparedData.from_inputs(
            replace(
                source,
                model=fc.MGPPM(priors={"ranking_intercept": pm.Normal.dist(mu=0, sigma=1)}),
            )
        )


@pytest.mark.parametrize("model", [fc.DichotomousIRT(kind="1PL"), fc.DichotomousIRT(kind="2PL")])
def test_group_mean_directions_are_observed_by_item_measurements(model):
    source = fc.ItemInput(
        {"traits": {"A": ["a"], "B": ["b"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p", "q"], "item_id": ["a", "b"], "response": [1, 0]}),
            format="item_long",
        ),
        model=model,
    )
    state = fc.PreparedData.from_inputs(
        source,
        population=fc.PopulationSpec(group="cohort", reference_group="first"),
        person_data=pd.DataFrame({"person_id": ["p", "q"], "cohort": ["first", "second"]}),
    )
    assert state.design_dataset.population_group.values.tolist() == ["first", "second"]


@pytest.mark.parametrize("traits", [1, 2])
@pytest.mark.parametrize("grouped,scale", [(False, "unit"), (True, "unit"), (True, "group")])
def test_population_templates_keep_reference_labels_and_scoring_conditions(traits, grouped, scale):
    source = fc.ItemInput(
        {"traits": {f"T{i}": [f"I{i}"] for i in range(traits)}},
        fc.ResponseTable(
            pd.DataFrame(
                [(person, f"I{i}", i % 2) for person in ("p", "q") for i in range(traits)],
                columns=["person_id", "item_id", "response"],
            ),
            format="item_long",
        ),
    )
    prepared = fc.PreparedData.from_inputs(
        source,
        population=fc.PopulationSpec(
            group="site" if grouped else None,
            reference_group="reference" if grouped else None,
            theta_residual_scale=scale,
        ),
        person_data=pd.DataFrame({"person_id": ["p", "q"], "site": ["other", "reference"]}),
    )
    layouts = prepared.parameters.layouts
    matrix_shape = (2, traits, traits) if grouped else (traits, traits)
    correlation = np.full(matrix_shape, np.nan)
    covariance = np.full(matrix_shape, np.nan)
    diagonal = np.arange(traits)
    correlation[..., diagonal, diagonal] = 1.0
    if grouped and scale == "group":
        covariance[1, diagonal, diagonal] = 1.0
    else:
        covariance[..., diagonal, diagonal] = 1.0
    means = np.zeros((2 if grouped else 1, traits))
    sd = np.ones_like(means)
    if grouped:
        means[0] = np.nan
        if scale == "group":
            sd[0] = np.nan
    for key, expected in (
        ("trait_correlation", correlation),
        ("population_mean", means),
        ("population_sd", sd),
        ("covariance", covariance),
    ):
        np.testing.assert_array_equal(layouts[key].fixed, expected)
        np.testing.assert_array_equal(layouts[key].fixed_source, "identification")
        assert layouts[key].fixed_for_scoring == (key in {"population_mean", "covariance"})
    assert (
        next(
            block for block in prepared.parameters.population.blocks if block.kind == "covariance"
        ).prior_role
        is None
    )
    assert set(prepared.parameters.population.specification.priors) == (
        ({"trait_correlation"} if traits > 1 else set())
        | ({"population_mean"} if grouped else set())
        | ({"population_sd"} if grouped and scale == "group" else set())
    )


def test_binary_category_count_is_checked_for_an_unobserved_item():
    source = fc.ItemInput(
        {"traits": {"A": ["a"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p"], "item_id": ["a"], "response": [None]}),
            format="item_long",
        ),
        categories=(0, 1, 2),
    )
    with pytest.raises(ValueError, match="complete item categories"):
        fc.PreparedData.from_inputs(source)


def test_shared_one_pl_items_expose_an_unobserved_trait_contrast():
    source = fc.ItemInput(
        {"traits": {"A": ["shared"], "B": ["shared"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": ["p", "q"], "item_id": ["shared", "shared"], "response": [1, 0]}
            ),
            format="item_long",
        ),
        model=fc.DichotomousIRT(kind="1PL"),
    )
    with pytest.raises(ValueError, match="likelihood-blind"):
        fc.PreparedData.from_inputs(
            source,
            population=fc.PopulationSpec(group="cohort"),
            person_data=pd.DataFrame({"person_id": ["p", "q"], "cohort": ["first", "second"]}),
        )


@pytest.mark.parametrize(
    "anchors,identified",
    [({"a": 1.0, "b": 1.0}, False), ({"a": 1.0, "b": 2.0}, True), ({"a": 1.0}, True)],
)
def test_tirt_group_means_depend_on_fixed_pair_loading_directions(anchors, identified):
    source = pair_input(model=fc.TIRT(loading_anchors=anchors))
    source = replace(source, design={"traits": {"A": ["a", "b"]}, "blocks": {"pair": ["a", "b"]}})
    options = dict(
        population=fc.PopulationSpec(group="cohort"),
        person_data=pd.DataFrame({"person_id": ["p"], "cohort": ["first"]}),
    )
    # Two declared groups are needed to free a population mean.
    source = replace(
        source,
        responses=replace(
            source.responses,
            frame=pd.concat(
                [source.responses.frame, source.responses.frame.assign(person_id="q")],
                ignore_index=True,
            ),
        ),
    )
    options["person_data"] = pd.DataFrame({"person_id": ["p", "q"], "cohort": ["first", "second"]})
    if identified:
        prepared = fc.PreparedData.from_inputs(source, **options)
        assert prepared.parameters.layouts["population_mean"].free_flat.tolist() == [1]
    else:
        with pytest.raises(ValueError, match="likelihood-blind"):
            fc.PreparedData.from_inputs(source, **options)


def test_shared_statements_keep_each_blocks_presentation_order():
    model = fc.Model()
    model.add_fc(
        "[traits]\nA ~ a\nB ~ b\n[blocks]\nforward ~ a b\nbackward ~ b a",
        pd.DataFrame(
            {
                "person_id": ["p", "p"],
                "block_id": ["forward", "backward"],
                "statement_1": ["a", "a"],
                "statement_2": ["b", "b"],
                "response": [1, 1],
            }
        ),
        format="comparison_long",
        model=fc.TIRT(loading_anchors={"a": 1, "b": 1}),
        response_format=None,
    )
    model.prepare()
    state = model.prepared
    assert state.design_dataset.fc_statement.values.tolist() == [[0, 1], [1, 0]]
    observed = state.observed_data
    assert observed.response_statement_1.values.tolist() == [0, 1]
    assert observed.response_source_statement_1.values.tolist() == [0, 0]
    values = {batch.response_name: observed[batch.response_name] for batch in state.batches}
    decoded = generated_pair_frame(state, xr.Dataset(values))
    assert decoded[["statement_1", "statement_2", "response"]].values.tolist() == [
        ["a", "b", 1],
        ["b", "a", 0],
    ]
    assert decoded[["source_statement_1", "source_statement_2"]].values.tolist() == [
        ["a", "b"],
        ["a", "b"],
    ]


def test_tirt_rank_supports_heterogeneous_fc_with_component_identification():
    source = fc.FCInput(
        pd.DataFrame(
            {
                "block_id": ["rank", "rank", "other", "other"],
                "position": [1, 2, 1, 2],
                "statement_id": list("abcd"),
                "trait": ["A"] * 4,
                "keying": [1] * 4,
                "fix_loading": [np.nan, np.nan, 1.0, np.nan],
            }
        ),
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p", "p"],
                    "block_id": ["rank", "other"],
                    "response": [[1, 2], [2, 1]],
                }
            ),
            format="block_long",
        ),
        model=fc.TIRTRank(loading_anchors={"a": 1}),
        blocks={"other": {"model": fc.MGPPM()}},
    )
    prepared = fc.PreparedData.from_inputs(source)
    assert [type(m.specification).__name__ for m in prepared.parameters.measurements] == [
        "TIRTRank",
        "MGPPM",
    ]
    assert len(prepared.parameters.blocks_by_kind["loading"]) == 2
    with pytest.raises(ValueError, match="loading anchor"):
        fc.PreparedData.from_inputs(replace(source, model=fc.TIRTRank()))


@pytest.mark.parametrize("channel", ["fc", "items"])
def test_unfolding_designs_require_explicit_location_sides(channel):
    source = (
        pair_input(model=fc.GTUM())
        if channel == "fc"
        else fc.ItemInput(
            {"traits": {"A": ["a"]}},
            fc.ResponseTable(
                pd.DataFrame({"person_id": ["p"], "item_id": ["a"], "response": [1]}),
                format="item_long",
            ),
            model=fc.GGUM(),
        )
    )
    with pytest.raises(ValueError, match="requires location_side"):
        fc.PreparedData.from_inputs(source)


def shared_input(spec=None):
    return fc.FCInput(
        {
            "traits": {"A": ["a", "c"], "B": ["b", "d"]},
            "blocks": {"left": ["a", "b"], "right": ["b", "c"], "last": ["c", "d"]},
        },
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p"] * 3,
                    "block_id": ["left", "right", "last"],
                    "response": [[1, 2], [2, 1], [1, 2]],
                }
            ),
            format="block_long",
        ),
        model=fc.MGPPM() if spec is None else spec,
    )


def test_shared_statement_owner_and_reference_are_frozen_once():
    state = fc.PreparedData.from_inputs(shared_input())
    c = state.design
    assert len(c.statements) == 4
    (offset,) = state.parameters.blocks_by_kind["statement_intercept"]
    layout = state.parameters.layouts[offset.kind]
    np.testing.assert_array_equal(layout.fixed_flat, [0])
    np.testing.assert_array_equal(layout.fixed, [0.0, np.nan, np.nan, np.nan])
    slots = [
        next(slot for slot in batch.slots if slot.key == "intercept") for batch in state.batches
    ]
    left, right = (slot.entry_index[0] for slot in slots[:2])
    assert left[1] == right[0]
    model = fc.Model(state)
    assert model.build() is model.build()
    assert "statement_intercept" in model.build().named_vars


def test_ranking_reference_components_do_not_include_graded_bridges():
    from dataclasses import replace

    source = shared_input()
    answers = source.responses.frame.copy()
    answers.at[1, "response"] = 1
    source = replace(
        source,
        responses=fc.ResponseTable(answers, format="block_long"),
        blocks={"right": {"response_format": None, "scale": fc.CategoryScale((0, 1, 2))}},
    )
    prepared = fc.PreparedData.from_inputs(source)
    # The graded bridge joins parameter ownership but not ranking-offset invariance.
    assert len(prepared.parameters.blocks_by_kind["statement_intercept"]) == 1
    np.testing.assert_array_equal(
        prepared.parameters.layouts["statement_intercept"].fixed, [0.0, np.nan, 0.0, np.nan]
    )


@pytest.mark.parametrize("references", [("c",), {"c"}, frozenset({"c"})])
def test_declared_reference_replaces_default_without_zero_sum_centering(references):
    spec = fc.MGPPM(reference_statements=references)
    assert spec.reference_statements == ("c",)
    prepared = fc.PreparedData.from_inputs(shared_input(spec))
    canonical = fc.PreparedData.from_inputs(shared_input(fc.MGPPM(reference_statements=("c",))))
    assert prepared.calibration_identity == canonical.calibration_identity
    layout = prepared.parameters.layouts["statement_intercept"]
    statements = layout.entry_data.statement_index.values[layout.fixed_flat]
    assert prepared.design.statement_labels[statements].tolist() == ["c"]
    assert layout.free_flat.size == 3


@pytest.mark.parametrize("references", [("a", "c"), ("unknown",)])
def test_incompatible_or_unknown_reference_is_not_silently_repaired(references):
    with pytest.raises(ValueError, match="reference"):
        fc.PreparedData.from_inputs(shared_input(fc.MGPPM(reference_statements=references)))


@pytest.mark.parametrize("kind", ["anchors", "references"])
def test_distinct_block_identification_can_share_one_parameter_owner(kind):
    first, second = (
        (
            fc.TIRT(loading_anchors={"a": 1.0, "b": 1.2}),
            fc.TIRT(loading_anchors={"c": 1.4, "d": 1.6}),
        )
        if kind == "anchors"
        else (fc.MGPPM(reference_statements=("a",)), fc.MGPPM(reference_statements=("c",)))
    )
    source = fc.FCInput(
        {
            "traits": {"A": ["a", "c"], "B": ["b", "d"]},
            "blocks": {"left": ["a", "b"], "right": ["c", "d"]},
        },
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p", "p"],
                    "block_id": ["left", "right"],
                    "response": [[1, 2], [2, 1]],
                }
            ),
            format="block_long",
        ),
        blocks={"left": {"model": first}, "right": {"model": second}},
    )
    prepared = fc.PreparedData.from_inputs(source)
    assert len(prepared.parameters.blocks_by_kind["loading"]) == 1
    if kind == "anchors":
        loading = prepared.parameters.layouts["loading"]
        np.testing.assert_allclose(loading.fixed_value, [1.0, 1.2, 1.4, 1.6])
    else:
        intercept = prepared.parameters.layouts["statement_intercept"]
        np.testing.assert_array_equal(intercept.fixed_flat, [0, 2])
