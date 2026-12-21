"""Canonical parameter catalogues, shared entries and ordered measurement gathers."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.data.validation import validate_parameters
from tests.factories.inputs import mixed_inputs


def test_canonical_one_pl_has_one_loading_and_many_item_uses_without_inactive_q_entries():
    source = fc.ItemInput(
        {"traits": {"A": ["a", "b"], "B": ["c"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": [101, 101, 101], "item_id": ["a", "b", "c"], "response": [1, 0, 1]}
            ),
            format="item_long",
        ),
        model=fc.DichotomousIRT(kind="1PL"),
    )
    prepared = fc.PreparedData.from_inputs(source)
    loading = prepared.parameters.layouts["loading"]
    assert loading.dims == ("loading_id",) and loading.shape == (1,)
    assert loading.free_flat.tolist() == [0] and not loading.fixed_flat.size
    uses = prepared.parameters.uses
    rows = uses.isel(parameter_use=uses.kind == "loading")
    assert rows.entry_index.values.tolist() == [0, 0, 0]
    assert prepared.design.unit_ids[rows.unit_index.values].tolist() == ["a", "b", "c"]
    assert rows.trait_index.values.tolist() == [0, 0, 1]
    assert "loading_id" in prepared.output_coords["loading_parameter_set_index"].dims
    assert "loading_item_index" not in prepared.output_coords
    assert "loading_trait_index" not in prepared.output_coords
    xr.testing.assert_equal(prepared.result_metadata["parameter_uses"], prepared.parameters.uses)


@pytest.mark.parametrize("family", ["MGPPM", "TwoPLRank", "GGUMRank", "TIRTRank"])
@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("task", ["rank", "pick", "mole"])
def test_canonical_ranking_catalogue_retains_supported_sizes_tasks_and_typed_origins(
    family, size, task
):
    from itertools import combinations

    statements = list(range(11, 11 + size))
    design = pd.DataFrame(
        {
            "block_id": ["block"] * size,
            "position": range(1, size + 1),
            "statement_id": statements,
            "trait": ["A" if index % 2 == 0 else "B" for index in range(size)],
            "location_side": [1 if index % 2 == 0 else -1 for index in range(size)],
            "keying": [1] * size,
        }
    )
    pairs = [
        (first, second)
        for first, second in combinations(range(size), 2)
        if task == "rank"
        or task == "pick"
        and first == 0
        or task == "mole"
        and (first == 0 or second == size - 1)
    ]
    answers = pd.DataFrame(
        [(101, "block", statements[first], statements[second], 1) for first, second in pairs],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
    )
    options = (
        {"loading_anchors": {statements[0]: 1.0, statements[1]: 1.1}}
        if family == "TIRTRank"
        else {}
    )
    prepared = fc.PreparedData.from_inputs(
        fc.FCInput(
            design,
            fc.ResponseTable(answers, format="comparison_long"),
            model=getattr(fc, family)(**options),
            response_format=task,
        )
    )
    layouts = prepared.parameters.layouts
    assert all(kind == layout.kind and "::" not in kind for kind, layout in layouts.items())
    loading = prepared.parameters.layouts["loading"]
    assert loading.shape == (size,)
    assert loading.entry_data.statement_index.values.tolist() == list(range(size))
    assert prepared.design.statement_labels.tolist() == statements
    assert prepared.design_dataset.sizes["obs"] == 1
    coords = prepared.output_coords
    assert coords["obs_person_id"].values.tolist() == [101]
    assert coords["obs_unit_index"].values.tolist() == [0]
    assert coords["obs_block_index"].values.tolist() == [0]
    assert coords["obs_item_index"].values.tolist() == [-1]
    assert coords["obs_model"].values.tolist() == [family]
    assert coords["obs_response_format"].values.tolist() == [task]
    assert coords["obs_pair_index"].values.tolist() == [-1]
    assert coords["obs_input_event_index"].dims == ("obs",)


def test_canonical_loading_catalogue_partitions_heterogeneous_native_priors_once():
    source, items = mixed_inputs()
    source = replace(
        source,
        blocks={
            "pair": {"model": fc.MGPPM(priors={"loading_magnitude": pm.HalfNormal.dist(sigma=1)})},
            "7": {
                "model": fc.TwoPLRank(
                    priors={"loading_magnitude": pm.LogNormal.dist(mu=0.1, sigma=0.2)}
                ),
                "response_format": "pick",
            },
            "quad": source.blocks["quad"],
        },
    )
    prepared = fc.PreparedData.from_inputs((source, items))
    layouts = prepared.parameters.layouts
    assert layouts["loading"].shape == (11,)
    assert tuple(layouts) == tuple(layout.kind for layout in layouts.values())
    blocks = prepared.parameters.blocks_by_kind["loading"]
    assert len(blocks) >= 3
    assert len({type(block.priors["loading_magnitude"].owner.op) for block in blocks}) >= 2
    active = np.concatenate([block.entry_index.ravel() for block in blocks])
    assert set(active[active >= 0]) == set(range(11))
    assert set(prepared.parameters.uses.kind.values) >= {"loading", "statement_intercept"}


def _alternating_trait_design(statements):
    size = len(statements)
    return pd.DataFrame(
        {
            "block_id": ["block"] * size,
            "position": range(1, size + 1),
            "statement_id": statements,
            "trait": ["A" if i % 2 == 0 else "B" for i in range(size)],
            "location_side": [1 if i % 2 == 0 else -1 for i in range(size)],
            "keying": [1] * size,
        }
    )


@pytest.mark.parametrize(
    "family,link", [("TIRT", "beta_probit"), ("TIRT", "beta_logit"), ("GTUM", "beta_logit")]
)
@pytest.mark.parametrize("size", [2, 3, 4])
def test_canonical_beta_block_has_pair_offsets_and_one_shared_precision(family, link, size):
    from itertools import combinations

    statements = list(range(11, 11 + size))
    design = _alternating_trait_design(statements)
    pairs = list(combinations(statements, 2))
    answers = pd.DataFrame(
        [(101, "block", first, second, 0.4) for first, second in pairs],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
    )
    options = {"link": link, "priors": {"response_precision": pm.Gamma.dist(alpha=8, beta=0.2)}}
    if family == "TIRT":
        options["loading_anchors"] = {statements[0]: 0.25, statements[1]: 0.3}
    prepared = fc.PreparedData.from_inputs(
        fc.FCInput(
            design,
            fc.ResponseTable(answers, format="comparison_long"),
            model=getattr(fc, family)(**options),
            response_format=None,
            scale=fc.UnitIntervalScale(),
        )
    )
    layouts = prepared.parameters.layouts
    assert layouts["comparison_offset"].shape == (len(pairs),)
    assert layouts["response_precision"].shape == (1,)
    assert "threshold" not in layouts
    assert prepared.design_dataset.sizes["obs"] == len(pairs)
    np.testing.assert_array_equal(prepared.output_coords["obs_pair_index"], np.arange(len(pairs)))
    assert prepared.output_coords["obs_block_index"].values.tolist() == [0] * len(pairs)
    uses = prepared.parameters.uses.where(
        prepared.parameters.uses.kind == "response_precision", drop=True
    )
    assert np.unique(uses.entry_index.values).tolist() == [0]


@pytest.mark.parametrize("family", ["TIRT", "GTUM"])
@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("category_count", [3, 4, 5])
@pytest.mark.parametrize("reverse_catalog", [False, True])
def test_canonical_graded_block_keeps_pair_and_threshold_positions(
    family, size, category_count, reverse_catalog, monkeypatch
):
    from itertools import combinations

    from pyfcirt.data import constraints

    if reverse_catalog:
        # Change order at its owner; encoding must follow, not infer another order.
        monkeypatch.setattr(
            constraints,
            "combinations",
            lambda values, count: reversed(list(combinations(values, count))),
        )
    statements = [11, 37, 83, 109][:size]
    design = _alternating_trait_design(statements)
    pairs = list(combinations(statements, 2))
    answers = pd.DataFrame(
        [(101, "block", first, second, 1) for first, second in pairs],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
    )
    if reverse_catalog:
        answers[["statement_1", "statement_2"]] = answers[["statement_2", "statement_1"]].to_numpy()
    options = (
        {"loading_anchors": {statements[0]: 1.0, statements[1]: 1.1}} if family == "TIRT" else {}
    )
    prepared = fc.PreparedData.from_inputs(
        fc.FCInput(
            design,
            fc.ResponseTable(answers, format="comparison_long"),
            model=getattr(fc, family)(**options),
            response_format=None,
            scale=fc.CategoryScale(tuple(range(category_count))),
        )
    )
    thresholds = prepared.parameters.layouts["threshold"]
    assert thresholds.shape == (len(pairs) * (category_count - 1),)
    np.testing.assert_array_equal(
        thresholds.entry_data.pair_index, np.repeat(np.arange(len(pairs)), category_count - 1)
    )
    np.testing.assert_array_equal(
        thresholds.entry_data.threshold_position, np.tile(np.arange(category_count - 1), len(pairs))
    )
    assert prepared.design_dataset.sizes["obs"] == len(pairs)
    (batch,) = prepared.batches
    assert batch.events.labels == tuple(range(category_count))
    expected_response = category_count - 2 if reverse_catalog else 1
    np.testing.assert_array_equal(batch.y, np.full(len(pairs), expected_response))
    slot = next(slot for slot in batch.slots if slot.kind == "threshold")
    pair_index = thresholds.entry_data.pair_index.values[slot.entry_index]
    for member in (0, 1):
        np.testing.assert_array_equal(
            prepared.design_dataset[f"pair_statement_{member + 1}"].values[pair_index],
            np.broadcast_to(batch.statement[:, member, None], pair_index.shape),
        )
    np.testing.assert_array_equal(
        thresholds.entry_data.threshold_position.values[slot.entry_index],
        np.broadcast_to(np.arange(category_count - 1), slot.entry_index.shape),
    )


def test_fixed_templates_keep_final_coordinates_and_readonly_index_views():
    prepared = fc.PreparedData.from_inputs(mixed_inputs())
    for layout in prepared.parameters.layouts.values():
        entry = layout.entry_data
        template = entry.fixed_value
        if template.dims == (f"{layout.kind}_entry",):
            assert tuple(entry.attrs["parameter_dims"]) == layout.dims
            assert tuple(entry.attrs["parameter_shape"]) == layout.shape
        else:
            assert template.dims == layout.dims
        assert layout.fixed.shape == tuple(len(prepared.coords[dim]) for dim in layout.dims)
        np.testing.assert_array_equal(layout.free_flat, np.flatnonzero(np.isnan(template)))
        np.testing.assert_array_equal(layout.fixed_flat, np.flatnonzero(~np.isnan(template)))
        np.testing.assert_array_equal(
            layout.fixed_value, template.values.ravel()[layout.fixed_flat]
        )
        assert np.shares_memory(layout.fixed, template.values)
        assert not layout.fixed.flags.writeable
        assert not layout.fixed_value.flags.writeable
        assert layout.fixed_source.shape == layout.fixed_flat.shape
        assert np.all(layout.fixed_source != "")
        assert not layout.fixed_source.flags.writeable


@pytest.mark.parametrize(
    "spec",
    [
        *(fc.DichotomousIRT(kind=kind) for kind in ("1PL", "2PL", "3PL", "4PL")),
        fc.GPCM(),
        fc.GGUM(),
    ],
)
def test_item_fixed_provenance_distinguishes_design_structure_and_model(spec):
    design = pd.DataFrame(
        {
            "item_id": ["a", "b"],
            "trait": ["A", "B"],
            "location_side": [1, -1],
            "fix_loading": [0.7, np.nan],
        }
    )
    prepared = fc.PreparedData.from_inputs(
        fc.ItemInput(
            design,
            fc.ResponseTable(
                pd.DataFrame({"person_id": [1, 1], "item_id": ["a", "b"], "response": [0, 1]}),
                format="item_long",
            ),
            model=spec,
            categories=(0, 1) if isinstance(spec, fc.DichotomousIRT) else (0, 1, 2),
        )
    )
    for layout in prepared.parameters.layouts.values():
        assert layout.fixed_source.shape == layout.fixed_flat.shape
        assert np.all(layout.fixed_source != "")
        assert "inactive" not in layout.fixed_source
        if layout.kind == "loading":
            sources = dict(zip(layout.fixed_flat, layout.fixed_source, strict=True))
            assert sources[0] == "design"
            assert layout.shape == (
                (1,) if isinstance(spec, fc.DichotomousIRT) and spec.kind == "1PL" else (2,)
            )
        elif layout.kind == "location":
            assert not layout.fixed_source.size
        elif layout.kind in {"lower_asymptote", "upper_asymptote"}:
            assert np.all(layout.fixed_source == "model")
        elif layout.kind in {"category_intercept", "category_threshold"}:
            assert layout.fixed_source.tolist() == ["reference", "reference"]


def test_one_pl_estimates_one_shared_loading_and_preserves_inactive_zeros():
    from pytensor.graph.traversal import ancestors

    design = pd.DataFrame({"item_id": ["a", "b", "c"], "trait": ["A", "A", "B"]})
    answers = pd.DataFrame(
        {"person_id": ["p"] * 3, "item_id": ["a", "b", "c"], "response": [1, 0, 1]}
    )
    inputs = fc.ItemInput(
        design,
        fc.ResponseTable(answers, format="item_long"),
        model=fc.DichotomousIRT(kind="1PL"),
    )
    model = fc.Model(fc.PreparedData.from_inputs(inputs))
    model.set_priors({"items.loading_magnitude": pm.LogNormal.dist(mu=0.1, sigma=0.2)})
    native = model.build()
    raw = [rv for rv in native.free_RVs if rv in ancestors([native["loading"]])]
    assert len(raw) == 1 and raw[0].type.shape == ()
    draws = pm.draw(native["loading"], draws=4, random_seed=24)
    assert draws.shape == (4, 1) and (draws > 0).all()
    assert np.std(draws[:, 0]) > 0
    for batch in model.prepared.batches:
        slot = next(slot for slot in batch.slots if slot.kind == "loading")
        assert slot.entry_index.ravel().tolist() == [0]
    (block,) = model.prepared.parameters.blocks_by_kind["loading"]
    assert block.entry_index.ravel().tolist().count(-1) == 3
    assert block.entry_index.ravel().tolist().count(0) == 3
    invalid = xr.Dataset(
        {"loading": ("loading_id", [0.8, 0.9])},
        coords={"loading_id": [0, 1]},
    )
    with pytest.raises(ValueError, match="coordinate"):
        validate_parameters(model.prepared, invalid)
    for common_value in (0.0, -0.5, 0.8):
        point = xr.Dataset({"loading": ("loading_id", [common_value])}, coords={"loading_id": [0]})
        validated = validate_parameters(model.prepared, point)
        xr.testing.assert_equal(validated[["loading"]], point)
    with pytest.raises(ValueError, match="common loading"):
        model.add_regressions(
            "items.loading_magnitude ~ feature", item_data=design.assign(feature=[0, 1, 2])
        )
    fixed = design.assign(fix_loading=[np.nan, np.nan, 0.7])
    prepared = fc.PreparedData.from_inputs(replace(inputs, design=fixed))
    loading = prepared.parameters.layouts["loading"]
    np.testing.assert_array_equal(loading.entry_data.local_position, [5])
    common = fc.Model(prepared).build()
    assert not any(rv in ancestors([common["loading"]]) for rv in common.free_RVs)
    np.testing.assert_allclose(pm.draw(common["loading"]), [0.7])
    with pytest.raises(ValueError, match="common fix_loading"):
        fc.PreparedData.from_inputs(
            replace(inputs, design=design.assign(fix_loading=[0.7, 0.8, np.nan]))
        )
    with pytest.raises(ValueError, match="positive"):
        fc.PreparedData.from_inputs(replace(inputs, design=design.assign(fix_loading=0.0)))


def test_fixed_one_pl_owner_does_not_block_other_item_loading_regressions():
    design = pd.DataFrame(
        {"item_id": ["a", "b", "c"], "trait": ["A"] * 3, "fix_loading": [0.7, np.nan, np.nan]}
    )
    responses = fc.ResponseTable(
        pd.DataFrame({"person_id": ["p"] * 3, "item_id": ["a", "b", "c"], "response": [1, 0, 1]}),
        format="item_long",
    )
    inputs = fc.ItemInput(
        design,
        responses,
        model="DichotomousIRT",
        items={"a": {"model": fc.DichotomousIRT(kind="1PL")}},
    )
    model = fc.Model(fc.PreparedData.from_inputs(inputs))
    model.add_regressions(
        "items.loading_magnitude ~ feature",
        item_data=pd.DataFrame({"item_id": ["a", "b", "c"], "feature": [0, 1, 2]}),
    )
    assert model.prepared.parameters.regressions
    assert "regression_coefficient" in model.build().named_vars


def test_disjoint_graded_statements_keep_their_own_intercept_prior():
    source = fc.FCInput(
        "[traits]\nA~ a c\nB~ b d\n[blocks]\nrank ~ a b\ngraded ~ c d",
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": ["p", "p"], "block_id": ["rank", "graded"], "response": [[1, 2], 1]}
            ),
            format="block_long",
        ),
        model=fc.MGPPM(priors={"ranking_intercept": pm.Normal.dist(mu=0, sigma=1)}),
        blocks={"graded": {"response_format": None, "scale": fc.CategoryScale((0, 1, 2))}},
    )
    prepared = fc.PreparedData.from_inputs(source)
    intercept = prepared.parameters.blocks_by_kind["statement_intercept"][0]
    assert prepared.parameters.layouts["statement_intercept"].fixed_flat.tolist() == [0]
    assert intercept.prior_role_index.tolist() == [
        "ranking_intercept",
        "graded_intercept",
        "graded_intercept",
    ]
