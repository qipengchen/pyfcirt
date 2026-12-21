"""Prepared identities and labelled projections into saved result coordinates."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.inputs import graded_input, mixed_inputs, mixed_model, pair_input
from tests.factories.samples import labelled_point, supplied_posterior


def test_public_identities_leave_construction_policies_in_metadata(reference):
    model, point = reference
    prepared = model.prepared
    samples = point.expand_dims(chain=[0], draw=[0, 1])
    annotated = prepared.annotate_coordinates(samples)
    for name in samples.data_vars:
        assert annotated[name].variable.identical(samples[name].variable)
    assert {name for name in annotated.coords if name.startswith("loading_")} == {
        "loading_id",
        "loading_parameter_set_index",
        "loading_statement_index",
        "loading_item_index",
        "loading_trait_index",
    }
    assert not any(name.startswith("covariance_") for name in annotated.coords)
    assert annotated.covariance.dims == ("chain", "draw", "trait", "trait_aux")
    entries = prepared.result_metadata["parameter_data/loading"]
    assert {"binding_id", "local_position", "domain", "fixed_value", "ordered"} <= set(entries)
    for kind in prepared.parameters.layouts:
        assert not any(
            f"{kind}_{field}" in annotated.coords
            for field in ("binding_id", "local_position", "fixed_for_scoring", "upper_limit")
        )


def test_presentation_fields_are_independent_of_frozen_measurement_identity():
    prepared = fc.PreparedData.from_inputs(mixed_inputs())
    original = replace(prepared)
    published = prepared.result_metadata
    published["design"]["display_label"] = "Example analysis"
    published["categories"]["display_label"] = "Category legend"
    assert prepared.calibration_identity == original.calibration_identity
    assert prepared.scoring_batch_identity == original.scoring_batch_identity


def test_runtime_publishes_typed_parameters_and_batches_without_projection_records():
    model = mixed_model()
    features = pd.DataFrame({"person_id": [1, 2], "age": [20, 30]})
    model.add_regressions("theta ~ age", person_data=features)
    prepared = model.prepared
    assert not prepared.design_dataset.attrs.keys() & {
        "parameters",
        "owners",
        "measurements",
        "population",
        "regression_scopes",
        "batches",
        "next_binding_id",
        "next_regression_id",
    }
    runtime = replace(prepared)
    assert runtime.parameters.layouts is prepared.parameters.layouts
    assert runtime.parameters.population is prepared.parameters.population
    assert runtime.parameters.theta_regression is prepared.parameters.theta_regression
    assert runtime.parameters.uses is prepared.parameters.uses
    assert runtime.calibration_identity == prepared.calibration_identity
    assert runtime.scoring_batch_identity == prepared.scoring_batch_identity
    assert all(not batch.person.flags.writeable for batch in runtime.batches)


def test_annotation_selects_parameter_and_observation_identities_on_their_output_axes(reference):
    model, point = reference
    prepared = model.prepared
    full = point[["loading"]].assign(
        response=("obs", np.arange(prepared.design_dataset.sizes["obs"]))
    )
    full = full.assign_coords(obs=prepared.design_dataset.obs)
    expected = prepared.annotate_coordinates(full).isel(loading_id=[4, 1], obs=[3, 0])
    subset = full.isel(loading_id=[4, 1], obs=[3, 0])
    xr.testing.assert_identical(prepared.annotate_coordinates(subset), expected)
    with pytest.raises(ValueError, match="missing.*loading_id"):
        prepared.annotate_coordinates(subset.drop_vars("loading_id"))
    bad = subset.assign_coords(obs=["unknown", "labels"])
    with pytest.raises(ValueError, match="frozen design"):
        prepared.annotate_coordinates(bad)


def test_beta_scalar_precision_and_offset_have_canonical_entries(tmp_path):
    pytest.importorskip("h5netcdf")
    source = replace(
        graded_input(0.5, beta=True),
        model=fc.TIRT(
            link="beta_logit",
            loading_anchors={"a": 1.0, "b": 1.0},
            priors={"response_precision": pm.Gamma.dist(alpha=2, beta=1)},
        ),
    )
    prepared = fc.PreparedData.from_inputs(source)
    parameters = prepared.parameters.layouts
    assert parameters["response_precision"].shape == (1,)
    assert parameters["comparison_offset"].shape == (1,)
    assert "threshold" not in parameters
    precision = next(
        block for block in prepared.parameters.blocks if block.key == "response_precision"
    )
    assert precision.shape == ()
    assert precision.entry_index.shape == ()
    assert parameters["response_precision"].entry_data.unit_index.item() == 0
    assert prepared.output_coords["obs_population_group_index"].values.tolist() == [0]
    metadata = prepared.result_metadata
    support = metadata["response_support/b0"]
    assert support.attrs["response_kind"] == "unit_interval"
    assert support.sizes["b0_category"] == 0
    assert metadata["categories"].sizes["category_entry"] == 0
    target = tmp_path / "beta-metadata.nc"
    xr.DataTree.from_dict(metadata).to_netcdf(target, engine="h5netcdf")
    with xr.open_datatree(target, engine="h5netcdf") as saved:
        xr.testing.assert_identical(saved["response_support/b0"].to_dataset(), support)
        assert saved["categories"].sizes["category_entry"] == 0


def test_constraint_metadata_associates_ordered_rows_and_bounds_and_roundtrips(tmp_path):
    import numpy as np

    pytest.importorskip("h5netcdf")
    fc_source = replace(
        pair_input(model=fc.TIRT(loading_anchors={"a": 1.0, "b": 1.0})),
        responses=fc.ResponseTable(
            pd.DataFrame({"person_id": ["p"], "block_id": ["pair"], "response": [2]}),
            format="block_long",
        ),
        response_format=None,
        scale=fc.CategoryScale((0, 1, 2, 3)),
    )
    item_source = fc.ItemInput(
        {"traits": {"A": ["x", "y"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p", "p"], "item_id": ["x", "y"], "response": [0, 1]}),
            format="item_long",
        ),
        model=fc.DichotomousIRT(kind="4PL"),
    )
    prepared = fc.PreparedData.from_inputs((fc_source, item_source))
    parameters = prepared.parameters.layouts
    threshold = parameters["threshold"].entry_data
    assert threshold.ordered.values.tolist() == [True] * 3
    assert threshold.ordered_count.values.tolist() == [3] * 3
    assert threshold.ordered_group_index.values.tolist() == [0] * 3
    upper = parameters["upper_asymptote"].entry_data
    assert upper.lower_kind.values.tolist() == ["lower_asymptote"] * 2
    np.testing.assert_array_equal(upper.lower_entry_index, [0, 1])
    np.testing.assert_array_equal(upper.upper_limit, [1, 1])
    target = tmp_path / "metadata.nc"
    xr.DataTree.from_dict(prepared.result_metadata).to_netcdf(target, engine="h5netcdf")
    with xr.open_datatree(target, engine="h5netcdf") as saved:
        xr.testing.assert_identical(saved["parameter_data/threshold"].to_dataset(), threshold)
        xr.testing.assert_identical(saved["parameter_data/upper_asymptote"].to_dataset(), upper)
        design = saved["design"].to_dataset()
        assert design.block.values.tolist() == ["pair"]
        assert design.item.values.tolist() == ["x", "y"]
        assert design.unit_block.values.tolist() == [0, -1, -1]
        assert design.unit_item.values.tolist() == [-1, 0, 1]
        assert "unit_id" not in design


def test_supplied_final_arrays_preserve_mixed_coordinate_types():
    model = mixed_model()
    point = labelled_point(model, {"theta": [[0.1, 0.2], [0.3, 0.4]]})
    assert point.person.values.tolist() == [1, 2]
    assert [type(v) for v in point.person.values] == [int, int]
    supplied_posterior(model, point, inference_method="mcmc", chains=(7, "7"), draws=(3, 9))
    assert model.idata["posterior"].chain.values.tolist() == [7, "7"]


@pytest.mark.parametrize("model", [fc.GPCM(), fc.GGUM()])
@pytest.mark.parametrize("categories", [(0, 1, 2), (1, 2, 3), (-2, -1, 0), (2**63 - 1, 2**63)])
def test_item_categories_allow_consecutive_integer_support_from_any_origin(
    model, categories, tmp_path
):
    pytest.importorskip("h5netcdf")
    source = fc.ItemInput(
        pd.DataFrame({"item_id": ["i"], "trait": ["A"], "location_side": [1]}),
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1], "item_id": ["i"], "response": [categories[0]]}),
            format="item_long",
        ),
        model=model,
        categories=categories,
    )
    prepared = fc.PreparedData.from_inputs(source)
    assert prepared.design.units[0].scale.categories == tuple(categories)
    metadata = prepared.result_metadata
    category = metadata["categories"]
    count = len(categories)
    assert category.unit_index.values.tolist() == [0] * count
    assert category.position.values.tolist() == list(range(count))
    assert category.value_is_integer.values.tolist() == [True] * count
    support = metadata["response_support/b0"]
    for record in (category, support):
        decoded = [
            int(text) if text else int(integer)
            for integer, text in zip(
                record.value_integer.values, record.value_text.values, strict=True
            )
        ]
        assert decoded == list(categories)
    if categories[-1] == 2**63:
        assert category.value_integer.values.tolist() == [2**63 - 1, 0]
        assert category.value_text.values.tolist() == ["", str(2**63)]
    assert support.sizes["b0_category"] == count
    assert prepared.observed_data.b0_response.values.tolist() == [0]
    target = tmp_path / "item-support.nc"
    xr.DataTree.from_dict(metadata).to_netcdf(target, engine="h5netcdf")
    with xr.open_datatree(target, engine="h5netcdf") as saved:
        xr.testing.assert_identical(saved["categories"].to_dataset(), category)
        xr.testing.assert_identical(saved["response_support/b0"].to_dataset(), support)
        assert saved["design"].unit_scale_kind.values.tolist() == ["category"]


@pytest.mark.parametrize("response", [0, None])
def test_item_observation_source_columns_exist_even_without_answered_events(response):
    source = fc.ItemInput(
        {"traits": {"A": ["i"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1], "item_id": ["i"], "response": [response]}),
            format="item_long",
        ),
        model=fc.GPCM(),
        categories=(0, 1, 2),
    )
    prepared = fc.PreparedData.from_inputs(source)
    for field in ("response_statement_1", "response_statement_2"):
        variable = prepared.observed_data.variables[field]
        assert variable.dims == ("response_row",)
        assert variable.dtype.kind == "i"
        assert variable.values.tolist() == [-1]
    assert prepared.design_dataset.sizes["obs"] == (1 if response is not None else 0)
    assert prepared.output_coords["obs_block_index"].values.tolist() == (
        [-1] if response is not None else []
    )


def test_saved_category_codes_distinguish_integer_and_text_and_keep_unobserved(tmp_path):
    pytest.importorskip("h5netcdf")
    source = replace(
        graded_input("1"),
        responses=fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p", "q"],
                    "block_id": ["graded", "graded"],
                    "response": pd.Series([1, "1"], dtype=object),
                }
            ),
            format="block_long",
        ),
        scale=fc.CategoryScale((1, "1", "unobserved"), higher_prefers="second"),
    )
    prepared = fc.PreparedData.from_inputs(source)
    metadata = prepared.result_metadata
    category = metadata["categories"]
    assert category.value_is_integer.values.tolist() == [True, False, False]
    assert category.value_integer.values.tolist() == [1, 0, 0]
    assert category.value_text.values.tolist() == ["", "1", "unobserved"]
    assert category.position.values.tolist() == [0, 1, 2]
    assert prepared.observed_data.b0_response.values.tolist() == [0, 1]
    target = tmp_path / "typed-categories.nc"
    xr.DataTree.from_dict(metadata).to_netcdf(target, engine="h5netcdf")
    with xr.open_datatree(target, engine="h5netcdf") as saved:
        codes = saved["categories"].to_dataset()
        decoded = [
            int(integer) if known else str(text)
            for known, integer, text in zip(
                codes.value_is_integer.values,
                codes.value_integer.values,
                codes.value_text.values,
                strict=True,
            )
        ]
        assert decoded == [1, "1", "unobserved"]
        assert [type(value) for value in decoded] == [int, str, str]
        xr.testing.assert_identical(
            saved["response_support/b0"].to_dataset(), metadata["response_support/b0"]
        )
        assert saved["design"].unit_scale_higher_prefers.values.tolist() == ["second"]


def test_saved_pick_and_mole_supports_keep_unknown_positions(tmp_path):
    import numpy as np

    pytest.importorskip("h5netcdf")
    prepared = fc.PreparedData.from_inputs(mixed_inputs()[0])
    metadata = prepared.result_metadata
    pick, mole = metadata["response_support/b1"], metadata["response_support/b2"]
    np.testing.assert_array_equal(pick.pattern, [[1, -1, -1], [2, -1, -1], [3, -1, -1]])
    assert pick.attrs["pattern_kind"] == "ranking_positions"
    assert pick.attrs["response_format"] == "pick"
    assert mole.pattern.shape == (12, 4)
    assert np.all(mole.pattern.values[:, 1:3] == -1)
    assert set(map(tuple, mole.pattern.values[:, [0, 3]])) == {
        (a, b) for a in range(1, 5) for b in range(1, 5) if a != b
    }
    assert mole.attrs["response_format"] == "mole"
    target = tmp_path / "partial-rank-support.nc"
    xr.DataTree.from_dict(metadata).to_netcdf(target, engine="h5netcdf")
    with xr.open_datatree(target, engine="h5netcdf") as saved:
        xr.testing.assert_identical(saved["response_support/b1"].to_dataset(), pick)
        xr.testing.assert_identical(saved["response_support/b2"].to_dataset(), mole)


@pytest.mark.filterwarnings("ignore:^Statements without observed comparisons:UserWarning")
def test_saved_partial_comparison_support_keeps_signature_pair_order(tmp_path):
    import numpy as np

    pytest.importorskip("h5netcdf")
    source = fc.FCInput(
        {"traits": {"A": ["a", "c"], "B": ["b", "d"]}, "blocks": {"partial": ["a", "b", "c", "d"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p", "p", "p"],
                    "block_id": ["partial", "partial", "partial"],
                    "statement_1": ["a", "b", "a"],
                    "statement_2": ["b", "c", "c"],
                    "response": [1, 0, None],
                }
            ),
            format="comparison_long",
        ),
        model=fc.MGPPM(),
        administration=pd.DataFrame(
            {
                "person_id": ["q", "p"],
                "block_id": ["partial", "partial"],
                "status": ["not_administered", "answered"],
            }
        ),
    )
    prepared = fc.PreparedData.from_inputs(source)
    metadata = prepared.result_metadata
    support = metadata["response_support/b0"]
    assert support.attrs["pattern_kind"] == "comparison_signature"
    assert support.attrs["response_format"] == "rank"
    np.testing.assert_array_equal(support.pairs, [[0, 1], [1, 2]])
    np.testing.assert_array_equal(support.pattern, [[0, 0], [0, 1], [1, 0], [1, 1]])
    assert support.pattern.shape == (4, 2)
    assert support.pattern.dims[-1] == support.pairs.dims[0]
    target = tmp_path / "comparison-support.nc"
    xr.DataTree.from_dict(metadata).to_netcdf(target, engine="h5netcdf")
    with xr.open_datatree(target, engine="h5netcdf") as saved:
        xr.testing.assert_identical(saved["response_support/b0"].to_dataset(), support)
        source_rows = saved["design"].observation_source_response_row_index.values
        np.testing.assert_array_equal(source_rows, [0, 1, 2])
        np.testing.assert_array_equal(saved["design"].observation_source_obs_index, [0, 0, 0])
        np.testing.assert_array_equal(saved["design"].obs_input_event_index, [1])
