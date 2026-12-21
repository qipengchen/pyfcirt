"""NetCDF round trips for native results, analysis and scoring."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import ranking_input
from tests.factories.samples import ranking_samples


@pytest.mark.parametrize("fc_integer", [False, True])
@pytest.mark.parametrize("item_first", [False, True])
def test_native_fulltree_keeps_typed_entity_domains_and_global_references(
    tmp_path, fc_integer, item_first, graph_builds
):
    pytest.importorskip("h5netcdf")
    statements = [11, 12, 13] if fc_integer else ["s1", "s2", "s3"]
    block, item = (17, "ordinal") if fc_integer else ("B1", 29)
    fc_source = replace(
        ranking_input(),
        design={
            "traits": {"a": [statements[0], statements[2]], "b": [statements[1]]},
            "blocks": {block: statements},
        },
        responses=fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [101, 102],
                    "block_id": [block, block],
                    "response": [(1, 2, 3), (2, 1, 3)],
                }
            ),
            format="block_long",
        ),
        statement_features=pd.DataFrame({"statement_id": statements, "note": ["a", "b", "c"]}),
    )
    item_source = fc.ItemInput(
        {"traits": {"a": [item]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [101, 102], "item_id": [item, item], "response": [0, 2]}),
            format="item_long",
        ),
        model=fc.GPCM(),
        categories=(0, 1, 2),
    )
    sources = (item_source, fc_source) if item_first else (fc_source, item_source)
    prepared = fc.PreparedData.from_inputs(sources)
    model = fc.Model(prepared)
    values = {}
    for layout in prepared.parameters.layouts.values():
        value = np.where(np.isfinite(layout.fixed), layout.fixed, 0.0)
        if layout.kind == "loading":
            value = np.where(np.isfinite(layout.fixed), layout.fixed, 1.0)
        elif layout.kind == "residual_variance":
            value = np.where(np.isfinite(layout.fixed), layout.fixed, 0.7)
        values[layout.kind] = xr.DataArray(
            value, dims=layout.dims, coords={dim: prepared.coords[dim] for dim in layout.dims}
        )
    values["theta"] = xr.DataArray(
        np.zeros((2, 2)),
        dims=("person", "trait"),
        coords={dim: prepared.coords[dim] for dim in ("person", "trait")},
    )
    posterior = xr.Dataset(values).expand_dims(chain=[0], draw=[0, 1])
    supplied = xr.DataTree.from_dict({"posterior": prepared.annotate_coordinates(posterior)})
    model.attach_samples(supplied)
    # Sentinels exercise output identity publication, not likelihood mathematics.
    likelihood = xr.Dataset(
        {"response": (("chain", "draw", "obs"), np.zeros((1, 2, len(prepared.coords["obs"]))))},
        coords={"chain": [0], "draw": [0, 1], "obs": prepared.coords["obs"]},
    )
    model_runtime(model).publish_outputs({"log_likelihood": likelihood})
    target = tmp_path / "typed-domains.nc"
    model.idata.to_netcdf(target, engine="h5netcdf")
    with xr.open_datatree(target, engine="h5netcdf") as stored:
        loaded = stored.load()
    design = loaded["design"].to_dataset()
    expected_statement = np.arange(1 if item_first else 0, 4 if item_first else 3)
    np.testing.assert_array_equal(design.statement, expected_statement)
    assert design.statement_label.values.tolist() == statements
    assert design.block.item() == block and type(design.block.item()) is type(block)
    assert design.item.item() == item and type(design.item.item()) is type(item)
    assert all(
        isinstance(label, (int, np.integer) if fc_integer else str)
        for label in design.statement_label.values
    )
    assert "unit_id" not in design and "item_statement" not in design
    assert not any(
        name.startswith(("statement_effect_", "statement_feature_")) for name in design.variables
    )
    fc_unit, item_unit = (1, 0) if item_first else (0, 1)
    assert design.unit_block.values[fc_unit] == 0 and design.unit_item.values[fc_unit] == -1
    assert design.unit_item.values[item_unit] == 0 and design.unit_block.values[item_unit] == -1
    np.testing.assert_array_equal(design.pair_unit, [fc_unit] * 3)
    assert design.statement_label.sel(statement=design.pair_statement_1).values.tolist() == [
        statements[0],
        statements[0],
        statements[1],
    ]
    assert design.statement_label.sel(statement=design.pair_statement_2).values.tolist() == [
        statements[1],
        statements[2],
        statements[2],
    ]
    for layout in prepared.parameters.layouts.values():
        entries = loaded[f"parameter_data/{layout.kind}"].to_dataset()
        references = entries.statement_index.values
        assert np.isin(references[references >= 0], design.statement.values).all()
    references = loaded["parameter_data/threshold"].pair_index.values
    assert references.tolist() == [0, 1, 2]
    assert np.isin(loaded["parameter_uses"].unit_index.values, design.unit.values).all()
    pooled = loaded["log_likelihood"].to_dataset()
    assert "obs_unit_id" not in pooled.coords
    np.testing.assert_array_equal(
        pooled.obs_block_index, design.unit_block.values[pooled.obs_unit_index.values]
    )
    np.testing.assert_array_equal(
        pooled.obs_item_index, design.unit_item.values[pooled.obs_unit_index.values]
    )
    assert set(pooled.obs_block_index.values) == {-1, 0}
    assert set(pooled.obs_item_index.values) == {-1, 0}
    restored = fc.Model(fc.PreparedData.from_inputs(sources))
    restored.attach_samples(loaded)
    xr.testing.assert_equal(
        restored.idata["posterior"].to_dataset(), loaded["posterior"].to_dataset()
    )
    assert not graph_builds.called


def test_native_roundtrip_requires_explicit_rebuild_and_attachment(tmp_path):
    original = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    original.attach_samples(ranking_samples(original))
    path = tmp_path / "samples.nc"
    original.idata.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as stored:
        idata = stored.load()
    assert set(idata.children) == {
        "posterior",
        "sample_stats",
        "design",
        "parameter_data",
        "parameter_uses",
        "categories",
        "response_support",
    }
    assert "loading" in idata["parameter_data"]
    assert "loading_parameter_set_index" in idata["posterior"].coords
    assert idata["parameter_uses"].entry_index.size > 0
    restored = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    restored.attach_samples(idata)
    xr.testing.assert_equal(original.idata, restored.idata)
    assert restored.summary() == original.summary()
    pd.testing.assert_frame_equal(fc.coef(original, kind="stats"), fc.coef(restored, kind="stats"))
    assert not any(name.endswith("_raw") for name in idata["posterior"].data_vars)


def test_native_prediction_and_likelihood_outputs_can_be_saved(tmp_path):
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    model.attach_samples(ranking_samples(model))
    predictions = fc.posterior_predictive(model, progressbar=False)
    assert "response_probabilities" in predictions
    likelihood = fc.log_likelihood(model, progressbar=False)
    assert likelihood.dims == ("chain", "draw", "obs")
    path = tmp_path / "results.nc"
    model.idata.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as stored:
        view = fc.predictive_view(stored.load(), block="B1")
    assert "posterior_predictive" in view


def test_native_results_include_checks_and_information_without_attribute_codec(tmp_path):
    import jax

    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    model.attach_samples(ranking_samples(model))
    with jax.enable_x64():
        predictions = fc.posterior_predictive(model, progressbar=False)
        fc.chi_ppp(model, predictions=predictions)
        fc.information(model, progressbar=False)
    path = tmp_path / "analysis.nc"
    model.idata.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as stored:
        assert set(stored.groups) == set(model.idata.groups)
        checks = stored.posterior_predictive_checks.to_dataset()
        expected = model.idata.posterior_predictive_checks.to_dataset()
        # NetCDF reads a single-element numeric attribute as a scalar.
        units = np.atleast_1d(checks.attrs["selected_units"]).tolist()
        xr.testing.assert_identical(checks.assign_attrs(selected_units=units), expected)
        for group in ("information", "information/parameters"):
            xr.testing.assert_identical(stored[group].to_dataset(), model.idata[group].to_dataset())


@pytest.mark.parametrize("family", [fc.GPCM(), fc.GGUM()])
def test_integer_item_categories_roundtrip_attach_summary_and_scoring(tmp_path, family):
    source = fc.ItemInput(
        pd.DataFrame({"item_id": ["i"], "trait": ["a"], "location_side": [1]}),
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1, 2], "item_id": ["i", "i"], "response": [1, 3]}),
            format="item_long",
        ),
        model=family,
        categories=(1, 2, 3),
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    prior = fc.prior_predictive(model, draws=6, random_seed=19, store=False)
    # Supply real native prior draws to exercise the result contract, not inference.
    idata = xr.DataTree.from_dict({"posterior": prior["prior"].to_dataset()})
    path = tmp_path / "items.nc"
    idata.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as stored:
        loaded = stored.load()
    explicit = fc.coef(model, idata=loaded, kind="stats")
    model.attach_samples(loaded)
    pd.testing.assert_frame_equal(explicit, fc.coef(model, kind="stats"))
    point = fc.parameter_point(model)
    scored = fc.score_model(model, source.responses, parameters=point)
    assert list(scored.prepared.design.units[0].scale.categories) == [1, 2, 3]
    assert np.isfinite(fc.information(model, store=False).test_information).all()
