"""Prior and posterior prediction, stored probabilities and forward evaluation."""

import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_inputs, mixed_model
from tests.factories.samples import supplied_posterior, workflow_point


def test_native_prediction_same_cached_graph_and_stored_probabilities(supplied_model):
    model = supplied_model
    original = model.build()
    predictions = fc.posterior_predictive(model, random_seed=31, progressbar=False)
    assert model.build() is original
    forward = model_runtime(model).bindings.evaluation()
    assert forward.evaluation() is forward
    assert forward._evaluation is None
    assert set(predictions["response_probabilities"].data_vars) <= forward.model.named_vars.keys()
    assert "response_probabilities" in model.idata
    for response in model_runtime(model).bindings.responses:
        batch = response.batch
        probabilities = predictions["response_probabilities"][f"{batch.name}_p"]
        assert_allclose(probabilities.sum(batch.category_dim), 1, atol=1e-12)
        assert_allclose(probabilities.isel(draw=0), probabilities.isel(draw=1), atol=1e-12)
        assert (probabilities >= 0).all()
        replicas = predictions["posterior_predictive"][batch.response_name]
        assert int(replicas.min()) >= 0
        assert int(replicas.max()) < len(batch.events.labels)
    xr.testing.assert_identical(
        model.idata["posterior_predictive"], predictions["posterior_predictive"]
    )
    view = fc.predictive_view(predictions, block="pair")
    assert view.attrs["data_type"] == "binary"
    assert view["observed_data"].sizes["obs"] == 2


def test_selected_prediction_retains_source_labels_and_does_not_store(supplied_model):
    predictions = fc.posterior_predictive(
        supplied_model, draws=1, store=False, random_seed=47, progressbar=False
    )
    replicas = predictions["posterior_predictive"]
    assert replicas.source_chain.values.tolist() == ["supplied"]
    assert replicas.source_draw.item() in (3, 9)
    assert "posterior_predictive" not in supplied_model.idata


@pytest.mark.parametrize("store", [False, True])
def test_prediction_coordinates_are_checked_before_store_or_return(
    supplied_model, monkeypatch, store
):
    from pyfcirt.analysis import prediction

    native = prediction.native_forward
    dim = supplied_model.prepared.batches[0].obs_dim

    def invalid_labels(*args, **kwargs):
        output = native(*args, **kwargs)
        return output.assign_coords({dim: [f"wrong-{index}" for index in range(output.sizes[dim])]})

    monkeypatch.setattr(prediction, "native_forward", invalid_labels)
    with pytest.raises(ValueError, match=f"output coordinate '{dim}'"):
        fc.posterior_predictive(supplied_model, store=store, random_seed=47, progressbar=False)
    assert "posterior_predictive" not in supplied_model.idata


@pytest.mark.parametrize("method", ["advi", "map_laplace"])
def test_non_mcmc_rejects_predictive_and_likelihood(supplied_model, method):
    supplied_model.idata.attrs["inference_method"] = method
    for operation in (fc.posterior_predictive, fc.log_likelihood):
        with pytest.raises(NotImplementedError, match="MCMC"):
            operation(supplied_model, progressbar=False)


@pytest.mark.parametrize("save_responses", [True, False])
def test_prior_predictive_is_actual_prior_and_never_posterior(save_responses):
    model = mixed_model()
    result = fc.prior_predictive(model, draws=2, random_seed=18, save_responses=save_responses)
    assert "prior" in result and "prior_predictive" in result
    assert "posterior" not in model.idata
    assert ("prior_predictive" in model.idata) == save_responses
    if save_responses:
        xr.testing.assert_identical(model.idata["prior_predictive"], result["prior_predictive"])
    assert model.idata["prior"].sizes["draw"] == 2
    assert model.idata["prior"].person.values.tolist() == [1, 2]
    assert "prior_predictive" in fc.predictive_view(result, item="ordinal")


def test_late_unstored_prior_response_failure_preserves_entire_tree(monkeypatch):
    from pyfcirt.models.assembly import ModelGraph

    model = mixed_model()
    model.idata["prior"] = xr.Dataset({"previous": 1})
    model.idata["prior_predictive"] = xr.Dataset({"previous": 2})
    previous = model.idata
    before = previous.copy(deep=True)
    original_draws = ModelGraph.prior_draws
    dim = model.prepared.batches[-1].obs_dim

    def invalid_responses(self, **kwargs):
        sampled = original_draws(self, **kwargs)
        return sampled.assign_coords({dim: [f"wrong-{i}" for i in range(sampled.sizes[dim])]})

    monkeypatch.setattr(ModelGraph, "prior_draws", invalid_responses)
    with pytest.raises(ValueError, match=f"prior_predictive: output coordinate '{dim}'"):
        model.prior_predictive(draws=2, random_seed=18, store=True, save_responses=False)
    assert model.idata is previous
    xr.testing.assert_identical(model.idata, before)


def test_covariate_ancestors_do_not_change_forward_likelihood_given_final_nodes(
    supplied_model, monkeypatch
):
    import pymc as pm

    model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs()))
    model.add_regressions(
        {
            "theta": fc.Regression(
                "age", pd.DataFrame({"person": [1, 2], "age": [20, 40]}), id="person"
            ),
            ("fc", "loading_magnitude"): fc.Regression(
                "length",
                pd.DataFrame({"statement": list("abcdefghi"), "length": range(9)}),
                id="statement",
            ),
        }
    )
    point = workflow_point(model)
    point["regression_coefficient"].values[:] = 0.1
    supplied_posterior(model, point, inference_method="mcmc")
    extracted = fc.parameter_point(model, include_person=False)
    xr.testing.assert_equal(
        extracted["regression_coefficient"].reset_coords(drop=True), point["regression_coefficient"]
    )
    assert "theta" not in extracted
    assert set(extracted) <= set(point)
    # These are supplied final arrays, not estimates or a calibration convergence claim.
    assert not any(name.endswith("_raw") for name in model.idata["posterior"].data_vars)
    expected = fc.log_likelihood(supplied_model, progressbar=False)
    actual = fc.log_likelihood(model, progressbar=False)
    assert_allclose(actual, expected, atol=1e-12)
    for reference in (model, supplied_model):
        fc.posterior_predictive(reference, random_seed=31, progressbar=False)
    xr.testing.assert_allclose(
        model.idata["response_probabilities"].to_dataset(),
        supplied_model.idata["response_probabilities"].to_dataset(),
    )
    posterior = model.idata["posterior"].to_dataset()
    assert {rv.name for rv in model.build().free_RVs} - posterior.data_vars.keys()

    def sample(**options):
        assert not options["idata_kwargs"]["log_likelihood"]
        return xr.DataTree.from_dict({"posterior": posterior})

    monkeypatch.setattr(pm, "sample", sample)
    fitted = model.fit(overwrite=True, progressbar=False, idata_kwargs={"log_likelihood": True})
    xr.testing.assert_identical(fitted["log_likelihood"]["response"], expected)


@pytest.mark.parametrize("draws", [0, -1, True, 1.5])
def test_prior_draw_count_rejected_before_graph(draws, graph_builds):
    model = mixed_model()
    with pytest.raises(ValueError, match="positive integer"):
        fc.prior_predictive(model, draws=draws)
    graph_builds.assert_not_called()


def test_native_forward_final_theta_preserves_typed_person_coordinates(supplied_model):
    from pyfcirt.analysis.prediction import native_forward

    result = native_forward(
        model_runtime(supplied_model).bindings,
        supplied_model.idata["posterior"].to_dataset(),
        ["theta"],
        progressbar=False,
    )
    assert result.person.values.tolist() == [1, 2]
    assert_allclose(result.theta, supplied_model.idata["posterior"].theta, atol=1e-12)


@pytest.mark.parametrize("seed", [-1, True, 1.5])
@pytest.mark.parametrize("operation", [fc.posterior_predictive, fc.prior_predictive])
def test_invalid_predictive_seed_rejects_before_model_access(operation, seed):
    with pytest.raises(ValueError, match="random_seed"):
        operation(None, random_seed=seed)


@pytest.mark.parametrize(
    "operation", [fc.posterior_predictive, fc.prior_predictive, fc.log_likelihood]
)
def test_prediction_boolean_controls_are_strict(operation):
    with pytest.raises(TypeError, match="boolean"):
        operation(None, store=1)


def test_prediction_without_probabilities_replaces_cached_probability_outputs(supplied_model):
    fc.posterior_predictive(supplied_model, random_seed=2, progressbar=False)
    result = fc.posterior_predictive(
        supplied_model, random_seed=3, include_probabilities=False, progressbar=False
    )
    assert set(result.children) == {
        "posterior_predictive",
        "observed_data",
        "design",
        "response_support",
    }
    assert "response_probabilities" not in supplied_model.idata
    assert fc.predictive_view(result, block="pair")["observed_data"].sizes["obs"] == 2
    assert fc.predictive_view(result, item="pair")["observed_data"].sizes["obs"] == 2
    with pytest.raises(ValueError, match="Unknown"):
        fc.predictive_view(result, block="missing")
    for options in ({}, {"block": 7, "item": 7}):
        with pytest.raises(ValueError, match="exactly one"):
            fc.predictive_view(result, **options)


def test_predictive_view_validates_tree_support_and_actual_observations(supplied_model):
    with pytest.raises(TypeError, match="DataTree"):
        fc.predictive_view(xr.Dataset(), block="pair")
    with pytest.raises(ValueError, match="no predictive"):
        fc.predictive_view(xr.DataTree(), block="pair")
    result = fc.posterior_predictive(supplied_model, random_seed=9, store=False, progressbar=False)
    ordinal = fc.predictive_view(result, item="ordinal")
    assert ordinal.attrs["data_type"] == "ordinal"
    categorical = fc.predictive_view(result, block="quad")
    assert categorical.attrs["data_type"] == "categorical"
    del result["observed_data"]
    with pytest.raises(ValueError, match="no actual observed"):
        fc.predictive_view(result, block="pair")


def test_detached_prediction_preserves_recorded_obs_after_netcdf_roundtrip(
    supplied_model, tmp_path
):
    pytest.importorskip("h5netcdf")
    result = fc.posterior_predictive(
        supplied_model,
        draws=1,
        random_seed=47,
        store=False,
        include_probabilities=False,
        progressbar=False,
    )
    expected = fc.predictive_view(result, block="pair")
    assert expected["observed_data"].response.dtype.kind == "i"
    support = expected["response_support"]
    assert support.sizes[support.attrs["category_dim"]] == 2
    original = next(
        node for node in result["response_support"].children.values() if node.attrs == support.attrs
    )
    xr.testing.assert_identical(support.to_dataset(), original.to_dataset())
    assert expected["posterior_predictive"].source_chain.values.tolist() == ["supplied"]
    path = tmp_path / "detached_predictions.nc"
    result.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as saved:
        actual = fc.predictive_view(saved, block="pair")
        xr.testing.assert_identical(actual, expected)


def test_partial_ranking_with_different_pairs_has_distinct_predictive_support(tmp_path):
    pytest.importorskip("h5netcdf")
    source = fc.FCInput(
        {"traits": {"A": ["a", "b"], "B": ["c"]}, "blocks": {"triplet": ["a", "b", "c"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["first", "second"],
                    "block_id": ["triplet", "triplet"],
                    "statement_1": ["a", "a"],
                    "statement_2": ["b", "c"],
                    "response": [0, 1],
                }
            ),
            format="comparison_long",
        ),
        model="TwoPLRank",
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    result = fc.prior_predictive(model, draws=2, random_seed=17, store=False)
    with pytest.raises(ValueError, match="consistent support"):
        fc.predictive_view(result, block="triplet")
    path = tmp_path / "predictions.nc"
    result.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as saved:
        with pytest.raises(ValueError, match="consistent support"):
            fc.predictive_view(saved, block="triplet")
