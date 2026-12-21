"""Extraction and validation of labelled joint parameter points."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_inputs
from tests.factories.samples import supplied_posterior


def test_parameter_point_averages_final_covariance_and_selects_labelled_joint_draw(supplied_model):
    posterior = supplied_model.idata["posterior"].to_dataset().copy(deep=True)
    posterior["covariance"].loc[{"draw": 9}] = [[1.0, 0.4], [0.4, 1.0]]
    posterior["optimizer_raw"] = (("chain", "draw"), [[123.0, -99.0]])
    supplied_model.idata["posterior"] = posterior
    point = fc.parameter_point(supplied_model, include_person=False)
    assert_allclose(point["covariance"], [[1.0, 0.2], [0.2, 1.0]], atol=1e-12)
    assert "theta" not in point and "optimizer_raw" not in point
    joint = fc.parameter_point(supplied_model, draw=("supplied", 9))
    assert_allclose(joint["covariance"], [[1.0, 0.4], [0.4, 1.0]], atol=1e-12)
    assert "chain" not in joint.dims and "draw" not in joint.dims
    assert_allclose(joint.theta, posterior.theta.sel(chain="supplied", draw=9))


def test_long_posterior_mean_keeps_structural_anchors_exact_for_new_person_scoring():
    import pandas as pd

    answers = pd.DataFrame(
        {
            "person_id": [1],
            "block_id": ["pair"],
            "statement_1": ["a"],
            "statement_2": ["b"],
            "response": [1],
        }
    )
    inputs = fc.FCInput(
        {"traits": {"A": ["a", "b"]}, "blocks": {"pair": ["a", "b"]}},
        fc.ResponseTable(answers, format="comparison_long"),
        blocks={"pair": {"model": fc.TIRT(loading_anchors={"a": 1.1, "b": 0.7})}},
    )
    model = fc.Model(fc.PreparedData.from_inputs(inputs))
    point = xr.Dataset(
        {
            layout.kind: xr.DataArray(
                np.where(np.isfinite(layout.fixed), layout.fixed, 0.2),
                dims=layout.dims,
                coords={dim: model.prepared.coords[dim] for dim in layout.dims},
            )
            for layout in model.prepared.parameters.layouts.values()
        }
    )
    point["theta"] = xr.DataArray(
        [[0.2]],
        dims=("person", "trait"),
        coords={dim: model.prepared.coords[dim] for dim in ("person", "trait")},
    )
    supplied_posterior(model, point, inference_method="mcmc", chains=range(4), draws=range(1000))
    new_answers = {"fc": fc.ResponseTable(answers.assign(person_id=7), format="comparison_long")}
    extracted = fc.parameter_point(model, include_person=False)
    np.testing.assert_array_equal(extracted.loading, point.loading)
    scored = fc.score_model(model, new_answers, parameters=extracted)
    np.testing.assert_array_equal(scored.idata["fixed_parameters"].loading, point.loading)
    assert scored.prepared.cohort.people.tolist() == [7]

    # Invalid externally assigned draws cannot be hidden by restoring known constants.
    posterior = model.idata["posterior"].to_dataset().copy(deep=True)
    posterior["loading"][0, 0, 0] += 0.1
    model.idata["posterior"] = posterior
    with pytest.raises(ValueError, match="structural|fixed"):
        fc.score_model(
            model, new_answers, parameters=fc.parameter_point(model, include_person=False)
        )


def test_final_point_validation_and_joint_draw_selection(supplied_model):
    from pyfcirt.analysis.prediction import native_forward

    for draw in [3, ("supplied",), ("missing", 3)]:
        with pytest.raises((ValueError, KeyError), match="draw|chain|index|not all"):
            fc.parameter_point(supplied_model, draw=draw)
    original = supplied_model.idata["posterior"].to_dataset()
    with pytest.raises(TypeError, match="include_person"):
        fc.parameter_point(supplied_model, include_person=1)
    for bad in [
        original.drop_vars("theta"),
        original.assign(theta=original.theta.isel(trait=0, drop=True)),
        original.assign(theta=original.theta.astype(bool)),
        original.assign(theta=original.theta.astype(complex)),
        original.assign(theta=original.theta.astype(object)),
        original.assign_coords(person=["wrong", "people"]),
    ]:
        supplied_model.idata["posterior"] = bad
        with pytest.raises(ValueError, match="final|Missing"):
            fc.parameter_point(supplied_model)
    supplied_model.idata["posterior"] = original
    empty = native_forward(model_runtime(supplied_model).bindings, original, [])
    assert not empty.data_vars and empty.sizes == {"chain": 1, "draw": 2}
    with pytest.raises(ValueError, match="without sample"):
        model_runtime(supplied_model).bindings.evaluate_at([], original)
    with pytest.raises(ValueError, match="Missing required"):
        native_forward(
            model_runtime(supplied_model).bindings,
            original.drop_vars("theta"),
            ["theta"],
            progressbar=False,
        )


def test_parameter_point_reads_fixed_global_parameters_without_reconstructing_draws(supplied_model):
    point = fc.parameter_point(supplied_model)
    fixed = fc.Model(fc.PreparedData.from_inputs(mixed_inputs(), fixed_parameters=point))
    supplied_posterior(fixed, point[["theta"]], inference_method="mcmc")
    actual = fc.parameter_point(fixed)
    for name in point:
        xr.testing.assert_allclose(actual[name], point[name])
    information = fc.information(fixed, parameters=actual, store=False, progressbar=False)
    assert np.isfinite(information.test_information).all()


def test_fixed_graph_roots_cannot_be_overridden_by_extra_posterior_values(supplied_model):
    from pyfcirt.analysis.prediction import native_forward

    point = fc.parameter_point(supplied_model)
    fixed = fc.Model(fc.PreparedData.from_inputs(mixed_inputs(), fixed_parameters=point))
    supplied_posterior(fixed, point[["theta"]], inference_method="mcmc")
    expected = fc.posterior_predictive(fixed, random_seed=14, store=False, progressbar=False)
    posterior = fixed.idata["posterior"].to_dataset()
    loading = native_forward(
        model_runtime(fixed).bindings,
        posterior.drop_vars("theta"),
        ["loading"],
        draws=1,
        random_seed=14,
        progressbar=False,
    )
    assert loading.sizes["draw"] == 1
    assert loading.source_draw.item() in posterior.draw.values
    xr.testing.assert_allclose(
        loading.loading.isel(chain=0, draw=0, drop=True), point.loading.reset_coords(drop=True)
    )
    posterior["loading"] = (
        point["loading"].expand_dims(chain=posterior.chain, draw=posterior.draw) * 10
    )
    fixed.idata["posterior"] = posterior
    actual = fc.posterior_predictive(fixed, random_seed=14, store=False, progressbar=False)
    xr.testing.assert_allclose(actual, expected)
