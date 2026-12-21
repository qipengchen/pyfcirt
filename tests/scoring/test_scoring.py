"""Scoring orchestration, respondent replay and calibration selection."""

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pytensor.graph.traversal import ancestors

import pyfcirt as fc
from tests.factories.inputs import (
    mixed_inputs,
    mixed_model,
    pair_input,
    ranking_input,
    replay_design,
)
from tests.factories.samples import (
    labelled_point,
    ranking_samples,
    supplied_posterior,
    workflow_point,
)
from tests.factories.scoring import attach_prior_draws, pair_responses


def test_scoring_rejects_missing_or_raw_parameters():
    reference = mixed_model()
    with pytest.raises(ValueError, match="Missing|missing"):
        fc.score_model(
            reference,
            {"fc": mixed_inputs()[0].responses, "items": mixed_inputs()[1].responses},
            parameters=xr.Dataset(),
        )
    point = (
        workflow_point(reference)
        .drop_dims("person")
        .rename({"statement_intercept": "statement_intercept_raw"})
    )
    with pytest.raises(ValueError):
        fc.score_model(
            reference,
            {"fc": mixed_inputs()[0].responses, "items": mixed_inputs()[1].responses},
            parameters=point,
        )


def test_score_model_constructs_native_target_without_running_an_estimator(monkeypatch, tmp_path):
    reference = mixed_model()
    point = workflow_point(reference).drop_dims("person")
    before = reference.idata.copy(deep=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("score_model must only construct a model")

    monkeypatch.setattr(pm, "sample", forbidden)
    monkeypatch.setattr(pm, "fit", forbidden)
    monkeypatch.setattr(pm, "find_MAP", forbidden)
    inputs = mixed_inputs()
    responses = {"fc": inputs[0].responses, "items": inputs[1].responses}
    scored = fc.score_model(reference, responses, parameters=point)
    graph = scored.build()
    assert isinstance(graph, pm.Model)
    assert {rv.name for rv in graph.free_RVs} == {"theta"}
    assert graph is not reference.build()
    assert "posterior" not in scored.idata
    assert "estimates" not in scored.idata
    assert "optimizer_result" not in scored.idata
    assert scored.idata.attrs["calibration_uncertainty"] == "fixed_final_point"
    assert scored.idata.attrs["point_source"] == "explicit_parameters"
    assert np.isfinite(graph.compile_logp(mode="JAX")(graph.initial_point(random_seed=13)))
    xr.testing.assert_identical(reference.idata, before)
    path = tmp_path / "native-scoring-target.nc"
    scored.idata.to_netcdf(path, engine="h5netcdf")
    restored = fc.Model(scored.prepared)
    xr.testing.assert_identical(
        restored.idata["fixed_parameters"].to_dataset().reset_coords(drop=True), point
    )
    assert {rv.name for rv in restored.build().free_RVs} == {"theta"}
    xr.testing.assert_identical(
        restored.prepared.design_dataset.person, scored.prepared.design_dataset.person
    )


def test_single_person_scoring_uses_custom_theta_id_group_and_frozen_regressions(
    tmp_path, monkeypatch
):
    import pandas as pd
    import pytensor

    from pyfcirt.data import prepare, regressions

    people = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4],
            "participant": [1, 2, 3, 4],
            "school": ["A", "A", "B", "B"],
            "age": [10.0, 30.0, 20.0, 40.0],
        }
    )
    answers = pd.DataFrame(
        [
            (person, item, (person + index) % 2)
            for person in range(1, 5)
            for index, item in enumerate(["a", "b", "c"])
        ],
        columns=["person_id", "item_id", "response"],
    )
    data = fc.ItemInput(
        {"traits": {"T": ["a", "b", "c"]}},
        fc.ResponseTable(answers, format="item_long"),
        model=fc.DichotomousIRT(),
    )
    reference = fc.Model(
        fc.PreparedData.from_inputs(
            data,
            person_data=people,
            population=fc.PopulationSpec(group="school", reference_group="A"),
        ),
        marginal_correlation=True,
    )
    reference.add_regressions(
        {
            ("items", "intercept"): fc.Regression(
                "length",
                pd.DataFrame({"item_id": ["a", "b", "c"], "length": [1.0, 2.0, 4.0]}),
                id="item_id",
            ),
            "theta": fc.Regression("age", people, id="participant"),
        }
    )
    coefficient = reference.prepared.parameters.layouts["regression_coefficient"]
    coefficient_values = np.zeros(coefficient.shape)
    coefficient_values[coefficient.entry_data.target_kind.values == "theta"] = 0.2
    point = labelled_point(
        reference,
        {
            "population_mean": [[0.0], [1.0]],
            "covariance": [[[1.0]], [[1.0]]],
            "regression_coefficient": coefficient_values,
            "loading": [1.0, 1.1, 1.2],
            "item_intercept": [0.0, 0.1, -0.2],
            "lower_asymptote": [0.0, 0.0, 0.0],
            "upper_asymptote": [1.0, 1.0, 1.0],
        },
    )
    point = reference.prepared.annotate_coordinates(point)
    coefficient_ids = point.regression_coefficient_id.values[coefficient_values == 0.2]
    np.testing.assert_array_equal(
        point.regression_coefficient_regression_index.sel(
            regression_coefficient_id=coefficient_ids
        ),
        [1] * len(coefficient_ids),
    )
    before = reference.idata.copy(deep=True)
    original = reference.prepared.parameters.theta_regression.targets[0]

    def reject_rebuild(*args, **kwargs):
        pytest.fail("Scoring must reuse the measurement plan and fitted formulas")

    monkeypatch.setattr(prepare, "compile_parameters", reject_rebuild)
    monkeypatch.setattr("pyfcirt.covariates.design.fit_design", reject_rebuild)
    same_people = reference.score_model(data.responses, parameters=point).prepared
    reused = same_people.parameters.theta_regression.targets[0]
    assert np.shares_memory(original.row_index, reused.row_index)
    assert np.shares_memory(original.pool_index, reused.pool_index)
    assert np.shares_memory(
        reference.prepared.parameters.theta_regression.design.X.values,
        same_people.parameters.theta_regression.design.X.values,
    )

    new_answers = fc.ResponseTable(
        pd.DataFrame({"person_id": ["new"], "item_id": ["a"], "response": [1]}),
        format="item_long",
    )
    # The scoring group and formula must both align through the declared custom ID.
    new_people = pd.DataFrame(
        {"participant": ["unused", "new"], "school": ["unknown", "B"], "age": [np.nan, 50.0]}
    )
    align = regressions.align_rows
    matches = []

    def record_match(data, keys, columns, context):
        matches.append(columns)
        return align(data, keys, columns, context)

    monkeypatch.setattr(regressions, "align_rows", record_match)
    scored = fc.score_model(reference, new_answers, parameters=point, person_data=new_people)
    assert matches == [("participant",)]
    graph = scored.build()
    assert {rv.name for rv in graph.free_RVs} == {"theta"}
    assert not any(rv in graph.free_RVs for rv in [graph["item_intercept"]])
    assert scored.prepared.cohort.people.tolist() == ["new"]
    np.testing.assert_array_equal(scored.prepared.cohort.person_group, [1])
    np.testing.assert_allclose(scored.prepared.parameters.regressions[1].design.X, [[30.0]])
    node = graph["theta"].owner
    mean, _ = node.op.dist_params(node)
    mean = pytensor.function([], mean, mode="JAX")()
    np.testing.assert_allclose(mean, [[7.0]], atol=1e-12)
    correlation = pm.draw(graph["theta_correlation_marginal"], random_seed=12)
    posterior = xr.Dataset(
        {"theta_correlation_marginal": (("trait", "trait_aux"), correlation)},
        coords={"trait": ["T"], "trait_aux": ["T"]},
    ).expand_dims(chain=[0], draw=[0])
    scored.attach_samples(xr.DataTree.from_dict({"posterior": posterior}))
    metadata = scored.idata["posterior"]["theta_correlation_marginal"].attrs
    assert metadata["N"] == 1
    assert metadata["weighting"] == "empirical_person_proportions"
    assert metadata["reference_population"] == "current analysis persons"
    fixed = scored.idata["fixed_parameters"].to_dataset()
    np.testing.assert_array_equal(fixed.regression_coefficient_id, point.regression_coefficient_id)
    np.testing.assert_array_equal(
        fixed.regression_coefficient_regression_index, point.regression_coefficient_regression_index
    )
    assert "regression_sd" not in graph.named_vars
    for name, value in fixed.data_vars.items():
        xr.testing.assert_equal(
            value.reset_coords(drop=True),
            point[name].sel({dim: value[dim] for dim in value.dims}).reset_coords(drop=True),
        )
    xr.testing.assert_identical(reference.idata, before)
    path = tmp_path / "custom-id-scoring.nc"
    scored.idata.to_netcdf(path, engine="h5netcdf")
    restored = fc.Model(scored.prepared)
    rescored = fc.score_model(restored, new_answers, person_data=new_people)
    xr.testing.assert_identical(
        rescored.prepared.parameters.regressions[1].design.X,
        scored.prepared.parameters.regressions[1].design.X,
    )
    assert {rv.name for rv in rescored.build().free_RVs} == {"theta"}


def test_scoring_parameter_selection_prioritizes_explicit_then_fixed_then_posterior():
    reference = mixed_model()
    responses = {
        name: data.responses for name, data in zip(("fc", "items"), mixed_inputs(), strict=True)
    }
    with pytest.raises(TypeError, match="reference must be a Model"):
        fc.score_model(reference.idata, responses)
    point = workflow_point(reference).drop_dims("person")
    supplied_posterior(reference, point, inference_method="mcmc")
    scored = fc.score_model(reference, responses)
    assert scored.idata.attrs["point_source"] == "posterior_mean"
    xr.testing.assert_allclose(
        scored.idata["fixed_parameters"].to_dataset().reset_coords(drop=True), point
    )
    reference.idata["fixed_parameters"] = point
    scored = fc.score_model(reference, responses)
    assert scored.idata.attrs["point_source"] == "fixed_parameters"
    xr.testing.assert_identical(
        scored.idata["fixed_parameters"].to_dataset().reset_coords(drop=True), point
    )
    explicit = point.copy(deep=True)
    explicit["item_intercept"].values[:] = 0.8
    scored = fc.score_model(reference, responses, parameters=explicit)
    assert scored.idata.attrs["point_source"] == "explicit_parameters"
    fixed = scored.idata["fixed_parameters"].to_dataset().reset_coords(drop=True)
    xr.testing.assert_identical(fixed, explicit)
    explicit["item_intercept"].values[:] = 5.0
    np.testing.assert_array_equal(fixed["item_intercept"], 0.8)
    assert not fixed["item_intercept"].values.flags.writeable
    rescored = fc.score_model(scored, responses, parameters=point)
    assert rescored.prepared.fixed_parameters.identical(point)
    assert scored.prepared.fixed_parameters.identical(fixed)


def test_setting_reference_priors_preserves_an_existing_scoring_layout():
    import pymc as pm

    reference = mixed_model()
    responses = {"fc": mixed_inputs()[0].responses}
    scored = fc.score_model(
        reference, responses, parameters=workflow_point(reference).drop_dims("person")
    )
    original_prepared = scored.prepared
    (intercept,) = original_prepared.parameters.blocks_by_kind["item_intercept"]
    original_prior = intercept.priors["intercept"]

    reference.set_priors({"items.intercept": pm.Normal.dist(mu=3, sigma=1)})

    assert (
        scored.prepared.parameters.blocks_by_kind["item_intercept"][0].priors["intercept"]
        is original_prior
    )
    assert np.isfinite(scored.build().compile_logp()(scored.build().initial_point()))


def test_optional_noncentered_scoring_roundtrip_uses_final_theta_without_raw_samples(tmp_path):
    import pandas as pd
    import pytensor
    import pytensor.tensor as pt
    from pytensor.graph.replace import graph_replace
    from pytensor.graph.traversal import ancestors

    reference = fc.Model(
        fc.PreparedData.from_inputs(mixed_inputs(), theta_parameterization="noncentered")
    )
    reference.add_regressions(
        {
            "theta": fc.Regression(
                "age", pd.DataFrame({"person_id": [1, 2], "age": [10.0, 30.0]}), id="person_id"
            ),
            ("fc", "loading_magnitude"): fc.Regression(
                "1", pd.DataFrame({"id": list("abcdefghi")}), id="id"
            ),
        }
    )
    point = workflow_point(reference)
    coefficient = reference.prepared.parameters.layouts["regression_coefficient"]
    theta_coefficients = coefficient.entry_data.target_kind.values == "theta"
    point["regression_coefficient"].values[theta_coefficients] = [0.15, -0.25]
    covariance = np.array([[1.0, 0.45], [0.45, 1.0]])
    point["covariance"].values[:] = covariance
    supplied_posterior(reference, point, inference_method="mcmc")
    assert "theta_raw" not in reference.idata["posterior"]
    reference.idata.to_netcdf(tmp_path / "optional-noncentered.nc", engine="h5netcdf")
    restored = fc.Model(reference.prepared)
    with xr.open_datatree(tmp_path / "optional-noncentered.nc", engine="h5netcdf") as stored:
        assert set(stored.groups) == set(restored.idata.groups) | {"/posterior"}
        xr.testing.assert_identical(
            stored.posterior.to_dataset(), reference.idata.posterior.to_dataset()
        )
        restored.attach_samples(stored.load())
    assert restored.prepared.parameters.population.theta_parameterization == "noncentered"
    assert restored.build()["theta_raw"] in restored.build().free_RVs
    xr.testing.assert_allclose(fc.parameter_point(restored).theta, point.theta)
    likelihood = fc.log_likelihood(restored, store=False, progressbar=False)
    assert likelihood.sizes["obs"] == restored.prepared.design_dataset.sizes["obs"]
    assert np.isfinite(likelihood).all()

    responses = {}
    for channel, data in zip(("fc", "items"), mixed_inputs(), strict=True):
        frame = data.responses.frame.copy(deep=True)
        frame["person_id"] = frame.person_id.map(lambda value: 7 if value == 1 else 8)
        responses[channel] = fc.ResponseTable(frame, format=data.responses.format)
    people = pd.DataFrame({"person_id": [7, 8], "age": [50.0, 70.0]})
    scored = fc.score_model(restored, responses, person_data=people)
    graph = scored.build()
    assert scored.prepared.parameters.population.theta_parameterization == "noncentered"
    assert {rv.name for rv in graph.free_RVs} == {"theta_raw"}
    for layout in scored.prepared.parameters.layouts.values():
        if layout.point_parameter:
            assert not set(graph.free_RVs).intersection(ancestors([graph[layout.kind]]))
    raw = pt.dmatrix("new_person_raw")
    final = graph_replace(graph["theta"], replace={graph["theta_raw"]: raw})
    evaluate = pytensor.function([raw], final, mode="JAX")
    values = np.array([[0.2, -0.4], [-0.3, 0.5]])
    expected_mean = np.array([[30.0], [50.0]]) @ point["regression_coefficient"].values[
        theta_coefficients
    ].reshape(1, 2)
    np.testing.assert_allclose(
        evaluate(values), expected_mean + values @ np.linalg.cholesky(covariance).T, atol=1e-12
    )
    scored.idata.to_netcdf(tmp_path / "optional-noncentered-scoring.nc", engine="h5netcdf")
    rescored = fc.Model(scored.prepared)
    with xr.open_datatree(
        tmp_path / "optional-noncentered-scoring.nc", engine="h5netcdf"
    ) as stored:
        assert set(stored.groups) == set(rescored.idata.groups)
        assert "posterior" not in stored
        xr.testing.assert_identical(
            stored.fixed_parameters.to_dataset(),
            scored.prepared.result_metadata["fixed_parameters"],
        )
        xr.testing.assert_identical(stored.design.to_dataset(), scored.prepared.design_dataset)
    assert rescored.prepared.parameters.population.theta_parameterization == "noncentered"
    assert {rv.name for rv in rescored.build().free_RVs} == {"theta_raw"}


def test_point_scoring_preserves_spike_final_coefficient():
    import pandas as pd

    reference = mixed_model()
    people = pd.DataFrame(dict(person_id=[1, 2], site=["A", "B"]))
    reference.add_dif_terms(
        "items.intercept", person_data=people, groups="site", prior="spike_and_slab"
    )
    included = np.array([1, 0, 1, 0, 1])
    slab = np.array([1.5, -3.0, 0.5, -2.0, 2.0])
    paired = included * slab
    assert paired.mean() != included.mean() * slab.mean()
    draws = (
        workflow_point(reference)
        .drop_dims("person")
        .expand_dims(chain=[0], draw=range(5))
        .copy(deep=True)
    )
    draws["regression_coefficient"].values[0, :, 0] = paired
    reference.attach_samples(
        xr.DataTree.from_dict({"posterior": reference.prepared.annotate_coordinates(draws)})
    )
    responses = {
        name: source.responses for name, source in zip(("fc", "items"), mixed_inputs(), strict=True)
    }
    scored = reference.score_model(responses, person_data=people)
    np.testing.assert_allclose(
        scored.prepared.fixed_parameters.regression_coefficient, [paired.mean()]
    )
    assert {rv.name for rv in scored.build().free_RVs} == {"theta"}


def test_shared_correlation_mean_requires_admissible_joint_point():
    import pandas as pd

    source = mixed_inputs()[1]
    people = pd.DataFrame({"person_id": [1, 2], "school": ["A", "B"]})
    reference = fc.Model().prepare(
        source,
        person_data=people,
        population=fc.PopulationSpec(
            group="school",
            reference_group="A",
            theta_residual_scale="group",
            theta_correlation="shared",
        ),
    )
    points = [
        labelled_point(
            reference,
            {
                "population_mean": [[0.0, 0.0], [0.1, -0.2]],
                "covariance": [[[1.0, 0.5], [0.5, 1.0]], [[a, 1.0], [1.0, b]]],
                "loading": [1.0, 1.0],
                "item_intercept": [0.2],
                "lower_asymptote": [0.0],
                "upper_asymptote": [1.0],
                "category_intercept": [0.0, -0.3, -0.8],
            },
        )
        for a, b in [(1.0, 4.0), (4.0, 1.0)]
    ]
    posterior = xr.concat(points, dim=pd.Index([3, 9], name="draw")).expand_dims(chain=[0])
    reference.attach_samples(
        xr.DataTree.from_dict({"posterior": reference.prepared.annotate_coordinates(posterior)}),
        assume_same_batch=True,
    )
    # Both draws have correlation 0.5, but the second group's mean has 1 / 2.5.
    with pytest.raises(ValueError, match="declared shared R"):
        reference.score_model(source.responses, person_data=people)
    joint = fc.parameter_point(reference, draw=(0, 3), include_person=False)
    scored = reference.score_model(source.responses, person_data=people, parameters=joint)
    np.testing.assert_allclose(scored.idata.fixed_parameters.covariance, points[0].covariance)


def test_failed_approximation_application_preserves_reference(monkeypatch):
    source = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}))
    reference = fc.Model(source)
    graph = reference.build()
    (intercept,) = set(graph.free_RVs).intersection(ancestors([graph["statement_intercept"]]))
    attach_prior_draws(reference, [intercept.name, "covariance"], seed=61)
    prior = reference.posterior_approximation(var_names=[intercept.name], random_seed=62)
    before = reference.idata.copy(deep=True)
    fixed = prior.fixed_parameters.copy(deep=True)
    nodes = dict(graph.named_vars)
    scored = reference.score_model(
        pair_responses("new"), calibration="posterior", approximation=prior
    )

    def fail(self, candidate, fixed):
        assert candidate is not graph
        raise ValueError("failed application")

    with monkeypatch.context() as patch:
        patch.setattr(fc.PosteriorApproximation, "apply_to_model", fail)
        with pytest.raises(ValueError, match="failed application"):
            scored.build()
    assert reference.build() is graph and dict(graph.named_vars) == nodes
    xr.testing.assert_identical(reference.idata, before)
    xr.testing.assert_identical(prior.fixed_parameters, fixed)
    assert scored.build() is not graph


def test_rebuilt_model_scores_new_people_with_fixed_final_parameters():
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    model.attach_samples(ranking_samples(model))
    response = fc.ResponseTable(
        pd.DataFrame(
            {
                "person_id": [999],
                "block_id": ["B1"],
                "response": [(2, 1, 3)],
            }
        ),
        format="block_long",
    )
    scored = fc.score_model(model, response)
    assert scored.prepared.coords["person"].tolist() == [999]
    assert "fixed_parameters" in scored.idata
    assert "theta" in scored.build().named_vars
    assert "theta" not in scored.idata["fixed_parameters"]


def test_runtime_covariate_encoder_is_reused_for_scoring(monkeypatch):
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    people = pd.DataFrame({"person_id": [101, 102], "age": [20.0, 40.0]})
    model.add_regressions("theta ~ age", person_data=people)
    plan = model.prepared.parameters.regressions[0]
    assert "encoder" in plan.design.attrs
    monkeypatch.setattr(
        "formulae.design_matrices",
        lambda *a, **k: pytest.fail("training formula recompiled"),
    )
    keys = pd.DataFrame({"person_id": [999]})
    new = pd.DataFrame({"person_id": [999], "age": [30.0]})
    matrix = replay_design(plan.design, new, keys)
    assert matrix.sizes["row"] == 1
    assert matrix.term.values.tolist() == plan.design.term.values.tolist()
