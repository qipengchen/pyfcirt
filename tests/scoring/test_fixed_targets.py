"""Fixed final parameters, conditional densities and new-person graph targets."""

import numpy as np
import pymc as pm
import pytest
import xarray as xr
from pytensor.graph.traversal import ancestors

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_inputs, pair_input
from tests.factories.samples import labelled_point, workflow_point
from tests.factories.scoring import gtum_block_effect_model, gtum_fixed_point


def test_scoring_fixes_final_nodes_and_owns_independent_state(monkeypatch):
    inputs = mixed_inputs()
    reference = fc.Model().prepare(inputs)
    point = workflow_point(reference).drop_dims("person")
    before = reference.idata.copy(deep=True)
    calls = []

    def capture(**kwargs):
        graph = pm.modelcontext(None)
        calls.append((graph, kwargs))
        assert {rv.name for rv in graph.free_RVs} == {"theta"}
        return xr.DataTree.from_dict(
            {
                "posterior": xr.Dataset(
                    {"theta": (("chain", "draw", "person", "trait"), np.zeros((1, 2, 2, 2)))},
                    coords={
                        "chain": [0],
                        "draw": [0, 1],
                        "person": np.asarray(graph.coords["person"], dtype=object),
                        "trait": np.asarray(graph.coords["trait"], dtype=object),
                    },
                )
            }
        )

    monkeypatch.setattr(pm, "sample", capture)
    responses = {}
    for channel, data in zip(("fc", "items"), inputs, strict=True):
        frame = data.responses.frame.copy(deep=True)
        frame["person_id"] = frame.person_id.map(lambda value: 7 if value == 1 else 8)
        responses[channel] = fc.ResponseTable(frame, format=data.responses.format)
    scored = reference.score(responses, parameters=point, draws=2, tune=0)
    assert scored is not reference and scored.build() is not reference.build()
    assert calls[0][1]["draws"] == 2
    assert calls[0][1]["nuts_sampler"] == "blackjax"
    assert scored.idata.attrs["sampling_nuts_sampler"] == "blackjax"
    assert scored.prepared.cohort.people.tolist() == [7, 8]
    xr.testing.assert_identical(
        scored.idata["fixed_parameters"].to_dataset().reset_coords(drop=True), point
    )
    xr.testing.assert_identical(reference.idata, before)
    assert [u.response_format for u in scored.prepared.design.units] == [
        "rank",
        "pick",
        "mole",
        None,
        None,
    ]
    assert "cohort" not in scored.idata.attrs


def test_conditional_joint_density_and_gradient_match_scalar_target():
    import pandas as pd
    from numpy.testing import assert_allclose

    data = fc.FCInput(
        {"traits": {"A": ["a"], "B": ["b"]}, "blocks": {"pair": ["a", "b"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["new"], "block_id": ["pair"], "response": [[1, 2]]}),
            format="block_long",
        ),
    )
    reference = fc.Model(fc.PreparedData.from_inputs(data))
    parameters = labelled_point(
        reference,
        {
            "loading": [1.0, 1.2],
            "statement_intercept": [0.0, 0.3],
            "population_mean": [[0.0, 0.0]],
            "covariance": np.eye(2),
        },
    )
    scored = fc.score_model(reference, data.responses, parameters=parameters)
    graph = scored.build()
    theta = np.array([[0.4, -0.2]])
    p = 1 / (1 + np.exp(-(theta[0, 0] - 1.2 * theta[0, 1] + 0.3)))
    expected = -0.5 * np.sum(theta**2) - np.log(2 * np.pi) + np.log(p)
    assert_allclose(graph.compile_logp(mode="JAX")({"theta": theta}), expected, atol=1e-12)
    assert_allclose(
        graph.compile_dlogp(mode="JAX")({"theta": theta}),
        [-0.4 + 1 - p, 0.2 - 1.2 * (1 - p)],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "response_format,order",
    [("rank", [2, 1, 3]), ("pick", [2, None, None]), ("mole", [1, None, None, 4])],
)
def test_partial_scoring_density_and_gradient_match_enumerated_complete_orders(
    response_format, order
):
    import pandas as pd
    from numpy.testing import assert_allclose

    from tests.reference.mgppm import partial_logp

    size = len(order)
    statements = [f"s{i}" for i in range(size)]
    data = fc.FCInput(
        {
            "traits": {f"T{i}": [statement] for i, statement in enumerate(statements)},
            "blocks": {"block": statements},
        },
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["new"], "block_id": ["block"], "response": [order]}),
            format="block_long",
        ),
        response_format=response_format,
    )
    reference = fc.Model(fc.PreparedData.from_inputs(data))
    loading = np.linspace(1.0, 1.3, size)
    intercept = np.linspace(0.0, 0.3, size)
    theta = np.linspace(-0.4, 0.6, size)
    parameters = labelled_point(
        reference,
        {
            "loading": loading,
            "statement_intercept": intercept,
            "population_mean": np.zeros((1, size)),
            "covariance": np.eye(size),
        },
    )
    scored = fc.score_model(reference, data.responses, parameters=parameters)

    def independent_target(values):
        utility = loading * values - intercept
        return (
            -0.5 * np.sum(values**2) - size / 2 * np.log(2 * np.pi) + partial_logp(utility, order)
        )

    graph = scored.build()
    point = {"theta": theta[None, :]}
    assert_allclose(graph.compile_logp(mode="JAX")(point), independent_target(theta), atol=1e-12)
    step = 1e-5
    expected_gradient = [
        (
            independent_target(theta + step * direction)
            - independent_target(theta - step * direction)
        )
        / (2 * step)
        for direction in np.eye(size)
    ]
    assert_allclose(graph.compile_dlogp(mode="JAX")(point), expected_gradient, atol=1e-9, rtol=1e-8)


def test_new_person_gtum_scoring_preserves_native_person_effect_shape(tmp_path):
    import pandas as pd

    model = gtum_block_effect_model()
    parameters = gtum_fixed_point(model)
    responses = fc.ResponseTable(
        pd.DataFrame(
            {
                "person_id": [7, 8],
                "block_id": ["triple"] * 2,
                "statement_1": ["a"] * 2,
                "statement_2": ["b"] * 2,
                "response": [0, 1],
            }
        ),
        format="comparison_long",
    )
    scored = fc.score_model(model, responses, parameters=parameters)
    assert scored.prepared.calibration_identity == model.prepared.calibration_identity
    graph = scored.build()
    assert len(graph.free_RVs) == 2 and graph["theta"] in graph.free_RVs
    effect_ancestors = set(ancestors([graph["person_block_effect"]]))
    assert len(effect_ancestors.intersection(graph.free_RVs)) == 1
    assert graph["person_block_effect"].type.shape == (2,)
    effect = scored.prepared.parameters.layouts["person_block_effect"]
    assert effect.entry_data.component.values.tolist() == ["observation", "observation"]
    reference = model.prepared.parameters.layouts["person_block_effect"]
    assert np.all(
        effect.entry_data.summary_default.values == reference.entry_data.summary_default.values[0]
    )
    assert fc.coef(scored, var_names="person_block_effect").empty
    assert np.isfinite(graph.compile_logp(mode="JAX")(graph.initial_point(random_seed=81)))
    scored.idata.to_netcdf(tmp_path / "gtum-person-effect.nc", engine="h5netcdf")
    restored = fc.Model(scored.prepared)
    with xr.open_datatree(tmp_path / "gtum-person-effect.nc", engine="h5netcdf") as stored:
        assert set(stored.groups) == set(restored.idata.groups)
        assert "posterior" not in stored
        xr.testing.assert_identical(
            stored.fixed_parameters.to_dataset(),
            scored.prepared.result_metadata["fixed_parameters"],
        )
        xr.testing.assert_identical(stored.design.to_dataset(), scored.prepared.design_dataset)
    assert restored.prepared.cohort.people.tolist() == [7, 8]
    assert restored.build()["person_block_effect"].type.shape == (2,)


def test_new_person_gaussian_rank_scoring_owns_fresh_augmentation(monkeypatch):
    import pandas as pd
    from pytensor.graph.traversal import ancestors

    from pyfcirt.data import prepare

    source = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}))
    reference = fc.Model(fc.PreparedData.from_inputs(source))
    parameters = labelled_point(
        reference,
        {
            "population_mean": [[0.0, 0.0]],
            "covariance": [[1.0, 0.35], [0.35, 1.0]],
            "loading": [1.0, 0.8],
            "statement_intercept": [0.0, 0.2],
            "residual_variance": [0.5, 0.5],
        },
    )
    calibration = reference.build()
    original_nodes = dict(calibration.named_vars)
    original_observed = tuple(calibration.observed_RVs)
    before = reference.idata.copy(deep=True)
    constant = reference.prepared.design_dataset.copy(deep=True)
    responses = fc.ResponseTable(
        pd.DataFrame(
            {
                "person_id": [7, 8, 9],
                "block_id": ["pair"] * 3,
                "response": [[1, 2], [2, 1], [1, 2]],
            }
        ),
        format="block_long",
    )

    def unexpected_recompilation(*args, **kwargs):
        pytest.fail("Scoring rebuilt unchanged measurement bindings")

    monkeypatch.setattr(prepare, "compile_parameters", unexpected_recompilation)
    scored = fc.score_model(reference, responses, parameters=parameters)
    graph = scored.build()
    response = model_runtime(scored).bindings.responses[0]
    auxiliary, indicator = response.augmentation
    original_auxiliary, _ = model_runtime(reference).bindings.responses[0].augmentation
    assert graph is not calibration and auxiliary is not original_auxiliary
    assert set(graph.free_RVs) == {graph["theta"], auxiliary}
    initial = graph.initial_point(random_seed=81)
    assert initial[graph.rvs_to_values[auxiliary].name].shape == (3, 1)
    original_initial = calibration.initial_point(random_seed=81)
    assert original_initial[calibration.rvs_to_values[original_auxiliary].name].shape == (1, 1)
    assert graph.named_vars_to_dims[auxiliary.name] == (
        response.batch.obs_dim,
        f"{response.batch.name}_difference",
    )
    assert len(graph.coords[response.batch.obs_dim]) == 3
    assert graph.coords["person"] == (7, 8, 9)
    assert graph.observed_RVs == [indicator]
    assert indicator is not original_observed[0]
    assert graph.named_vars_to_dims[indicator.name] == (response.batch.obs_dim,)
    assert not graph.potentials
    target_ancestors = set(ancestors(graph.observed_RVs))
    assert {graph["theta"], auxiliary} <= target_ancestors
    assert not set(calibration.free_RVs).intersection(target_ancestors)
    for name in parameters:
        assert not set(graph.free_RVs).intersection(ancestors([graph[name]]))
    unconditioned = fc.Model(prepare.prepare_scoring(reference.prepared, responses)).build()
    pruned = pm.do(
        unconditioned,
        {name: value.values for name, value in parameters.data_vars.items()},
        make_interventions_shared=False,
        prune_vars=True,
    )
    assert {node.name for node in pruned.free_RVs} == {node.name for node in graph.free_RVs}
    initial["theta"] = np.array([[0.1, 0.3], [-0.2, 0.2], [0.4, -0.3]])
    initial[graph.rvs_to_values[auxiliary].name] = np.array([[0.1], [0.0], [-0.2]])
    for compile_target in ("compile_logp", "compile_dlogp"):
        target, oracle = (getattr(m, compile_target)(mode="JAX") for m in (graph, pruned))
        np.testing.assert_allclose(target(initial), oracle(initial), atol=1e-12, rtol=1e-12)
    from scipy.stats import multivariate_normal, norm

    theta = initial["theta"]
    z = initial[graph.rvs_to_values[auxiliary].name][:, 0]
    slope = np.array([1.0, -0.8])
    sign = np.array([1, -1, 1])
    mean = sign * (theta @ slope - 0.2)
    delta = np.exp(z) - mean
    covariance = parameters.covariance.values
    logp = multivariate_normal.logpdf(theta, mean=[0, 0], cov=covariance).sum()
    logp += (norm.logpdf(delta) + z).sum()
    dtheta = -(theta @ np.linalg.inv(covariance)) + (sign * delta)[:, None] * slope
    dz = 1 - delta * np.exp(z)
    np.testing.assert_allclose(graph.compile_logp(mode="JAX")(initial), logp, atol=1e-12)
    derivative = graph.compile_dlogp(vars=[graph["theta"], auxiliary], mode="JAX")
    np.testing.assert_allclose(derivative(initial), np.r_[dtheta.ravel(), dz], atol=1e-12)
    (probability_name,) = response.batch.distribution_names
    forward = model_runtime(scored).bindings.evaluation(var_names=[probability_name])
    point = parameters.assign(theta=(("person", "trait"), theta))
    (probabilities,) = forward.evaluate_at([forward.model[probability_name]], point)
    np.testing.assert_allclose(
        probabilities[np.arange(len(mean)), response.batch.y], norm.cdf(mean), atol=1e-12
    )
    xr.testing.assert_identical(
        scored.idata["fixed_parameters"].to_dataset().reset_coords(drop=True), parameters
    )
    assert dict(calibration.named_vars) == original_nodes
    assert tuple(calibration.observed_RVs) == original_observed
    xr.testing.assert_identical(reference.idata, before)
    xr.testing.assert_identical(reference.prepared.design_dataset, constant)

    # A scheduled person without answers still has a score under the population law.
    empty = fc.ResponseTable(
        pd.DataFrame(columns=["person_id", "block_id", "response"]), format="block_long"
    )
    administration = pd.DataFrame(
        {"person_id": [10], "block_id": ["pair"], "status": ["not_administered"]}
    )
    prior_score = fc.score_model(
        reference, empty, parameters=parameters, administration=administration
    )
    prior_graph = prior_score.build()
    assert prior_graph.coords["person"] == (10,)
    assert prior_graph.free_RVs == [prior_graph["theta"]] and not prior_graph.observed_RVs
    log_det = np.linalg.slogdet(parameters.covariance.values)[1]
    np.testing.assert_allclose(
        prior_graph.compile_logp(mode="JAX")({"theta": np.zeros((1, 2))}),
        -np.log(2 * np.pi) - log_det / 2,
    )
