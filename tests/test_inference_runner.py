"""Actual graph/output conversion with controlled transitions, never posterior MCMC."""

from types import SimpleNamespace

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pymc as pm
import pytest
from numpy.testing import assert_allclose

from pyfcirt.inference.runner import sample_task
from pyfcirt.inference.task import TaskGraph, run_chain


@pytest.fixture
def controlled_task(monkeypatch):
    import pyfcirt.inference.runner as runner

    labels = np.array([1, "1"], dtype=object)
    with pm.Model(coords={"person": labels, "item": labels}) as model:
        a = pm.Normal("a", shape=2, dims="item")
        x = pm.Normal("x", shape=2, dims="person")
        pm.Normal("response", a + x, observed=np.zeros(2), dims="person")
        pm.Deterministic("total", a + x)
    graph = TaskGraph.from_model(model, extra_outputs={"runtime": a + x})
    initialize = blackjax.nuts.init

    def adapt(key, position, **settings):
        state = initialize(jax.tree.map(lambda x: x + 1, position), graph.logdensity)
        return state, dict(
            step_size=jnp.asarray(0.2),
            inverse_mass_matrix=jnp.ones(4),
        )

    def nuts(logdensity, *args, **settings):
        def step(key, state):
            position = jax.tree.map(lambda x: x + 1, state.position)
            return initialize(position, logdensity), SimpleNamespace(
                is_divergent=False,
                energy=3.0,
                num_trajectory_expansions=1,
                num_integration_steps=4,
                acceptance_rate=0.8,
                trajectory_leftmost_state=state,
            )

        return SimpleNamespace(step=step)

    nuts.init = initialize
    monkeypatch.setattr(runner, "warmup", adapt)
    monkeypatch.setattr(blackjax, "nuts", nuts)
    return graph


@pytest.mark.parametrize("parallel", [False, True])
def test_common_output_retains_typed_coordinates_and_actual_final_logp(
    controlled_task, monkeypatch, parallel
):
    import pyfcirt.inference.runner as runner

    monkeypatch.setattr(runner.jax, "local_device_count", lambda: 2 if parallel else 1)
    graph = controlled_task
    compile_initial_point = type(graph.model)._make_initial_point
    compilations = []

    def track_initializer(model, **options):
        compilations.append(options["overrides"])
        return compile_initial_point(model, **options)

    monkeypatch.setattr(type(graph.model), "_make_initial_point", track_initializer)

    def extra_step(key, position):
        return {**position, "x": position["x"] + 2}, {"extra_move": 2}

    assert set(graph.model_output_names) == {"a", "x", "total"}
    result, metadata = sample_task(
        graph,
        draws=np.int64(3),
        tune=2,
        chains=2,
        random_seed=123,
        var_names=["x", "a"],
        extra_step=extra_step,
    )
    posterior = result["posterior"].to_dataset()
    statistics = result["sample_stats"].to_dataset()
    assert posterior.person.values.tolist() == [1, "1"]
    assert posterior.item.values.tolist() == [1, "1"]
    assert set(posterior.data_vars) == {"x", "a"} and "runtime" not in posterior
    assert "nuts_energy" in statistics and "energy" not in statistics
    assert_allclose(statistics.nuts_energy, 3)
    assert_allclose(statistics.extra_move, 2)
    assert_allclose(posterior.x.diff("draw"), 3)
    assert metadata["chain_method"] == ("parallel" if parallel else "vectorized")
    for name in ["compile_seconds", "warmup_seconds", "sampling_seconds", "postprocessing_seconds"]:
        assert metadata[name] >= 0
    assert metadata["random_seed"] == 123
    assert compilations == [None]
    assert type(metadata["draws"]) is int and metadata["draws"] == posterior.sizes["draw"]
    assert metadata["chains"] == posterior.sizes["chain"]
    assert metadata["target_accept"] == 0.8
    assert "calibration_bank" not in result
    assert "bank_row" not in statistics
    for chain in range(2):
        for draw in range(3):
            point = {name: jnp.asarray(posterior[name][chain, draw].values) for name in ("a", "x")}
            assert_allclose(statistics.lp[chain, draw], graph.logdensity(point), atol=1e-12)


@pytest.mark.parametrize(
    "settings",
    [
        {"draws": True},
        {"chains": 0},
        {"tune": 0},
        {"target_accept": float("nan")},
        {"initial_step_size": float("inf")},
        {"random_seed": True},
        {"dense_mass": None},
        {"progressbar": True},
        {"var_names": "x"},
    ],
)
def test_controls_fail_before_any_graph_or_sampler_access(settings):
    with pytest.raises((ValueError, TypeError)):
        sample_task(None, **settings)


def test_storage_and_initial_values_fail_before_sampling(controlled_task):
    for names in [[], ["runtime"], ["x", "x"]]:
        with pytest.raises(ValueError, match="Storage"):
            sample_task(controlled_task, var_names=names)
    with pytest.raises(ValueError, match="initial-value"):
        sample_task(controlled_task, chains=2, initvals=[{}])


def test_chain_finishes_with_density_and_gradient_at_retained_position(controlled_task):
    graph = controlled_task
    (position,) = graph.initial_positions([11])
    initial = blackjax.nuts.init(position, graph.logdensity)

    def extra_step(key, position):
        return {**position, "x": position["x"] + 2}, None

    final, (positions, info) = run_chain(
        jax.random.key(12),
        initial,
        logdensity=graph.logdensity,
        draws=2,
        step_size=0.2,
        inverse_mass_matrix=jnp.ones(4),
        extra_step=extra_step,
    )
    assert_allclose(final.position["x"], positions["x"][-1])
    assert_allclose(final.logdensity, graph.logdensity(final.position))
    expected = {
        "x": -2 * final.position["x"] - final.position["a"],
        "a": -2 * final.position["a"] - final.position["x"],
    }
    for name, gradient in expected.items():
        assert_allclose(final.logdensity_grad[name], gradient)
    assert_allclose(info.nuts.energy, [3, 3])


def test_unseeded_runner_records_replayable_entropy(controlled_task, monkeypatch):
    graph = controlled_task
    initialize = TaskGraph.initial_positions
    seeds_used = []

    def track_seeds(self, seeds, *, initvals):
        seeds_used.append(tuple(seeds))
        return initialize(self, seeds, initvals=initvals)

    monkeypatch.setattr(TaskGraph, "initial_positions", track_seeds)
    options = dict(draws=1, tune=1, chains=1)
    original, metadata = sample_task(graph, **options)
    replay, _ = sample_task(graph, **options, random_seed=metadata["random_seed"])
    assert seeds_used[0] == seeds_used[1]
    assert original.equals(replay)


def test_native_initializers_honor_distinct_chain_values(controlled_task):
    starts = [{"a": [1.0, 2.0]}, {"a": [3.0, 4.0]}]
    positions = controlled_task.initial_positions([11, 12], initvals=starts)
    assert_allclose(positions[0]["a"], starts[0]["a"])
    assert_allclose(positions[1]["a"], starts[1]["a"])


@pytest.mark.parametrize("nested", [False, True])
def test_native_parameter_support_survives_jax_translation(nested):
    import pytensor.tensor as pt
    from pytensor.compile.builders import OpFromGraph

    with pm.Model() as model:
        pm.Normal("a")
        x = pm.HalfNormal("x", sigma=1)
        if nested:
            p = pt.scalar("p")
            inner = OpFromGraph([p], [pm.logp(pm.Bernoulli.dist(p=p), 1)], inline=False)
            pm.Potential("y", OpFromGraph([p], [inner(p)], inline=False)(x))
        else:
            pm.Bernoulli("y", p=x, observed=1)
    graph = TaskGraph.from_model(model)
    assert np.isfinite(
        graph.logdensity({"a": jnp.asarray(0.0), "x_log__": jnp.asarray(np.log(0.5))})
    )
    assert np.isneginf(
        graph.logdensity({"a": jnp.asarray(0.0), "x_log__": jnp.asarray(np.log(1.2))})
    )


@pytest.mark.parametrize("nested", [False, True])
def test_untranslatable_native_assertions_are_rejected_instead_of_ignored(nested):
    import pytensor.tensor as pt
    from pytensor.compile.builders import OpFromGraph
    from pytensor.raise_op import Assert

    with pm.Model() as model:
        pm.Normal("a")
        x = pm.Normal("x")
        p = pt.scalar("p")
        expression = Assert("p < 1")(-(p**2), p < 1)
        expression = (
            OpFromGraph([p], [expression], inline=False)(x)
            if nested
            else Assert("x < 1")(-(x**2), x < 1)
        )
        pm.Potential("check", expression)
    with pytest.raises(ValueError, match="assertion"):
        TaskGraph.from_model(model)


@pytest.mark.parametrize("registered", [False, True])
def test_mutable_external_inputs_require_native_registration_and_are_isolated(registered):
    import pytensor

    with pm.Model() as model:
        mu = pm.Data("mu", np.zeros(2)) if registered else pytensor.shared(np.zeros(2))
        pm.Normal("a")
        pm.Normal("x", mu=mu, shape=mu.shape)
        pm.Deterministic("mean", mu + 1)
    if not registered:
        with pytest.raises(ValueError, match="pm.Data"):
            TaskGraph.from_model(model)
        return
    graph = TaskGraph.from_model(model)
    mu.set_value(np.ones(3))
    (position,) = graph.initial_positions([11])
    assert position["x"].shape == (2,)
    density_before = graph.logdensity(position)
    graph.model.set_data("mu", np.ones(2))
    assert np.isfinite(density_before)
    assert_allclose(graph.logdensity(position), density_before)
    (mean,) = graph.compile_outputs(("mean",))(position)
    assert_allclose(mean, np.ones(2))


def test_observed_shared_inputs_and_output_assertions_follow_the_same_boundary():
    import pytensor
    from pytensor.raise_op import Assert

    with pm.Model() as model:
        pm.Normal("a")
        x = pm.Normal("x")
        pm.Normal("y", x, observed=pytensor.shared(np.array(0.2)))
    with pytest.raises(ValueError, match="pm.Data"):
        TaskGraph.from_model(model)
    with pm.Model() as output_model:
        x = pm.Normal("x")
        pm.Deterministic("checked", Assert("x<1")(x, x < 1))
    with pytest.raises(ValueError, match="assertion"):
        TaskGraph.from_model(output_model)


def test_native_task_and_runtime_outputs_reuse_rv_coordinates_without_a_bank():
    with pm.Model() as model:
        a = pm.Normal("a")
        x = pm.LogNormal("x", mu=a, sigma=0.7)
    graph = TaskGraph.from_model(model, extra_outputs={"prior": pm.logp(x, x)})
    (position,) = graph.initial_positions([10], initvals={"a": 0.2, "x": 1.1})
    assert not hasattr(graph, "bank")
    evaluate = graph.compile_outputs(("x", "prior", "a"))
    x, prior, a = evaluate(position)
    assert_allclose(a, 0.2)
    assert_allclose(x, 1.1)
    expected = -0.5 * ((np.log(1.1) - 0.2) / 0.7) ** 2 - np.log(0.7 * 1.1) - 0.5 * np.log(2 * np.pi)
    assert_allclose(prior, expected, atol=1e-12)


@pytest.mark.parametrize("change_clone", [False, True])
def test_task_export_uses_construction_time_observations(change_clone):
    from scipy.stats import norm

    from pyfcirt.inference.runner import _native_result
    from pyfcirt.inference.task import NutsStats

    with pm.Model(coords={"row": ["first", "second"]}) as model:
        data = pm.Data("data", np.array([0.0, 1.0]), dims="row")
        x = pm.Normal("x")
        pm.Normal("y", x, observed=data, dims="row")
        pm.Deterministic("residual", data - x, dims="row")
    graph = TaskGraph.from_model(model)
    changed = graph.model if change_clone else model
    changed.set_data("data", np.array([8.0]), coords={"row": ["replacement"]})
    changed.named_vars_to_dims["residual"] = ("wrong",)
    positions = {"x": jnp.array([[0.25]])}
    stats = NutsStats(*(jnp.zeros((1, 1)) for _ in range(5)))
    result = _native_result(graph, positions, stats, ["x", "residual"], extra_statistics={})
    assert result.posterior.row.values.tolist() == ["first", "second"]
    assert result.observed_data.row.values.tolist() == ["first", "second"]
    assert_allclose(result.observed_data.y, [0, 1])
    assert_allclose(result.posterior.residual, [[[-0.25, 0.75]]])
    expected = norm.logpdf(0.25) + norm.logpdf([0, 1], loc=0.25).sum()
    assert_allclose(result.sample_stats.lp, expected)


def test_task_initialization_uses_frozen_data():
    with pm.Model(coords={"row": ["a", "b"]}) as model:
        center = pm.Data("center", np.array([2.0, -3.0]), dims="row")
        pm.Normal("x", mu=center, dims="row")
    graph = TaskGraph.from_model(model)
    model.set_data("center", np.array([8.0]), coords={"row": ["new"]})
    graph.model.set_data("center", np.ones(3), coords={"row": ["c", "d", "e"]})
    (initial,) = graph.initial_positions([8])
    assert_allclose(initial["x"], [2, -3])
    assert_allclose(graph.logdensity(initial), -np.log(2 * np.pi))
    (override,) = graph.initial_positions([9], initvals={"x": [1.0, 2.0]})
    assert_allclose(override["x"], [1, 2])


@pytest.mark.parametrize("implementation", ["threefry2x32", "rbg"])
def test_key_generation_respects_declared_prng(controlled_task, implementation):
    def retain_key(key, position):
        assert str(jax.random.key_impl(key)) == implementation
        return position, {"words": jax.random.key_data(key)}

    def run(seed):
        samples, metadata = sample_task(
            controlled_task, draws=2, tune=1, chains=1, random_seed=seed, extra_step=retain_key
        )
        assert metadata["random_seed"] == seed
        return samples.sample_stats.words.values

    with jax.default_prng_impl(implementation):
        seed = 2**100 + 7
        original = run(seed)
        np.testing.assert_array_equal(original, run(seed))
        assert not np.array_equal(original, run(7))
        assert not np.array_equal(original[:, 0], original[:, 1])
