"""Native task snapshots, initialization, translation and controlled transitions."""

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pymc as pm
import pytest
from numpy.testing import assert_allclose

from pyfcirt.inference.task import TaskGraph, run_chain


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
