"""Native task graphs with controlled warmup and transition steps."""

from types import SimpleNamespace

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pymc as pm
import pytest

from pyfcirt.inference.task import TaskGraph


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
