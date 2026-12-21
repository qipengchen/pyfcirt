"""Continuous native BlackJAX tasks for validated conditional-mode proposals."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class NutsStats(NamedTuple):
    """Scalar NUTS diagnostics published for each retained draw."""

    is_divergent: jax.Array
    energy: jax.Array
    num_trajectory_expansions: jax.Array
    num_integration_steps: jax.Array
    acceptance_rate: jax.Array


class TaskInfo(NamedTuple):
    """Native NUTS diagnostics and optional invariant-move diagnostics."""

    nuts: NutsStats
    extra: object


def warmup(
    key,
    position,
    *,
    logdensity,
    tune,
    target_accept=0.8,
    initial_step_size=1.0,
    dense_mass=False,
    max_num_doublings=10,
):
    """Reuse native window adaptation without retaining unused warmup histories."""
    # BlackJAX initializes the JAX backend on import. Allow set_platform() first.
    import blackjax

    adaptation = blackjax.window_adaptation(
        blackjax.nuts,
        logdensity,
        is_mass_matrix_diagonal=not dense_mass,
        initial_step_size=initial_step_size,
        target_acceptance_rate=target_accept,
        adaptation_info_fn=lambda state, info, adaptation: None,
        max_num_doublings=max_num_doublings,
    )
    result, _ = adaptation.run(key, position, num_steps=tune)
    return result.state, result.parameters


def run_chain(
    key,
    state,
    *,
    logdensity,
    draws,
    step_size,
    inverse_mass_matrix,
    max_num_doublings=10,
    extra_step=None,
):
    """Compose native NUTS with an optional independently valid extra transition."""
    import blackjax

    kernel = blackjax.nuts(
        logdensity, step_size, inverse_mass_matrix, max_num_doublings=max_num_doublings
    ).step

    def retained(state, key):
        nuts_key, extra_key = jax.random.split(key)
        state, info = kernel(nuts_key, state)
        diagnostics = None
        if extra_step is not None:
            position, diagnostics = extra_step(extra_key, state.position)
            # An extra move changes both the cached density and gradient.
            state = blackjax.nuts.init(position, logdensity)
        stats = NutsStats(
            info.is_divergent,
            info.energy,
            info.num_trajectory_expansions,
            info.num_integration_steps,
            info.acceptance_rate,
        )
        return state, (state.position, TaskInfo(stats, diagnostics))

    return jax.lax.scan(retained, state, jax.random.split(key, draws))


@dataclass(frozen=True)
class TaskGraph:
    """One native continuous task target and output compilation.

    Runtime extra outputs use original RV coordinates. Each evaluator receives
    a mapping keyed by the active transformed value names.
    """

    _model: object
    value_names: tuple[str, ...]
    model_output_names: tuple[str, ...]
    logdensity: Callable
    compile_outputs: Callable

    @cached_property
    def model(self):
        """Expose a detached inspection clone, keeping the task snapshot private."""
        from pymc.model.fgraph import clone_model

        return clone_model(self._model)

    def conversion_metadata(self):
        """Read observations and labelled axes from the same snapshot as initialization."""
        from pymc.backends.arviz import find_observations

        return (
            find_observations(self._model),
            self._model.coords.copy(),
            dict(self._model.named_vars_to_dims),
        )

    @classmethod
    def from_model(cls, model, *, extra_outputs=None):
        """Clone/bind a task once and compile its target and requested expressions."""
        from pymc.model.fgraph import clone_model
        from pymc.pytensorf import expand_inner_graph
        from pymc.sampling.jax import _replace_shared_variables, get_jaxified_graph
        from pytensor.compile.mode import JAX
        from pytensor.compile.sharedvalue import SharedVariable
        from pytensor.graph.fg import FunctionGraph
        from pytensor.graph.replace import graph_replace
        from pytensor.graph.traversal import ancestors, graph_inputs, walk
        from pytensor.raise_op import CheckAndRaise
        from pytensor.tensor.random.type import RandomType

        extra = {} if extra_outputs is None else dict(extra_outputs)
        registered = {*model.data_vars, *model.dim_lengths.values()}
        if any(
            isinstance(value, SharedVariable)
            and not isinstance(value.type, RandomType)
            and value not in registered
            for value in graph_inputs(
                [
                    *model.basic_RVs,
                    *model.deterministics,
                    *model.potentials,
                    *model.rvs_to_values.values(),
                    *extra.values(),
                ]
            )
        ):
            raise ValueError("Register shared task inputs with pm.Data before graph construction")
        native = clone_model(model)
        logp = native.logp(jacobian=True)
        candidates = native.free_RVs + native.deterministics
        names = [node.name for node in candidates]
        if len(names) != len(set(names)) or set(names).intersection(extra):
            raise ValueError("Task output names must be distinct from runtime and row outputs")
        relocated = (
            graph_replace(
                list(extra.values()),
                replace={node: native[name] for name, node in model.named_vars.items()},
                strict=False,
            )
            if extra
            else []
        )
        expressions = native.replace_rvs_by_values([*candidates, *relocated])
        names.extend(extra)
        graph = FunctionGraph(outputs=[logp, *expressions], clone=False)
        # Native JAX mode propagates bounds preservation into nested graph bodies.
        JAX.including("local_check_parameter_to_ninf_switch").optimizer.rewrite(graph)
        logp, *expressions = graph.outputs
        if any(
            node.owner and isinstance(node.owner.op, CheckAndRaise)
            for node in walk(graph.outputs, expand_inner_graph)
        ):
            raise ValueError("The task contains an assertion without a JAX support rewrite")
        active = set(ancestors([logp]))
        continuous = [v for v in native.value_vars if v in active]
        if not continuous or any(not value.dtype.startswith("float") for value in continuous):
            raise ValueError("The task must have continuous variables and no other discrete RVs")
        unused = set(native.value_vars) - set(continuous)
        selected = {}
        for name, expression in zip(names, expressions, strict=True):
            if unused.intersection(ancestors([expression])):
                if name in extra:
                    raise ValueError(f"{name}: output depends on variables outside the target")
                continue
            selected[name] = expression
        # All evaluators share the construction-time data, including those
        # compiled later when the runner knows which outputs to retain.
        logp, *outputs = _replace_shared_variables([logp, *selected.values()])
        expressions = dict(zip(selected, outputs, strict=True))
        value_names = tuple(v.name for v in continuous)
        model_names = tuple(name for name in selected if name not in extra)

        def compile_outputs(names, *, include_logdensity=False):
            """Compile the requested outputs in order, with optional leading density."""
            requested = [logp] if include_logdensity else []
            requested.extend(expressions[name] for name in names)
            evaluate = get_jaxified_graph(continuous, requested)

            def at_position(position):
                return evaluate(*(position[name] for name in value_names))

            return at_position

        density = compile_outputs((), include_logdensity=True)

        def logdensity(position):
            return density(position)[0]

        return cls(native, value_names, model_names, logdensity, compile_outputs)

    def initial_positions(self, seeds, *, initvals=None):
        """Use PyMC's per-chain initializers with one compilation for shared settings."""
        from pymc.initial_point import make_initial_point_fns_per_chain

        if isinstance(initvals, Mapping):
            overrides = dict(initvals)
        elif initvals is None:
            overrides = None
        else:
            overrides = list(initvals)
            if len(overrides) != len(seeds):
                raise ValueError("initvals must contain one native initial-value mapping per chain")
            overrides = [dict(values or {}) for values in overrides]
        initialize = make_initial_point_fns_per_chain(
            model=self._model, overrides=overrides, chains=len(seeds)
        )
        positions = []
        for function, seed in zip(initialize, seeds, strict=True):
            initial = function(seed)
            position = {name: jnp.asarray(initial[name]) for name in self.value_names}
            if not np.isfinite(self.logdensity(position)):
                raise ValueError("The native initial point has nonfinite task density")
            positions.append(position)
        return positions
