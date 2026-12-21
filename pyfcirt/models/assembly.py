"""One runtime owner for native model construction and cached evaluation views."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from threading import Lock
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from pymc.model.fgraph import fgraph_from_model, model_from_fgraph
from pymc.pytensorf import rvs_in_graph
from pytensor import config, wrap_jax
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.replace import graph_replace
from pytensor.graph.traversal import ancestors, graph_inputs
from pytensor.tensor.variable import TensorVariable

from pyfcirt.covariates.model import build_regressions
from pyfcirt.data.projection import identity_digest
from pyfcirt.models.categorical import StableCategorical
from pyfcirt.models.graph import ParameterFactory, ResponseBinding, register_response, slot_values
from pyfcirt.models.population import MARGINAL_CORRELATION, PopulationFactory
from pyfcirt.models.priors import prior_coordinates

if TYPE_CHECKING:
    from pyfcirt.data.encoding import PreparedBatch
    from pyfcirt.data.prepare import PreparedData
    from pyfcirt.scoring.approximation import PosteriorApproximation


@dataclass(slots=True, kw_only=True)
class ModelGraph:
    """Hold actual nodes once; graph objects and caches never become saved state."""

    model: pm.Model
    prepared: PreparedData
    parameters: dict[str, TensorVariable]
    responses: tuple[ResponseBinding[PreparedBatch], ...] = ()
    sampling_outputs: frozenset[str] = frozenset()
    _forward: bool = field(default=False, repr=False)
    _calibration_graph: tuple[pm.Model, dict[str, TensorVariable]] | None = field(
        default=None, repr=False
    )
    _evaluation: ModelGraph | None = field(default=None, repr=False)
    _stochastic_finals: dict[str, TensorVariable] | None = field(
        default=None, init=False, repr=False
    )
    _point_program: tuple | None = field(default=None, init=False, repr=False)
    _point_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    @classmethod
    def build(
        cls, prepared: PreparedData, *, approximation: PosteriorApproximation | None = None
    ) -> ModelGraph:
        """Assemble frozen scopes; this is the only actual PyMC construction path."""
        population = prepared.parameters.population
        if population.regression_by_group and population.regression_name is None:
            raise ValueError("regression_by_group requires a theta Regression")
        # Construction inside another model's sampling callback must start a fresh graph.
        with pm.Model(coords=prepared.coords, model=None) as model:
            factory = ParameterFactory(prepared)
            factory.build(
                kind
                for kind in ("regression_coefficient", "regression_sd")
                if kind in factory.layouts
            )
            regressions, person_effects = build_regressions(
                prepared.parameters.regressions, factory.bindings
            )
            factory.build(
                (kind for kind in factory.layouts if kind != "covariance"), regressions=regressions
            )
            theta_regression = None
            if (plan := prepared.parameters.theta_regression) is not None:
                (target,) = plan.targets
                theta_regression = regressions[target.binding_id, target.prior_role]
            person_mean, person_covariance = PopulationFactory.build(
                population,
                parameter_factory=factory,
                regression=theta_regression,
            )
            theta = factory.bindings["theta"]
            outputs = factory.bindings.keys() | factory.reported
            if prepared.parameters.marginal_correlation:
                pm.Deterministic(
                    MARGINAL_CORRELATION,
                    wrap_jax(PopulationFactory.marginal_moments, allow_eval=False)(
                        person_mean, person_covariance
                    )[2],
                    dims=("trait", "trait_aux"),
                )
                outputs.add(MARGINAL_CORRELATION)
            graph = cls(
                model=model,
                prepared=prepared,
                parameters=factory.bindings,
                sampling_outputs=frozenset(outputs),
            )
            graph.responses = tuple(
                batch.specification.distribution.bind(
                    batch.specification,
                    batch,
                    ability=theta[batch.person[:, None], batch.trait],
                    values=slot_values(batch, graph.parameters, person_effects),
                )
                for batch in prepared.batches
            )
        if prepared.fixed_parameters is None and approximation is None:
            return graph
        return graph._condition_calibration(approximation)

    def sampling_names(self):
        """Select registered outputs that depend on current free variables."""
        free = set(self.model.free_RVs)
        return [
            node.name
            for node in self.model.unobserved_RVs
            if node.name in self.sampling_outputs and not free.isdisjoint(ancestors([node]))
        ]

    def _condition_calibration(self, approximation):
        """Apply the calibration values and retain the nodes scoring will consume."""
        model, prepared = self.model, self.prepared
        roots = {self.parameters["theta"].name}
        if MARGINAL_CORRELATION in model.named_vars:
            roots.add(MARGINAL_CORRELATION)
        if approximation is not None:
            # Verify the actual destination before casting any supplied native intervention.
            native, dependencies = self.calibration_source()
            finals, free = self.calibration_complement(
                native, dependencies, approximation.var_names
            )
            if missing := (finals | free) - prepared.intervention_values.keys():
                raise ValueError(f"Uncovered native calibration dependencies: {sorted(missing)}")
        fixed = {
            name: pt.constant(value, dtype=model[name].dtype)
            for name, value in prepared.intervention_values.items()
        }
        roots.update(fixed)
        # Final point values must remain available even for units with no answers.
        roots.update(prepared.parameters.point_layouts)
        if approximation is None:
            conditioned = pm.do(model, fixed, make_interventions_shared=False)
        else:
            conditioned = approximation.apply_to_model(model, fixed)
            roots.update(approximation.var_names)
            roots.update(self.sampling_outputs.intersection(conditioned.named_vars))
        roots.update(node.name for node in (*conditioned.observed_RVs, *conditioned.potentials))
        updated = self._rebind(_retain_outputs(conditioned, roots))
        if approximation is not None:
            updated._calibration_graph = model, fixed
        return updated

    @staticmethod
    def calibration_coordinates(prepared):
        """Identify shared native bindings independently of the current respondents."""
        shared = {layout.kind for layout in prepared.parameters.shared_parameters}
        coordinates = [
            (
                block.binding_id,
                block.noncentered,
                block.scale_kind,
                block.scale_power,
                role,
                positions,
                block.prior_shapes[role],
                prior_coordinates(
                    block.priors[role],
                    noncentered=block.noncentered
                    and block.scale_kind is None
                    and role not in block.centered_roles,
                ),
            )
            for block in prepared.parameters.blocks
            if block.kind in shared and len(block.free_flat)
            for role, positions in block.prior_groups
            if role in block.priors
        ]
        return identity_digest(("native-calibration-v1", config.floatX, coordinates))

    @staticmethod
    def strength_coordinates(prepared):
        """Identify extra native inputs to DIF coefficients and their value transforms."""
        return tuple(
            (
                plan.blocks[0].binding_id,
                strength.pairwise,
                strength.squared,
                strength.upper,
                prior_coordinates(strength.prior, noncentered=False),
            )
            for plan in prepared.parameters.person_effect_regressions
            if (strength := plan.dif_strength) is not None
        )

    def calibration_source(self):
        """Return the source model and its shared final-to-free dependency relation."""
        native = self.model
        if self._calibration_graph is not None:
            native, fixed = self._calibration_graph
            if fixed:
                native = pm.do(native, fixed, make_interventions_shared=False)
                self._calibration_graph = native, {}
        free = set(native.free_RVs)
        return native, {
            node: free.intersection(ancestors([node]))
            for layout in self.prepared.parameters.shared_parameters
            if (node := native.named_vars.get(layout.kind)) is not None
        }

    @staticmethod
    def calibration_groups(native, dependencies):
        """Assign each supported RV to its nearest shared final parameter kind."""
        groups, assigned = {}, set()
        finals = set(dependencies)
        for node, upstream in dependencies.items():
            # Stop at other final parameters, including a dependent bound's parent.
            direct = upstream.intersection(ancestors([node], blockers=finals - {node}))
            members = [
                rv
                for rv in native.free_RVs
                if rv in direct - assigned and np.dtype(rv.dtype).kind == "f"
            ]
            if members:
                groups[node.name] = [rv.name for rv in members]
                assigned.update(members)
        return groups

    @staticmethod
    def calibration_complement(native, dependencies, selected):
        """Find final nodes or uncovered native RVs to freeze around a prior replacement."""
        if missing := set(selected) - {rv.name for rv in native.free_RVs}:
            raise ValueError(
                f"Destination lacks selected native calibration RVs: {sorted(missing)}"
            )
        updated = {native[name] for name in selected}
        frozen = {node for node, rvs in dependencies.items() if rvs and rvs.isdisjoint(updated)}
        blocks = set(frozen)
        covariance = native["covariance"]
        components = {native["trait_correlation"], native["population_sd"]}
        if covariance in frozen:
            # A fixed covariance also supplies these two reporting components.
            frozen -= components
            blocks |= components
        remaining = set(native.free_RVs).intersection(ancestors(dependencies, blockers=blocks))
        remaining -= updated | blocks
        if discrete := sorted(rv.name for rv in remaining if np.dtype(rv.dtype).kind != "f"):
            raise ValueError(
                f"Cannot average discrete calibration dependencies {discrete}. "
                "Leave the entire final coefficient fixed or use point scoring."
            )
        return {node.name for node in frozen}, {node.name for node in remaining}

    def idata_kwargs(self, options=None):
        """Keep frozen label types at native PyMC conversion boundaries."""
        options = {} if options is None else dict(options)
        options["coords"] = {**(options.get("coords") or {}), **self.prepared.coords}
        if options.get("dims") is not None:
            # PyMC already supplies canonical axes. Only permit additional mappings.
            options["dims"] = {
                name: dims
                for name, dims in options["dims"].items()
                if name not in self.model.named_vars_to_dims
            }
        return options

    def prior_draws(self, *, draws, random_seed):
        """Draw final variables and responses together with their native coordinates."""
        responses = [response.batch.response_name for response in self.responses]
        sampled = pm.sample_prior_predictive(
            draws=draws,
            model=self.model,
            var_names=[*self.parameters, *responses],
            random_seed=random_seed,
            idata_kwargs=self.idata_kwargs(),
        )
        return xr.merge(
            (
                sampled[name].to_dataset()
                for name in ("prior", "prior_predictive")
                if name in sampled
            ),
            compat="no_conflicts",
        )

    def conditioned_names(self, outputs, available):
        """Select sampled final nodes on the path to these outputs."""
        if self._stochastic_finals is None:
            free = set(self.model.free_RVs)
            self._stochastic_finals = {
                name: node
                for name, node in self.parameters.items()
                if not free.isdisjoint(ancestors([node]))
            }
        needed = set(ancestors(outputs, blockers=self.parameters.values()))
        names = [name for name, node in self._stochastic_finals.items() if node in needed]
        if missing := set(names).difference(available):
            raise ValueError(f"Missing required final posterior nodes: {sorted(missing)}")
        return names

    def evaluate_at(self, outputs, point):
        """Evaluate native expressions at a labelled point, without drawing raw nodes."""
        if not isinstance(point, xr.Dataset) or {"chain", "draw"}.intersection(point.dims):
            raise ValueError("point must be a final-parameter Dataset without sample dimensions")
        outputs = tuple(outputs)
        names = self.conditioned_names(outputs, point.data_vars)
        inputs, values = [], []
        for name in names:
            node = self.parameters[name]
            value = np.asarray(point[name].values)
            tensor = pt.tensor(dtype=node.dtype, shape=value.shape, name=f"{name}_value")
            # Points saved on another device may differ from graph precision.
            with np.errstate(over="ignore", invalid="ignore"):
                value = tensor.type.filter(value, allow_downcast=True)
            if not np.isfinite(value).all():
                raise ValueError(
                    f"{name}: values cannot be represented as graph dtype {node.dtype}"
                )
            inputs.append(tensor)
            values.append(value)
        signature = (
            outputs,
            tuple(zip(names, (tensor.type for tensor in inputs), strict=True)),
            config.floatX,
            jax.config.x64_enabled,
            jax.config.jax_default_device,
        )
        # PyTensor's callable owns mutable input storage. Reuse the program under
        # the graph's lock and keep random/shared graphs on the one-shot path.
        with self._point_lock:
            if self._point_program is not None and self._point_program[0] == signature:
                function = self._point_program[1]
            else:
                graph = graph_replace(
                    list(outputs),
                    replace={
                        self.parameters[name]: tensor
                        for name, tensor in zip(names, inputs, strict=True)
                    },
                    strict=False,
                )
                function = pm.compile(inputs, graph, mode="JAX")
                if not rvs_in_graph(graph) and not any(
                    isinstance(node, SharedVariable) for node in graph_inputs(graph)
                ):
                    self._point_program = signature, function
            return tuple(jnp.asarray(value) for value in function(*values))

    def iter_response_parameters(self, point):
        """Evaluate native response inputs once and return them in batch order."""
        nodes = tuple(node for response in self.responses for node in response.parameters)
        values = iter(self.evaluate_at(nodes, point))
        for response in self.responses:
            yield response, tuple(next(values) for _ in response.parameters)

    def evaluation(self, *, var_names=()):
        """Reuse one native clone and attach requested existing output expressions."""
        if self._forward:
            view = self
        else:
            if self._evaluation is None:
                self._evaluation = self._clone()
            view = self._evaluation
        # Register optional outputs on the evaluation view only. In particular,
        # ranking-region integration must not enter the calibration NUTS target.
        pending = set(var_names) - view.model.named_vars.keys()
        if not pending:
            return view
        # Resolve every expression before publishing any of them on the reusable view.
        outputs = [
            output
            for response in view.responses
            for output in view._evaluation_outputs(response, pending)
        ]
        if missing := pending.difference(name for name, _, _ in outputs):
            raise ValueError(f"Unknown evaluation outputs: {sorted(missing)}")
        with view.model:
            for name, value, dims in outputs:
                pm.Deterministic(name, value, dims=dims)
        return view

    def _evaluation_outputs(self, response, pending):
        """Resolve requested expressions and their labelled axes for one response."""
        batch = response.batch
        log_name, likelihood = batch.log_probability_name, batch.log_likelihood_name
        native = response.distribution
        beta = batch.likelihood_kind == "beta"
        if beta and log_name in pending:
            raise ValueError(
                "Beta responses expose distribution parameters, not category probabilities"
            )
        distribution_names = batch.distribution_names
        requested_distribution = pending.intersection(distribution_names)
        rank = batch.likelihood_kind == "rank"
        requested_logp = log_name in pending
        requested_likelihood = likelihood in pending
        dims = (batch.obs_dim,) if beta else (batch.obs_dim, batch.category_dim)
        if rank and (requested_logp or requested_distribution or requested_likelihood):
            rank_logp = self.model.named_vars.get(log_name)
            if rank_logp is None:
                categories = np.arange(len(batch.events.labels), dtype=native.dtype)
                rank_logp = pm.logp(native, categories[:, None]).T
                yield log_name, rank_logp, dims
        if requested_logp or requested_distribution:
            if rank:
                outputs = (rank_logp,)
            else:
                node = native.owner
                outputs = node.op.dist_params(node)
                if requested_logp:
                    yield log_name, outputs[0], dims
            for name, value in zip(distribution_names, outputs, strict=True):
                if name in requested_distribution:
                    yield name, value if beta else pt.exp(value), dims
        if requested_likelihood:
            logp = StableCategorical.logp(batch.y, rank_logp) if rank else pm.logp(native, batch.y)
            yield likelihood, logp, batch.obs_dim

    def _clone(self):
        """Clone the native graph for forward evaluation and bind marginal responses."""
        fitting_only = {node.name for response in self.responses for node in response.augmentation}
        roots = self.model.named_vars.keys() - fitting_only
        return self._rebind(_retain_outputs(self.model, roots), forward=True)

    def _rebind(self, model, *, forward=False):
        """Relink each response to the nodes available in a conditioned or forward graph."""
        retained = {name: model[name] for name in self.parameters if name in model.named_vars}
        replacements = {self.parameters[name]: node for name, node in retained.items()}
        relocated = {
            response.distribution: model[response.batch.response_name]
            for response in self.responses
            if response.batch.response_name in model.named_vars
        }
        # Replace anonymous marginals and Fisher inputs together to retain shared expressions.
        expressions = {}
        for response in self.responses:
            expressions[response.distribution] = None
            if not forward:
                expressions.update(dict.fromkeys(response.parameters))
        expressions = [node for node in expressions if node not in relocated]
        if expressions:
            updated = graph_replace(expressions, replacements, strict=False)
            relocated.update(zip(expressions, updated, strict=True))
        responses = []
        with model:
            for response in self.responses:
                batch = response.batch
                distribution = relocated[response.distribution]
                if forward:
                    if batch.response_name not in model.named_vars:
                        distribution = register_response(batch, distribution, forward=True)
                    parameters, augmentation = (), ()
                else:
                    parameters = tuple(relocated[node] for node in response.parameters)
                    augmentation = tuple(model[node.name] for node in response.augmentation)
                responses.append(
                    replace(
                        response,
                        parameters=parameters,
                        distribution=distribution,
                        augmentation=augmentation,
                    )
                )
        return type(self)(
            model=model,
            prepared=self.prepared,
            parameters=retained,
            responses=tuple(responses),
            sampling_outputs=self.sampling_outputs,
            _forward=forward,
        )


def _retain_outputs(model, names):
    """Use native graph outputs as roots, including scores without observations."""
    fgraph, nodes = fgraph_from_model(model, inlined_views=True)
    keep = {nodes[model[name]] for name in names}
    for index in reversed(range(len(fgraph.outputs))):
        if fgraph.outputs[index] not in keep:
            fgraph.remove_output(index)
    return model_from_fgraph(fgraph, mutate_fgraph=True)
