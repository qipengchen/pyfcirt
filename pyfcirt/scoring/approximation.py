"""Fit runtime priors to selected PyMC free variables and paired posterior draws."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType
from uuid import uuid4

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from pymc.logprob.utils import replace_rvs_by_values
from pymc.model.fgraph import clone_model
from pymc.pytensorf import constant_fold
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import equal_computations
from pytensor.graph.replace import graph_replace, vectorize_graph
from pytensor.graph.traversal import ancestors
from scipy.special import ndtr

from pyfcirt.analysis.samples import posterior_samples
from pyfcirt.common.validation import validate_seed
from pyfcirt.data.design import freeze_arrays
from pyfcirt.models.priors import PriorPreparation, default_transform


def _axis_labels(values):
    return None if values is None else PriorPreparation.key(tuple(values))


@dataclass(frozen=True)
class _NativeCoordinates:
    """Natural inputs and the actual forward and inverse maps, detached from the RVs."""

    inputs: dict
    axes: dict
    expressions: list
    checks: tuple
    conditioned: frozenset

    def verify(self, other, shapes):
        if (
            self.axes != other.axes
            or self.checks != other.checks
            or self.conditioned != other.conditioned
            or not equal_computations(
                self.expressions,
                other.expressions,
                list(self.inputs.values()),
                list(other.inputs.values()),
            )
        ):
            raise ValueError(
                "Destination native coordinates, support or transform differ from calibration"
            )
        for name, expression in zip(shapes, other.expressions[: len(shapes)], strict=True):
            shape = expression.type.shape
            if None in shape:
                shape = tuple(constant_fold([expression.shape])[0])
            if shape != shapes[name][1]:
                raise ValueError(
                    f"{name}: destination unconstrained shape differs from calibration"
                )


def _native_coordinates(model, free, names, overrides, shapes, fixed):
    """Cut transform graphs at named RVs so centered density parameters can change."""
    inputs = {name: pt.tensor(dtype=free[name].dtype, shape=shapes[name]) for name in names}
    transforms, forward, checks = {}, {}, {}
    support = {name: default_transform(free[name]) for name in names}
    for name in names:
        rv = free[name]
        native = model.rvs_to_transforms[rv] or support[name]
        transform = transforms[name] = overrides.get(name, native)
        if transform is None:
            if native is not None:
                raise ValueError(f"{name}: a constrained native RV cannot disable its transform")
            forward[name] = inputs[name]
            continue
        args = rv.owner.inputs
        value = forward[name] = transform.forward(inputs[name], *args)
        checks[name, "fitted"] = transform.backward(value, *args)
        # Either PyMC or the caller may override the distribution's value map.
        # Check the original support too, without repeating an equivalent map.
        previous = transform
        for policy, other in (("native", native), ("support", support[name])):
            if other is None or other is previous:
                continue
            original = other.forward(inputs[name], *args)
            if not equal_computations([original], [value]):
                checks[name, policy] = other.backward(original, *args)
            previous, value = other, original

    expressions = [*forward.values(), *checks.values()]
    # On recursive fits a bound can already have been fixed by an earlier round.
    frozen = {model[name] for name in fixed if name in model.named_vars}
    variables = set(free.values())
    used = set(ancestors(expressions, blockers=variables | frozen))
    for rv in sorted((used & variables) - frozen, key=lambda rv: rv.name):
        if rv.name not in inputs:
            inputs[rv.name] = pt.tensor(dtype=rv.dtype, shape=shapes[rv.name])
            support[rv.name] = default_transform(rv)
    replace = {free[name]: value for name, value in inputs.items() if free[name] in used}
    for node in used & frozen:
        replace[node] = pt.constant(fixed[node.name], dtype=node.dtype)
    for node in used:
        if isinstance(node, SharedVariable):
            replace[node] = pt.constant(node.get_value())
    axes = {
        name: (
            shapes[name],
            free[name].dtype,
            free[name].owner.op.ndim_supp,
            type(support[name]),
            tuple(
                (dim, _axis_labels(model.coords.get(dim)))
                for dim in model.named_vars_to_dims.get(name, ())
            ),
        )
        for name in inputs
    }
    return transforms, _NativeCoordinates(
        inputs,
        axes,
        graph_replace(expressions, replace) if replace else expressions,
        tuple(checks),
        frozenset(node.name for node in used & frozen),
    )


def _paired_draws(posterior, names, coordinates):
    """Read fitted RVs and their transform inputs in the model's native axis order."""
    selected = set(names)
    paired = {}
    for name in coordinates.inputs:
        if name not in posterior.data_vars:
            purpose = "native RV" if name in selected else "transform input"
            raise ValueError(f"Missing posterior draws for {purpose} {name!r}")
        values = posterior[name].transpose("chain", "draw", ...)
        shape, *_, labels = coordinates.axes[name]
        axes = tuple(dim for dim, _ in labels)
        for dim, expected in labels:
            if dim is not None and (
                dim not in values.dims
                or (
                    expected is not None
                    and (dim not in values.coords or _axis_labels(values[dim].values) != expected)
                )
            ):
                raise ValueError(f"{name}: posterior labels differ on {dim!r}")
        unnamed = iter(dim for dim in values.dims[2:] if dim not in axes)
        dims = tuple(next(unnamed, None) if dim is None else dim for dim in axes) + tuple(unnamed)
        if None in dims or tuple(values.sizes[dim] for dim in dims) != shape:
            raise ValueError(f"{name}: posterior shape differs from the native RV")
        paired[name] = values.transpose("chain", "draw", *dims)
    return paired


def _unconstrained_draws(names, paired, coordinates):
    """Evaluate PyMC's native transforms on positional arrays with sample axes."""
    inputs = coordinates.inputs
    batch = {
        value: pt.tensor(dtype=value.dtype, shape=(None, None, *value.type.shape))
        for value in inputs.values()
    }
    evaluate = pm.compile(
        list(batch.values()), vectorize_graph(coordinates.expressions, batch), mode="FAST_COMPILE"
    )
    results = evaluate(*(paired[name].values for name in inputs))
    for (name, _), restored in zip(coordinates.checks, results[len(names) :], strict=True):
        original = paired[name].values
        # Wide interval transforms lose low bits when subtracting their endpoints.
        tolerance = 256 * np.finfo(restored.dtype).eps
        if original.dtype.kind == "f":
            tolerance = max(tolerance, 8 * np.finfo(original.dtype).eps)
        if original.shape != restored.shape or not np.allclose(
            original, restored, atol=tolerance, rtol=tolerance
        ):
            raise ValueError(f"{name}: posterior draws fail the native support round-trip")
    return dict(zip(names, results[: len(names)], strict=True))


def _options(method, components, random_seed):
    if method not in {"mvn", "gmm", "auto", "mean_field"}:
        raise ValueError("method must be 'mvn', 'gmm', 'auto' or 'mean_field'")
    if isinstance(components, (str, bytes)) or not isinstance(components, Sequence):
        raise TypeError("components must be a sequence of distinct integers at least two")
    components = tuple(components)
    if not components or any(
        isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or k < 2 for k in components
    ):
        raise ValueError("components must contain distinct integers at least two")
    if len(set(components)) != len(components):
        raise ValueError("components must not contain duplicates")
    return components, validate_seed(random_seed)


def _marginal_pit(values, fitted):
    """Summarize empirical uniform-CDF gaps on the fitted standardized coordinates."""
    variances = fitted.covariances_
    if fitted.covariance_type == "full":
        variances = np.diagonal(variances, axis1=-2, axis2=-1)
    pit = np.zeros_like(values)
    for weight, mean, sd in zip(fitted.weights_, fitted.means_, np.sqrt(variances), strict=True):
        pit += weight * ndtr((values - mean) / sd)
    pit.sort(axis=0)
    steps = np.arange(len(values) + 1)[:, None] / len(values)
    gaps = np.maximum((steps[1:] - pit).max(axis=0), (pit - steps[:-1]).max(axis=0))
    worst = int(np.argmax(gaps))
    return {
        "median_gap": float(np.median(gaps)),
        "max_gap": float(gaps[worst]),
        "worst_coordinate": worst,
    }


def _fit(states, *, method, components, random_seed):
    """Fit one canonical kind using native Gaussian mixtures."""
    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler
    except ImportError as error:
        raise ImportError("Fitting a posterior density requires pyfcirt[posterior]") from error

    seeds = np.random.SeedSequence(random_seed)
    chains, draws, dimension = states.shape
    diagonal = method == "mean_field"
    fits = []

    def scale(values):
        if diagonal and len(values) < 2:
            raise ValueError("Mean-field density fitting needs at least two training states")
        if not diagonal and len(values) <= dimension:
            raise ValueError("Density fitting needs more joint training states than dimensions")
        if np.any(values.min(axis=0) == values.max(axis=0)):
            raise ValueError("Constant training coordinates cannot define a density")
        scaler = StandardScaler().fit(values)
        if not np.all(np.isfinite(scaler.var_) & (scaler.var_ > 0)):
            raise ValueError("Training coordinates must have finite positive variance")
        # StandardScaler substitutes unit scale for unresolved features. Regularizing
        # such a feature would add variance in the original physical units.
        sd = np.sqrt(scaler.var_)
        eps = np.finfo(values.dtype if values.dtype.kind == "f" else float).eps
        if np.any(scaler.scale_ != sd) or np.any(sd <= len(values) * eps * np.abs(scaler.mean_)):
            raise ValueError("Training coordinates have numerically unresolved variation")
        standardized = scaler.transform(values)
        if not np.isfinite(standardized).all():
            raise ValueError("Standardized training coordinates must be finite")
        if (
            not diagonal
            and np.linalg.matrix_rank(standardized - standardized.mean(axis=0)) != dimension
        ):
            raise ValueError("Joint training support coordinates must have full numerical rank")
        return scaler, standardized

    def fit(values, count, stage):
        (fit_seed,) = seeds.spawn(1)
        seed = int(fit_seed.generate_state(1)[0])
        record = {"stage": stage, "components": int(count), "seed": seed}
        fits.append(record)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                fitted = GaussianMixture(
                    n_components=int(count),
                    covariance_type="diag" if diagonal else "full",
                    random_state=seed,
                ).fit(values)
            if not fitted.converged_:
                raise ValueError("GaussianMixture did not converge")
            if not all(
                np.isfinite(array).all()
                for array in (fitted.weights_, fitted.means_, fitted.covariances_)
            ) or np.any(fitted.weights_ <= 0):
                raise ValueError("GaussianMixture returned invalid parameters")
            cholesky = None
            if diagonal:
                if np.any(fitted.covariances_ <= 0):
                    raise ValueError("GaussianMixture returned nonpositive variances")
            else:
                cholesky = np.linalg.cholesky(fitted.covariances_)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            record.update(status="invalid", reason=str(error))
            raise ValueError(f"{stage}: invalid GaussianMixture fit: {error}") from error
        record.update(status="converged", iterations=int(fitted.n_iter_))
        return fitted, cholesky

    def fallback(reason, message):
        if method == "gmm":
            raise ValueError(message)
        diagnostics["selection_reason"] = reason

    diagnostics = {
        "requested_method": method,
        "random_seed": random_seed,
        "chains": chains,
        "draws_per_chain": draws,
        "total_states": chains * draws,
        "support_dimension": dimension,
        "fits": fits,
        "comparison_performed": False,
        "marginal_pit": {},
    }
    block_length = int(np.sqrt(draws))
    block_count = draws // block_length
    count = 1
    if method in {"mvn", "mean_field"}:
        diagnostics["selection_reason"] = f"explicit_{method}"
    elif chains < 4:
        fallback(
            "insufficient_independent_chains",
            "Explicit GMM requires at least four independently labelled chains",
        )
    elif block_count < 2:
        fallback(
            "insufficient_audit_blocks", "Explicit GMM requires at least two complete audit blocks"
        )
    elif (chains - 2) * draws <= dimension:
        fallback(
            "insufficient_audit_training_states",
            "GMM audit needs more training states than support dimensions",
        )
    else:
        train = states[:-2].reshape((-1, dimension))
        scaler, standardized = scale(train)
        baseline, _ = fit(standardized, 1, "training_mvn")
        audit_fit = baseline
        selection = scaler.transform(states[-2])
        audit = scaler.transform(states[-1])
        eligible = []
        diagnostics.update(
            training_states=len(train), selection_states=draws, audit_states=draws, candidates=[]
        )
        for candidate_count in components:
            candidate = {"components": int(candidate_count)}
            diagnostics["candidates"].append(candidate)
            try:
                fitted, _ = fit(standardized, candidate_count, "training_gmm")
                scores = fitted.score_samples(selection)
                if not np.isfinite(scores).all():
                    raise ValueError("Component-selection scores are not finite")
                score = float(scores.mean())
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                candidate.update(status="invalid", reason=str(error))
                continue
            candidate.update(status="eligible", selection_score=score)
            eligible.append((score, int(candidate_count), fitted))
        if not eligible:
            fallback("no_eligible_gmm", "No eligible full-covariance GMM candidate")
        else:
            _, candidate_count, selected = max(eligible, key=lambda item: item[0])
            difference = selected.score_samples(audit) - baseline.score_samples(audit)
            used = block_count * block_length
            if not np.isfinite(difference).all():
                raise ValueError("Audit log-density differences are not finite")
            blocks = difference[:used].reshape((block_count, block_length)).mean(axis=1)
            gain = float(blocks.mean())
            error = float(blocks.std(ddof=1) / np.sqrt(block_count))
            threshold = max(0.01, 2 * error)
            diagnostics.update(
                comparison_performed=True,
                selected_candidate_components=candidate_count,
                audit_gain=gain,
                audit_standard_error=error,
                audit_threshold=threshold,
                audit_block_length=block_length,
                audit_complete_blocks=block_count,
                audit_used_states=used,
                audit_omitted_states=draws - used,
                audit_describes="training_candidates_before_all_state_refit",
            )
            if method == "gmm" or gain > threshold:
                count = candidate_count
                audit_fit = selected
                diagnostics["selection_reason"] = (
                    "explicit_gmm" if method == "gmm" else "audit_gain_exceeds_threshold"
                )
            else:
                diagnostics["selection_reason"] = "audit_gain_does_not_exceed_threshold"
        diagnostics["marginal_pit"]["held_out_audit"] = _marginal_pit(audit, audit_fit)

    # The chosen family is refitted once, with fresh scaling and an independent seed.
    scaler, standardized = scale(states.reshape((-1, dimension)))
    final, cholesky = fit(standardized, count, "all_state_refit")
    means = scaler.inverse_transform(final.means_)
    if diagonal:
        scales = scaler.scale_[None, :] * np.sqrt(final.covariances_)
        family = "mean_field"
    else:
        scales = scaler.scale_[None, :, None] * cholesky
        family = "mvn" if count == 1 else "gmm"
    diagnostics["marginal_pit"]["in_sample_refit"] = _marginal_pit(standardized, final)
    diagnostics.update(family=family, components=count, numerical_status="converged")
    return final.weights_, means, scales, diagnostics


class _FixedParameters:
    """Keep dataclass construction and replacement public, with a private owned snapshot."""

    @staticmethod
    def _copy(dataset):
        # xarray's deep copy can still share the underlying pandas index buffers.
        return dataset.copy(deep=True).assign_coords(
            {
                dim: dataset[dim].variable.to_base_variable().copy(deep=True)
                for dim in dataset.indexes
            }
        )

    def __set__(self, instance, value):
        if value is not None:
            value = self._copy(value)
            freeze_arrays(value)
        object.__setattr__(instance, "_fixed_parameters", value)

    def __get__(self, instance, owner=None):
        if instance is None or instance._fixed_parameters is None:
            return None
        return self._copy(instance._fixed_parameters)


@dataclass(frozen=True)
class PosteriorApproximation:
    """A fitted set of native-coordinate densities, valid only at runtime."""

    groups: Mapping
    densities: Mapping
    diagnostics: Mapping
    transforms: Mapping
    shapes: Mapping
    _coordinates: _NativeCoordinates = field(repr=False, compare=False)
    transform_overrides: frozenset[str] = field(default=frozenset(), kw_only=True)
    evidence_people: frozenset = frozenset()
    evidence_batches: frozenset = frozenset()
    design_identity: str | None = None
    coordinate_identity: str | None = None
    strength_coordinates: tuple = ()
    fixed_parameters: xr.Dataset | None = _FixedParameters()
    _fit_id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False, compare=False)

    @property
    def fit_id(self) -> str:
        """Return the runtime identity used to verify incoming calibration evidence."""
        return self._fit_id

    @property
    def var_names(self):
        return tuple(name for group in self.groups.values() for name in group)

    @classmethod
    def from_idata(
        cls,
        idata,
        *,
        model,
        var_names,
        method="mvn",
        components=(2, 3),
        random_seed=None,
        transforms=None,
    ):
        """Fit densities to selected native RVs in unconstrained coordinates.

        Args:
            idata: DataTree containing posterior draws with chain and draw labels.
            model: Native PyMC model that defines the selected free RVs.
            var_names: Free RV names, or a mapping from parameter kinds to sequences
                of names to fit jointly.
            method: Density method, one of "mvn", "gmm", "auto", or "mean_field".
            components: Candidate Gaussian mixture component counts.
            random_seed: Optional seed for fitting and model selection.
            transforms: Optional mapping from selected RV names to transform overrides.

        Returns:
            A fitted posterior approximation with per-kind density diagnostics.

        Raises:
            TypeError: If idata, grouped names, or component counts have invalid types.
            ValueError: If options, selected RVs, transforms, or posterior draws are unsuitable.
            ImportError: If the posterior density fitting dependencies are unavailable.
        """
        return cls.from_native(
            posterior_samples(idata),
            model=model,
            var_names=var_names,
            method=method,
            components=components,
            random_seed=random_seed,
            transforms=transforms,
        )

    @classmethod
    def from_native(
        cls,
        posterior,
        *,
        model,
        var_names,
        method,
        components,
        random_seed,
        transforms,
        eligible=None,
        fixed=None,
    ):
        """Fit selected native RVs from a validated posterior dataset."""
        components, random_seed = _options(method, components, random_seed)
        if isinstance(var_names, str) or not var_names:
            raise ValueError("Select at least one native free RV in var_names")
        if isinstance(var_names, Mapping):
            if any(isinstance(group, str) for group in var_names.values()):
                raise TypeError("Each parameter kind requires a sequence of native RV names")
            groups = {kind: tuple(group) for kind, group in var_names.items()}
            names = tuple(name for group in groups.values() for name in group)
        else:
            names = tuple(var_names)
            groups = {name: (name,) for name in names}
        selected = set(names)
        if not names or any(not group for group in groups.values()) or len(names) != len(selected):
            raise ValueError("Parameter kinds must select distinct native RVs")
        free = {rv.name: rv for rv in model.free_RVs}
        allowed = free.keys() if eligible is None else {rv.name for rv in eligible}
        if missing := selected - allowed:
            expected = "actual native free" if eligible is None else "shared calibration"
            raise ValueError(f"Select {expected} RVs: {sorted(missing)}")
        if any(np.dtype(free[name].dtype).kind != "f" for name in names):
            raise ValueError("Select continuous native calibration RVs")
        overrides = dict(transforms or {})
        if overrides.keys() - selected:
            raise ValueError("Transform overrides must select fitted native RVs")
        shapes = model.eval_rv_shapes()
        resolved, contract = _native_coordinates(model, free, names, overrides, shapes, fixed or {})
        paired = _paired_draws(posterior, names, contract)
        if contract.checks:
            coordinates = _unconstrained_draws(names, paired, contract)
        else:
            coordinates = {name: paired[name].values for name in names}
        densities, diagnostics = {}, {}
        shape = posterior.sizes["chain"], posterior.sizes["draw"]
        seeds = np.random.SeedSequence(random_seed).spawn(len(groups))
        for (kind, group), seed in zip(groups.items(), seeds, strict=True):
            states = np.concatenate(
                [coordinates[name].reshape(*shape, -1) for name in group],
                axis=-1,
            )
            if not states.size or not np.isfinite(states).all():
                raise ValueError(f"{kind}: posterior coordinates must be nonempty and finite")
            *density, diagnostics[kind] = _fit(
                states,
                method=method,
                components=components,
                random_seed=int(seed.generate_state(1, dtype=np.uint64)[0]),
            )
            for array in density:
                array.flags.writeable = False
            densities[kind] = tuple(density)
        native_shapes = {name: (shapes[name], coordinates[name].shape[2:]) for name in names}
        return cls(
            MappingProxyType(groups),
            MappingProxyType(densities),
            {"requested_method": method, "kinds": diagnostics},
            MappingProxyType(resolved),
            MappingProxyType(native_shapes),
            contract,
            transform_overrides=frozenset(overrides),
        )

    def apply(self, model):
        """Return a native model with selected priors replaced. The input model is unchanged."""
        return self.apply_to_model(model, {})

    def apply_to_model(self, model, fixed):
        """Replace fitted priors and apply fixed interventions in one native model."""
        free = {rv.name: rv for rv in model.free_RVs}
        names = self.var_names
        if missing := set(names) - free.keys():
            raise ValueError(
                f"Destination lacks selected native calibration RVs: {sorted(missing)}"
            )
        conditioned = {
            name: fixed[name].data for name in self._coordinates.conditioned if name in fixed
        }
        if fixed and (
            overlap := set(ancestors([model[name] for name in fixed]))
            & {free[name] for name in names}
        ):
            raise ValueError(
                "Fixed parameters depend on selected native RVs: "
                f"{sorted(rv.name for rv in overlap)}"
            )
        shapes = model.eval_rv_shapes()
        overrides = {name: self.transforms[name] for name in self.transform_overrides}
        resolved, contract = _native_coordinates(model, free, names, overrides, shapes, conditioned)
        self._coordinates.verify(contract, self.shapes)
        candidate = clone_model(model)
        fixed = {candidate[name]: value for name, value in fixed.items()}
        draws = {}
        with candidate:
            for index, (kind, group) in enumerate(self.groups.items()):
                weights, means, scales = self.densities[kind]
                name = f"calibrated_prior_{index}_raw"
                if len(weights) > 1:
                    draw = pm.Mixture(
                        name, w=weights, comp_dists=pm.MvNormal.dist(mu=means, chol=scales)
                    )
                elif scales.ndim == 2:
                    draw = pm.Normal(name, mu=means[0], sigma=scales[0])
                else:
                    draw = pm.MvNormal(name, mu=means[0], chol=scales[0])
                start = 0
                for variable in group:
                    rv = candidate[variable]
                    shape = self.shapes[variable][1]
                    stop = start + int(np.prod(shape))
                    draws[rv] = pt.cast(draw[start:stop].reshape(shape), rv.dtype)
                    start = stop
        # Apply fitted native transforms directly. These RVs are replaced in the
        # intervention, so they do not need new sampler transforms on the candidate.
        transforms = {rv: transform for rv in draws if (transform := resolved[rv.name]) is not None}
        if transforms:
            expressions = replace_rvs_by_values(
                list(draws), rvs_to_values={**fixed, **draws}, rvs_to_transforms=transforms
            )
            draws = {
                rv: pt.specify_shape(result, shapes[rv.name])
                for rv, result in zip(draws, expressions, strict=True)
            }
        return pm.do(candidate, fixed | draws, make_interventions_shared=False)
