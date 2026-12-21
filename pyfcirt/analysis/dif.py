"""Posterior contrasts from frozen respondent designs and final measurement nodes."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from itertools import combinations
from numbers import Integral, Real

import numpy as np
import pandas as pd
import xarray as xr
from arviz_stats import bayes_factor as arviz_bayes_factor
from arviz_stats import eti

from pyfcirt.analysis.inputs import sample_source
from pyfcirt.analysis.labels import measurement_entry_labels
from pyfcirt.analysis.samples import SampleSource
from pyfcirt.common.validation import validate_seed
from pyfcirt.covariates.design import apply_design, category_key
from pyfcirt.covariates.effects import effective_coefficients, offset_parameter
from pyfcirt.covariates.pairwise import PairwiseL1RV
from pyfcirt.covariates.spike_slab import SpikeAndSlabRV
from pyfcirt.models.priors import describe_prior, has_finite_mean
from pyfcirt.runtime import RuntimeOwner, model_runtime

type PredictorValue = str | int | float | bool
type ContrastEndpoint = PredictorValue | tuple[PredictorValue, ...]
type DIFContrasts = Mapping[str, tuple[ContrastEndpoint, ContrastEndpoint]]
type DIFProfile = Mapping[str, PredictorValue]

_DIF_RESULT_COLUMNS = (
    "parameter_id",
    "units",
    "statement",
    "pair",
    "trait",
    "position",
    "parameter",
    "predictor",
    "reference",
    "compared",
    "reference_mean",
    "compared_mean",
    "mean",
    "lower",
    "upper",
    "detected",
)
_BF_SCALES = {("loading", "log"): "log_loading", ("threshold", "identity"): "threshold"}


def _profiles(plans, at, contrasts):
    features, specs = set(), []
    by_name = {plan.name: plan for plan in plans}
    for plan in plans:
        records = plan.feature_records
        features.update(record.name for record in records)
        if columns := plan.group_columns:
            local = [(":".join(columns), columns, plan.group_levels, None)]
        else:
            local = [
                (record.name, (record.name,), record.levels, record.center) for record in records
            ]
        specs.extend((*spec, plan.name) for spec in local)
    if not isinstance(at, Mapping) or not isinstance(contrasts, Mapping):
        raise TypeError("at and contrasts must map predictor names to values")
    if unknown := (at.keys() - features) | (contrasts.keys() - {spec[0] for spec in specs}):
        raise ValueError(f"Unknown DIF predictors: {sorted(unknown)}")

    pairs = {}
    for key, columns, levels, center, plan_name in specs:
        if contrasts and key not in contrasts:
            continue
        if key in contrasts:
            custom = contrasts[key]
            if not isinstance(custom, tuple) or len(custom) != 2:
                raise ValueError(f"{key}: contrast must be a (from, to) tuple")
            endpoints = [custom]
        elif levels:
            endpoints = combinations(levels, 2)
        else:
            center = at.get(key, center)
            if not isinstance(center, Real) or pd.isna(center):
                raise ValueError(f"{key}: numeric contrast center must be a nonmissing number")
            endpoints = [(center, center + 1)]
        crossed = len(columns) > 1
        for low, high in endpoints:
            if crossed and any(
                not isinstance(value, tuple) or len(value) != len(columns) for value in (low, high)
            ):
                raise ValueError(f"{key}: compare tuples in the declared group column order")
            if any(
                not isinstance(part, (str, Real, np.bool_)) or pd.isna(part)
                for part in (low + high if crossed else (low, high))
            ):
                raise ValueError(f"{key}: contrast endpoints must be nonmissing predictor values")
            if low == high:
                raise ValueError(f"{key}: contrast endpoints must differ")
            comparison = key, columns, category_key((low, high))
            _, _, counts = pairs.setdefault(comparison, (low, high, {}))
            counts[plan_name] = len(levels)

    @cache
    def encode(name, comparison):
        plan = by_name[name]
        center = {
            record.name: record.levels[0] if record.kind == "category" else record.center
            for record in plan.feature_records
        }
        if plan.group_columns:
            center.update(zip(plan.group_columns, plan.group_levels[0], strict=True))
        center.update(at)
        _, columns, _ = comparison
        low, high, _ = pairs[comparison]
        rows = pd.DataFrame(
            [
                {
                    **center,
                    **dict(zip(columns, (value,) if len(columns) == 1 else value, strict=True)),
                }
                for value in (low, high)
            ]
        )
        return apply_design(plan.design, rows, np.arange(2), rows.index).values

    return pairs, encode


def _coefficients(plan, source: SampleSource):
    draws = source.entry_draws("regression_coefficient", plan.coefficient_entries)
    scale = plan.residual_sd_block
    scale_draws = None if scale is None else source.entry_draws(scale.kind, scale.entry_index)
    return effective_coefficients(plan, draws, scale_draws, tensor=np)


def _entry_labels(prepared, membership, kind, positions):
    design = prepared.design
    entries = prepared.parameters.layouts[kind].entry_data
    axis = next(iter(entries.dims))
    selected = entries.isel({axis: positions})
    labels = pd.DataFrame(measurement_entry_labels(design, selected))
    return labels.assign(
        parameter_id=selected[axis].values,
        units=[membership.get((kind, entry), ()) for entry in positions],
        position=labels.position.where(labels.position > 0),
    )


def _contrast_offsets(matrix, coefficients):
    return np.einsum("ct,net->cne", matrix, coefficients)


def _check_bf_plan(prepared, plan, matrix, *, group_count):
    """Check that the contrast frees one independent coefficient under the null."""
    import pymc as pm

    models = prepared.design.unit_models
    if (
        group_count != 2
        or matrix.shape[1] != 1
        or matrix[0, 0] == matrix[1, 0]
        or any(models[index] != "TIRT" for target in plan.targets for index in target.unit_indices)
        or np.any(plan.standardized_coefficients)
    ):
        raise ValueError("Bayes factors require one eligible two-group TIRT coefficient")
    strength = plan.dif_strength
    # For two groups the marginal null density is proportional to E[lambda].
    # Default squared strengths are Gamma or bounded truncated Gamma.
    if strength is not None and not strength.squared and not has_finite_mean(strength.prior):
        raise ValueError("Bayes factors require a finite marginal prior density at zero")
    inclusion = set()
    for prior in plan.priors.values():
        op = prior.owner.op
        if isinstance(op, SpikeAndSlabRV):
            _, args = describe_prior(prior)
            probability, _ = (value.item() for _, value in args)
            inclusion.add(probability)
            continue
        if not isinstance(op, (PairwiseL1RV, pm.Normal.rv_type, pm.Laplace.rv_type)):
            raise ValueError("Bayes factors require a supported continuous or spike-and-slab prior")
        inclusion.add(None)
    if len(inclusion) != 1:
        raise ValueError("Each target requires a common prior inclusion probability")
    return inclusion.pop()


def _spike_evidence(effects, inclusion_prob):
    """Compute evidence from paired draws of an exactly zero or continuous effect."""
    draws = effects.shape[0]
    included = np.count_nonzero(effects, axis=0)
    omitted = draws - included
    status = np.full(effects.shape[1], "ok", dtype=object)
    status[np.minimum(included, omitted) < 20] = "few_indicator_draws"
    visited = (included > 0) & (omitted > 0)
    status[~visited] = "indicator_state_unobserved"
    bf10 = np.divide(
        included * (1 - inclusion_prob),
        omitted * inclusion_prob,
        out=np.full(effects.shape[1], np.nan),
        where=visited,
    )
    return {
        "BF10": bf10,
        "BF01": 1 / bf10,
        "bf_status": status,
        "inclusion_probability": included / draws,
    }


def _bf_fields(posterior, prior):
    """Compute evidence one parameter at a time so invalid KDEs stay local."""
    evidence = np.full((posterior.shape[1], 2), np.nan)
    for index, (post, before) in enumerate(zip(posterior.T, prior.T, strict=True)):
        if any(not np.isfinite(values).all() or np.ptp(values) == 0 for values in (post, before)):
            continue
        data = xr.DataTree.from_dict(
            {
                "/posterior": xr.Dataset({"effect": (("chain", "draw"), post[None])}),
                "/prior": xr.Dataset({"effect": (("chain", "draw"), before[None])}),
            }
        )
        try:
            result = arviz_bayes_factor(data, "effect")
        except (ValueError, FloatingPointError, ZeroDivisionError):
            continue
        if isinstance(result, dict):  # ArviZ Stats 1.0 returned a mapping.
            evidence[index] = [result["effect"][kind] for kind in ("BF10", "BF01")]
        else:
            evidence[index] = result["effect"].sel(bf_type=["BF10", "BF01"]).to_numpy()
    return {"BF10": evidence[:, 0], "BF01": evidence[:, 1]}


def _bf_prior_reader(runtime, *, fixed, draws, random_seed):
    if isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 40:
        raise ValueError("prior_draws must be an integer of at least 40")
    random_seed = validate_seed(random_seed)
    if runtime.prior_conditioning() != "full prior" or fixed is not None:
        raise ValueError("Bayes factors require the original calibration fit")

    @cache
    def read():
        import pymc as pm

        coefficient = runtime.bindings.model["regression_coefficient"]
        return pm.draw(coefficient, draws=int(draws), random_seed=random_seed).reshape(draws, -1)

    return read


def _result_columns(plans, tested):
    """Choose one evidence schema for all rows, including empty and filtered results."""
    if tested is None:
        return _DIF_RESULT_COLUMNS
    spike = any(
        isinstance(prior.owner.op, SpikeAndSlabRV)
        for plan in plans
        if plan.name in tested
        for prior in plan.priors.values()
    )
    indicators = ("bf_status", "inclusion_probability") if spike else ()
    return (*_DIF_RESULT_COLUMNS, "BF10", "BF01", *indicators, "bf_scale")


def summarize_dif(
    self: RuntimeOwner,
    contrasts: DIFContrasts | None = None,
    *,
    at: DIFProfile | None = None,
    prob: float = 0.95,
    significant_only: bool = False,
    bayes_factor: bool = False,
    prior_draws: int = 4000,
    random_seed: int | None = None,
) -> pd.DataFrame:
    """Summarize the to-minus-from draws on each measurement parameter's scale.

    Args:
        contrasts: Predictor or crossed-group names mapped to (from, to) values.
        at: Values held fixed when constructing the two profiles.
        prob: Posterior equal-tailed interval probability.
        significant_only: Keep rows whose interval excludes zero.
        bayes_factor: Report per-parameter evidence for supported two-group TIRT contrasts.
        prior_draws: Number of draws for continuous-prior Bayes factors.
        random_seed: Nonnegative seed for the prior draws.

    Returns:
        A DataFrame of parameter contrasts, intervals and any requested Bayes factors.

    Raises:
        TypeError: Contrast, profile or flag inputs have invalid types.
        ValueError: Required DIF samples are missing or a contrast is unsupported.
    """
    if isinstance(prob, bool) or not isinstance(prob, Real) or not 0 < prob < 1:
        raise ValueError("prob must be between zero and one")
    if not isinstance(significant_only, bool):
        raise TypeError("significant_only must be boolean")
    if not isinstance(bayes_factor, bool):
        raise TypeError("bayes_factor must be boolean")
    prepared = self.prepared
    plans = prepared.parameters.person_effect_regressions
    if not plans:
        raise ValueError("The model has no respondent-level DIF terms")
    pairs, encode = _profiles(
        plans, {} if at is None else at, {} if contrasts is None else contrasts
    )
    runtime = model_runtime(self)
    fixed = runtime.fixed_reference
    prior_reader = None
    if bayes_factor:
        if len(pairs) != 1:
            raise ValueError("Select one categorical contrast to compute Bayes factors")
        prior_reader = _bf_prior_reader(
            runtime, fixed=fixed, draws=prior_draws, random_seed=random_seed
        )
    columns = _result_columns(plans, next(iter(pairs.values()))[2] if bayes_factor else None)
    source = sample_source(self, fixed)
    unit_ids = prepared.design.unit_ids
    membership = (
        prepared.parameter_unit_table()
        .groupby(level=["kind", "entry_index"], sort=False)
        .unit_index.agg(lambda units: tuple(unit_ids[units.unique()]))
    )
    coefficients = {}
    results = []
    for kind, bindings in prepared.parameters.person_effect_pools.items():
        entries = prepared.parameters.layouts[kind].fixed.size
        for comparison, (low, high, group_counts) in pairs.items():
            name, _, _ = comparison
            affected = np.zeros(entries, dtype=bool)
            for plan, pools, _ in bindings:
                if plan.name in group_counts:
                    affected |= pools >= 0
            positions = np.flatnonzero(affected)
            if not positions.size:
                continue
            base = source.entry_draws(kind, positions)
            values = np.broadcast_to(base, (2, *base.shape)).astype(
                np.result_type(base, np.float64)
            )
            tested = []
            for plan, pools, link in bindings:
                active_pools = pools[positions]
                active = active_pools >= 0
                if active.any():
                    # Held predictors still contribute when they share a tested target.
                    if plan.name not in coefficients:
                        coefficients[plan.name] = _coefficients(plan, source)
                    matrix = encode(plan.name, comparison)
                    selected = active_pools[active]
                    offsets = _contrast_offsets(matrix, coefficients[plan.name][:, selected])
                    if prior_reader is not None and plan.name in group_counts:
                        tested.append((plan, matrix, selected, link, offsets))
                    values[..., active] = offset_parameter(
                        values[..., active], offsets, link, tensor=np
                    )
            difference = values[1] - values[0]
            lower, upper = eti(difference, prob=prob, axis=0).T
            detected = (lower > 0) | (upper < 0)
            evidence = {}
            if prior_reader is not None:
                if len(tested) != 1 or len(tested[0][2]) != len(positions):
                    raise ValueError("Bayes factors require one free DIF coefficient per target")
                plan, matrix, selected, link, offsets = tested[0]
                scale = _BF_SCALES.get((kind, link))
                if scale is None:
                    raise ValueError(f"Bayes factors do not support {kind!r} with link {link!r}")
                inclusion_prob = _check_bf_plan(
                    prepared, plan, matrix, group_count=group_counts[plan.name]
                )
                contrast_draws = offsets[1] - offsets[0]
                if inclusion_prob is None:
                    prior = _contrast_offsets(
                        matrix, prior_reader()[:, plan.coefficient_entries[selected]]
                    )
                    evidence = _bf_fields(contrast_draws, prior[1] - prior[0])
                else:
                    evidence = _spike_evidence(contrast_draws, inclusion_prob)
                evidence["bf_scale"] = scale
            results.append(
                _entry_labels(prepared, membership, kind, positions).assign(
                    parameter=kind,
                    predictor=name,
                    reference=pd.Series([low] * len(positions), dtype=object),
                    compared=pd.Series([high] * len(positions), dtype=object),
                    reference_mean=values[0].mean(axis=0),
                    compared_mean=values[1].mean(axis=0),
                    mean=difference.mean(axis=0),
                    lower=lower,
                    upper=upper,
                    detected=detected,
                    **evidence,
                )
            )
    if not results:
        return pd.DataFrame(columns=columns)
    summary = pd.concat(results, ignore_index=True).reindex(columns=columns)
    return summary.loc[summary.detected].reset_index(drop=True) if significant_only else summary
