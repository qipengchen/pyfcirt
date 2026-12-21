"""Resolve fitted regression and DIF laws in the training pool coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pymc as pm

from pyfcirt.covariates.design import pairwise_design
from pyfcirt.covariates.pairwise import PairwiseL1, PairwiseL1RV, truncated_normalizer
from pyfcirt.covariates.specification import DifDeclaration, Regression
from pyfcirt.covariates.spike_slab import SpikeAndSlabRV
from pyfcirt.models.priors import (
    PriorPreparation,
    has_finite_mean,
    positive_prior_bounds,
    prior_shape,
    require_proper,
    subset_prior,
    validate_prior,
)

if TYPE_CHECKING:
    from pytensor.tensor.variable import TensorVariable
    from xarray import Dataset


class CoefficientDefaults(NamedTuple):
    """Model defaults for one pool. DIF slopes use unit scale before shrinkage."""

    model: str
    role: str
    intercept: TensorVariable | None = None
    residual: TensorVariable | None = None
    slope_sigma: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class DifStrengthSpec:
    """One shared shrinkage variable and its native-to-effective transform."""

    prior: TensorVariable
    squared: bool
    pairwise: bool
    finite_mean: bool
    untruncated: TensorVariable | None = None
    upper: float | None = None


@dataclass(frozen=True, slots=True)
class DifPrior:
    """Evidence metadata for a coefficient template, independent of its display name."""

    family: str
    inclusion_probability: float | None = None

    @property
    def supports_evidence(self) -> bool:
        return self.family != "other"


def _dif_prior(prior, template):
    op = prior.owner.op
    if isinstance(op, SpikeAndSlabRV):
        probability, _ = template.arguments
        return DifPrior("spike_and_slab", probability.item())
    if isinstance(op, PairwiseL1RV):
        return DifPrior("pairwise_l1")
    if isinstance(op, pm.Normal.rv_type):
        return DifPrior("normal")
    if isinstance(op, pm.Laplace.rv_type):
        return DifPrior("laplace")
    return DifPrior("other")


@dataclass(frozen=True, slots=True, kw_only=True)
class CoefficientLaw:
    """Native priors, role grids and parameterization for the fitted design."""

    priors: Mapping[str, TensorVariable]
    roles: np.ndarray
    standardized: np.ndarray
    residual_roles: np.ndarray | None
    fixed_scale: float | None
    noncentered: bool
    centered_roles: tuple[str, ...]
    joint_per_pool: bool
    dif_strength: DifStrengthSpec | None
    dif_priors: Mapping[str, DifPrior]

    def __post_init__(self):
        for values in (self.roles, self.standardized, self.residual_roles):
            if values is not None:
                values.flags.writeable = False


def conditional_settings(
    spec: Regression, conditional: dict, *, ordered: bool
) -> tuple[Mapping, bool]:
    """Freeze the target's conditional sources and legal deviation parameterization."""
    centered = conditional["family"] == "TruncatedNormal" or ordered
    noncentered = spec.deviation_noncentered
    if noncentered and centered:
        raise NotImplementedError("Truncated or ordered conditionals require centered parameters")
    if "Intercept" in spec.priors:
        conditional["intercept_source"] = "user"
    if spec.parameter_residual_sd is not None:
        conditional["residual_sd_source"] = (
            "fixed" if isinstance(spec.parameter_residual_sd, Real) else "user"
        )
    return MappingProxyType(conditional), not centered if noncentered is None else noncentered


def _dif_law(design, target, options, custom_prior):
    """Apply the joint contrast basis when eligible and freeze learned strength metadata."""
    categorical = all(record["kind"] == "category" for record in design.attrs["feature_records"])
    if options.categorical and not categorical:
        raise ValueError("DIF groups require categorical columns; cast numeric group labels")
    strength = joint_prior = None
    reference, bounded = sqrt(10), False
    pairwise = options.pairwise
    if not categorical and pairwise is not None and pairwise.explicit_options:
        raise ValueError(
            f"Laplace fallback cannot use pairwise options {sorted(pairwise.explicit_options)}"
        )
    if categorical and pairwise is not None:
        if custom_prior:
            raise ValueError("PairwiseL1 supplies the entire joint coefficient prior")
        design = pairwise_design(design)
        group_count = len(design.attrs["group_basis"])
        bounded = pairwise.cutoff is not None
        reference = 1.5 if bounded else 3.0
        if bounded and target == "loading_magnitude":
            reference = 3.0 * sqrt(design.sizes["row"] / 800) * (2 / group_count)
        joint_prior = PairwiseL1.dist(
            group_count,
            strength=reference if options.learn_strength else pairwise.strength,
            cutoff=pairwise.cutoff,
            base_sd=pairwise.base_sd,
        )
    if options.learn_strength:
        prior = options.strength_prior
        squared = prior is None
        upper = None
        untruncated = None
        if squared:
            prior = pm.Gamma.dist(alpha=10, beta=10 / reference**2)
            if bounded:
                upper = 2 * reference
                untruncated = prior
                prior = pm.Truncated.dist(prior, lower=(reference / 2) ** 2, upper=upper**2)
        else:
            validate_prior(prior, shape=(), role="DIF strength")
            _, limit = positive_prior_bounds(prior, role="DIF strength")
            if bounded:
                if not isfinite(limit):
                    raise ValueError(
                        "Truncated PairwiseL1 strength prior requires a finite upper bound"
                    )
                upper = float(limit)
        if upper is not None:
            truncated_normalizer(group_count, upper, pairwise.cutoff, pairwise.base_sd)
        strength = DifStrengthSpec(
            # A binary contrast has finite null density only for finite E[lambda].
            finite_mean=squared or has_finite_mean(prior),
            prior=prior,
            squared=squared,
            upper=upper,
            untruncated=untruncated,
            pairwise=joint_prior is not None,
        )
    return design, joint_prior, strength


def coefficient_law(
    spec: Regression,
    design: Dataset,
    defaults: Sequence[CoefficientDefaults],
    overrides: Mapping | None = None,
    *,
    theta: bool = False,
    dif: DifDeclaration | None = None,
) -> tuple[Dataset, CoefficientLaw]:
    """Resolve priors and return the matching design, projected for joint contrasts."""
    context = f"Regression {spec.formula.strip()!r}"
    if not design.attrs["include_intercept"] and "Intercept" in spec.priors:
        raise ValueError(
            f"{context}: omit the Intercept prior because the base model provides the intercept"
        )
    terms = design.term.values
    if unknown := spec.priors.keys() - {*terms, "common"}:
        raise ValueError(f"{context} has priors for unknown design columns: {sorted(unknown)!r}")
    if theta and (spec.parameter_residual_sd is not None or spec.deviation_noncentered is not None):
        raise ValueError("Theta regression uses the existing population scale and parameterization")
    strength = joint_prior = None
    laplace = False
    if dif is not None:
        custom = (
            spec.priors
            or overrides
            or spec.parameter_residual_sd is not None
            or spec.coefficient_noncentered
        )
        design, joint_prior, strength = _dif_law(design, defaults[0].role, dif, custom)
        laplace = dif.laplace or (dif.pairwise is not None and joint_prior is None)
    if joint_prior is not None:
        roles = np.full((len(defaults), design.sizes["term"]), "prior_0", dtype=object)
        return design, CoefficientLaw(
            priors=MappingProxyType({"prior_0": joint_prior}),
            roles=roles,
            standardized=np.zeros(roles.shape, dtype=bool),
            residual_roles=None,
            fixed_scale=None,
            noncentered=False,
            centered_roles=(),
            joint_per_pool=True,
            dif_strength=strength,
            dif_priors=MappingProxyType({"prior_0": DifPrior("pairwise_l1")}),
        )
    overrides = overrides or {}
    if unknown := overrides.keys() - {default.model for default in defaults}:
        raise ValueError(f"No applicable free parameter targets for models: {sorted(unknown)}")
    for family, model_priors in overrides.items():
        if unknown := model_priors.keys() - {*terms, "common"}:
            raise ValueError(f"{family}: priors for unknown design columns: {sorted(unknown)}")
    native, registered, evidence = {}, {}, {}
    roles = np.empty((len(defaults), len(terms)), dtype=object)
    standardized = np.zeros(roles.shape, dtype=bool)
    intercept_term = design.attrs["intercept"]

    def register(prior, *, term=None, family=None):
        template = require_proper(prior, role=f"Regression {term or 'residual_sd'}")
        if spec.coefficient_noncentered and term is not None and term != intercept_term:
            if not isinstance(prior.owner.op, pm.Normal.rv_type):
                raise NotImplementedError("Noncentered coefficients require a native Normal prior")
            # The affine graph replaces the native Normal and its scale check.
            _, sigma = template.arguments
            if not np.all(np.isfinite(sigma) & (sigma > 0)):
                raise ValueError(f"Regression {term}: Normal scale must be finite and positive")
        # A non-scalar model override describes only that model's pools.
        scope = family if family is not None and (template.batch or template.event) else None
        key = term, scope, template.key
        if key not in registered:
            registered[key] = f"prior_{len(native)}"
            native[registered[key]] = prior
            if dif is not None and term is not None:
                evidence[registered[key]] = _dif_prior(prior, template)
        return registered[key]

    for pool, default in enumerate(defaults):
        by_model = overrides.get(default.model, {})
        for column, term in enumerate(terms):
            is_intercept = term == intercept_term
            fallback = None if is_intercept else "common"
            prior = by_model.get(term, by_model.get(fallback))
            model_override = prior is not None
            if prior is None:
                prior = spec.priors.get(term, spec.priors.get(fallback))
            standardized[pool, column] = dif is not None and not laplace and prior is None
            if prior is None and is_intercept:
                prior = default.intercept
            if prior is None:
                sigma = default.slope_sigma / design.attrs["prior_scale_divisors"][term]
                if not isfinite(sigma) or sigma <= 0:
                    raise ValueError(f"Regression {term}: invalid automatic prior SD")
                if laplace:
                    # Loading effects live on the log scale.
                    b = (
                        1
                        if strength is not None
                        else (1 / 6 if default.role == "loading_magnitude" else 1 / 3)
                    )
                    prior = PriorPreparation.default(pm.Laplace.dist, mu=0, b=b * sigma)
                else:
                    prior = PriorPreparation.default(pm.Normal.dist, mu=0, sigma=sigma)
            roles[pool, column] = register(
                prior, term=str(term), family=default.model if model_override else None
            )
    residual_roles, fixed = None, None
    scale = spec.parameter_residual_sd
    if scale is not None and not isinstance(scale, Real):
        positive_prior_bounds(scale, role="Regression residual_sd")
    if not theta and (dif is None or standardized.any()):
        if isinstance(scale, Real):
            fixed = scale
            residual_roles = np.full(len(defaults), "residual_sd", dtype=object)
        else:
            if dif is not None and scale is None:
                scale = PriorPreparation.default(pm.HalfNormal.dist, sigma=0.5)
            if scale is None:
                residual_roles = np.array(
                    [register(default.residual) for default in defaults], dtype=object
                )
            else:
                residual_roles = np.full(len(defaults), register(scale), dtype=object)
    centered = ()
    if spec.coefficient_noncentered and intercept_term is not None:
        centered = tuple(dict.fromkeys(roles[:, list(terms).index(intercept_term)]))
    return design, CoefficientLaw(
        priors=MappingProxyType(native),
        roles=roles,
        standardized=standardized,
        residual_roles=residual_roles,
        fixed_scale=fixed,
        noncentered=spec.coefficient_noncentered,
        centered_roles=centered,
        joint_per_pool=False,
        dif_strength=strength,
        dif_priors=MappingProxyType(evidence),
    )


def pool_priors(law: CoefficientLaw, pools: np.ndarray) -> CoefficientLaw:
    """Select surviving pools using original native batch and event coordinates."""
    if len(pools) == len(law.roles):
        return law
    keep = np.zeros(len(law.roles), dtype=bool)
    keep[pools] = True
    priors = {}
    for roles in (law.roles, law.residual_roles):
        if roles is None:
            continue
        for role in dict.fromkeys(roles[pools].flat):
            if role not in law.priors:
                continue  # Fixed residual scale.
            prior = law.priors[role]
            batch, event = prior_shape(prior)
            if (batch and batch != (1,)) or (event and not law.joint_per_pool):
                retained = keep[np.nonzero(roles == role)[0]]
                if not retained.all():
                    prior = subset_prior(prior, np.flatnonzero(retained), batch)
            priors[role] = prior
    return replace(
        law,
        priors=MappingProxyType(priors),
        roles=law.roles[pools],
        standardized=law.standardized[pools],
        residual_roles=None if law.residual_roles is None else law.residual_roles[pools],
        centered_roles=tuple(role for role in law.centered_roles if role in priors),
        dif_priors=MappingProxyType(
            {role: info for role, info in law.dif_priors.items() if role in priors}
        ),
    )
