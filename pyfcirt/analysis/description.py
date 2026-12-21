"""Render text descriptions of prepared model declarations and priors."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from pyfcirt.analysis import inputs, labels, samples
from pyfcirt.models.priors import PriorPreparation, describe_prior, prior_support
from pyfcirt.runtime import RuntimeOwner

if TYPE_CHECKING:
    from pyfcirt.data.prepare import PreparedData


def _value_text(value, *, details=False):
    """Keep uniform constants short; expand heterogeneous arrays only on request."""
    values = np.asarray(value)
    if values.size and np.all(values == values.flat[0]):
        scalar = values.flat[0].item()
        return (
            str(int(scalar)) if isinstance(scalar, float) and scalar.is_integer() else repr(scalar)
        )
    return (
        repr(values.tolist())
        if details or values.size <= 4
        else f"array(shape={values.shape}; use details=True)"
    )


def _prior_text(prior, *, details=False, multiplier=None):
    """Format saved native arguments without restoring a distribution or sampler transform."""
    family, arguments = describe_prior(prior)
    parameters = []
    for label, values in arguments:
        value = _value_text(values, details=details)
        if family in {"Normal", "LogNormal"}:
            label = {"loc": "mu", "scale": "sigma", "mean": "mu"}.get(label, label)
        if multiplier and family == "Normal" and not (label == "mu" and np.all(values == 0)):
            value = multiplier if np.all(values == 1) else f"{value} * {multiplier}"
        parameters.append(f"{label}={value}")
    text = family + "(" + ", ".join(parameters) + ")"
    return f"{multiplier} * {text}" if multiplier and family != "Normal" else text


class _LawKey(NamedTuple):
    model: str
    label: str
    law: str
    identity: object
    is_fixed: bool


class _LawPart(NamedTuple):
    count: int
    units: set[int]
    shared: bool


def _active_regressions(parameters, fixed):
    """Conditioning a baseline removes its prior regression. Person offsets still apply."""
    for plan in parameters.regressions:
        targets = tuple(
            target
            for target in plan.targets
            if plan.person_effects or target.kind == "theta" or target.kind not in fixed
        )
        if targets:
            yield plan, targets


def _dif_law_text(plan, fixed):
    """Explain how native coefficient templates become fitted-unit offsets."""
    if "regression_coefficient" in fixed:
        yield "Fixed coefficients applied to current respondent predictors"
    elif (strength := plan.dif_strength) is not None:
        variable = "lambda²" if strength.squared else "lambda"
        if strength.untruncated is None:
            law = _prior_text(strength.prior)
        else:
            lower, upper = prior_support(strength.prior)
            bounds = f"[{_value_text(lower)}, {_value_text(upper)}]"
            law = f"{_prior_text(strength.untruncated)} truncated to {bounds}"
        yield f"Shared strength across pools and terms, {variable} ~ {law}"
        if strength.upper is not None:
            yield "Effective law = normalized conditional PairwiseL1 at strength lambda"
        elif strength.pairwise:
            yield "Effective law = unit PairwiseL1 / lambda"
        else:
            yield "Laplace scale = template scale / lambda"
    if plan.residual_sd_block is not None:
        terms = plan.design.term.values
        scaled = plan.standardized_coefficients
        yield "Scaled by regression_sd: " + ", ".join(terms[scaled.any(axis=0)])
        if not scaled.all():
            yield "Fitted units: " + ", ".join(terms[(~scaled).any(axis=0)])


def _regression_text(active, unit_models, fixed, *, mixed):
    lines = []
    for plan, targets in active:
        if targets[0].kind == "theta":
            continue
        pools = {pool for target in targets for pool in target.pool_index}
        units = {unit for target in targets for unit in target.unit_indices}
        applicable = dict.fromkeys(unit_models[unit] for unit in sorted(units))
        target_names = tuple(dict.fromkeys(target.kind for target in targets))
        scale = ", ".join(
            dict.fromkeys(
                ("log-" if target.conditional["link"] == "log" else "") + target.kind
                for target in targets
            )
        )
        heading = "DIF" if plan.person_effects else "Regression"
        lines.append(f"{heading}: {', '.join(target_names)} ~ {plan.formula}")
        names = ", ".join(applicable) + "; " if mixed else ""
        lines.append(f"  {names}{scale}; {len(pools)} independent parameter pool(s)")
        if plan.person_effects:
            lines.extend(f"  {line}" for line in _dif_law_text(plan, fixed))
            reference = (
                {":".join(plan.group_columns): plan.group_levels[0]}
                if plan.group_columns
                else {
                    record.name: record.levels[0]
                    for record in plan.feature_records
                    if record.kind == "category"
                }
            )
            if reference:
                lines.append(f"  Reference levels: {reference}")
    return lines


def _prior_law(block, role, conditional, *, details):
    """Render a conditional or ordinary prior while retaining its grouping identity."""
    if conditional is not None:
        scheme = conditional.conditional
        law = f"conditional {scheme['family']}(mu=X @ regression_coefficient, sigma=regression_sd"
        law += f", bounds={scheme['bounds']!r}" if scheme["bounds"] is not None else ""
        law += ")" + ("; log scale" if scheme["link"] == "log" else "")
        law += f"; noncentered={conditional.noncentered}" if details else ""
        identity = None
    else:
        prior = block.priors[str(role)]
        multiplier = None
        if block.scale_kind is not None:
            multiplier = (
                f"sqrt({block.scale_kind})"
                if block.scale_power == 0.5
                else block.scale_kind
                if block.scale_power == 1
                else f"{block.scale_kind}**{block.scale_power}"
            )
        law = _prior_text(prior, details=details, multiplier=multiplier)
        identity = PriorPreparation.key(prior)
        if block.bounds is not None:
            lower_kind, _, upper = block.bounds
            law = f"Truncated({law}, lower={lower_kind}, upper={upper})"
    return law + ("; ordered" if block.ordered else ""), identity


def _model_laws(prepared, fixed, active, *, details):
    """Describe declared laws for the canonical entries supplied by each binding."""
    population_ids = {block.binding_id for block in prepared.parameters.population.blocks}
    unit_membership = {}
    for entry, unit in prepared.parameter_unit_table().unit_index.items():
        unit_membership.setdefault(entry, []).append(unit)
    unit_models = prepared.design.unit_models
    conditionals = {
        (target.binding_id, target.prior_role): target
        for plan, targets in active
        if not plan.person_effects
        for target in targets
    }
    laws, known_population = {}, {}
    active_regression_blocks = {block.binding_id for plan, _ in active for block in plan.blocks}
    strength_templates = {
        plan.blocks[0].binding_id for plan, _ in active if plan.dif_strength is not None
    }
    entries_by_binding, templates = {}, {}
    for layout in prepared.parameters.layouts.values():
        owners = layout.entry_data.binding_id.values
        entries_by_binding.update(pd.RangeIndex(len(owners)).groupby(owners))
        templates[layout.kind] = samples.fixed_entries(layout, fixed)

    supplied_covariance = "covariance" in fixed
    for block in prepared.parameters.blocks:
        if (positions := entries_by_binding.get(block.binding_id)) is None:
            continue
        entries = positions.to_numpy()
        kind, component = block.kind, block.component
        population = block.binding_id in population_ids
        if (
            component == "regression"
            and not population
            and block.binding_id not in active_regression_blocks
        ):
            continue
        supplied = kind in fixed
        values, is_fixed = templates[kind]
        fixed_mask = is_fixed.ravel()[entries]
        if population:
            fully_fixed = fixed_mask.all()
            if fully_fixed and kind != "regression_coefficient":
                known_population[kind] = values
            if (
                kind == "covariance"
                or (supplied_covariance and not block.fixed_for_scoring)
                or (kind != "regression_coefficient" and fully_fixed and not details)
            ):
                continue
        model = "Population" if population else "Regression" if component == "regression" else None

        parts = []
        known = entries[fixed_mask]
        if len(known) and kind != "trait_correlation":
            if supplied and not details:
                parts.append((known, "supplied parameter values", None, None))
            else:
                known_values = values.ravel()[known]
                for value in np.unique(known_values):
                    parts.append(
                        (known[known_values == value], "fixed=" + _value_text(value), None, None)
                    )
        roles = prepared.parameters.layouts[kind].entry_data.prior_role.values[entries]
        for role in dict.fromkeys(roles[~fixed_mask]):
            if not role:
                continue
            conditional = conditionals.get((block.binding_id, role))
            law, identity = _prior_law(block, role, conditional, details=details)
            parts.append((entries[(roles == role) & ~fixed_mask], law, role, identity))

        for selected, law, role, identity in parts:
            memberships = [unit_membership.get((kind, entry), ()) for entry in selected]
            units = {unit for members in memberships for unit in members}
            applicable = model or ", ".join(
                dict.fromkeys(unit_models[unit] for unit in sorted(units))
            )
            label = "R" if kind == "trait_correlation" else kind
            if role is not None and block.binding_id in strength_templates:
                label += " (template)"
            if role is not None and block.orientation is not None:
                label += f" ({role})"
            shared = any(len(members) > 1 for members in memberships)
            key = _LawKey(applicable, label, law, identity, role is None)
            laws.setdefault(key, []).append(_LawPart(len(selected), units, shared))

    return laws, known_population


def _population_text(population, known, regression, *, details):
    """Substitute known population constants while leaving estimable quantities symbolic."""
    mean, sd, correlation, covariance = (
        known.get(key)
        for key in ("population_mean", "population_sd", "trait_correlation", "covariance")
    )
    group = "[group]" if population.groups else ""
    mu = _value_text(mean, details=details) if mean is not None else "population_mean" + group
    if regression is not None:
        mu = (
            "" if mean is not None and np.all(mean == 0) else mu + " + "
        ) + "X @ regression_coefficient"
        mu += group if population.specification.regression_by_group else ""
    if covariance is not None:
        cov = _value_text(covariance, details=details)
    elif correlation is not None and sd is not None:
        cov = _value_text(sd[..., :, None] * correlation * sd[..., None, :], details=details)
    elif sd is not None and np.all(sd == 1):
        cov = "R"
    else:
        scale = _value_text(sd, details=details) if sd is not None else "population_sd" + group
        cov = f"diag({scale}) @ R @ diag({scale})"
    return ["Population:", f"  theta ~ MvNormal(mu={mu}, cov={cov})"]


def model_summary(data: RuntimeOwner | PreparedData, *, details: bool = False) -> str:
    """Render the prepared model's measurement, population, and parameter laws.

    Args:
        data: Model or prepared inputs to describe.
        details: Include measurement IDs, prior details, and parameter scopes.

    Returns:
        A multiline model description.

    Raises:
        TypeError: If data is neither a Model nor PreparedData.
    """

    prepared, fixed, posterior_calibrated = inputs.resolve_prepared_inputs(data)
    design = prepared.design
    unit_ids = design.unit_ids
    models = list(dict.fromkeys(design.unit_models))
    mixed = len(models) > 1
    counts = [
        f"{len(prepared.coords[d]):,} {label}"
        for d, label in (
            ("person", "people"),
            ("trait", "traits"),
            ("block", "blocks"),
            ("item", "items"),
        )
        if len(prepared.coords[d])
    ]
    fc_statements = int((design.statement_channels == "fc").sum())
    if fc_statements:
        counts.append(f"{fc_statements:,} {'FC statements' if len(design.items) else 'statements'}")
    lines = [("Models: " if mixed else "Model: ") + ", ".join(models), ", ".join(counts)]

    item_rows = design.unit_channels[prepared.observations.index.unit] == "items"
    pair_rows = (prepared.observations.index.pair >= 0) & ~item_rows
    event_counts = [
        (int(pair_rows.sum()), "pair comparisons"),
        (int((~pair_rows & ~item_rows).sum()), "block events"),
        (int(item_rows.sum()), "item responses"),
    ]
    lines.append(
        "Observations: " + ("; ".join(f"{n:,} {label}" for n, label in event_counts if n) or "0")
    )

    lines.append("Measurements:")
    groups = labels.measurement_table(prepared).groupby(
        list(labels.MEASUREMENT_GROUP), sort=False, dropna=False
    )
    for (channel, response_format, link, size, categories), group in groups:
        noun = "block" if channel == "fc" else "item"
        unit = group.index[0]
        label = response_format if mixed else design.response_formats[unit]
        description = f"{len(group)} {noun}{'s' if len(group) != 1 else ''}"
        description += f", size={size}" if noun == "block" else ""
        description += f", link={link}" if pd.notna(link) else ""
        description += (
            f", categories={categories}"
            if isinstance(categories, tuple) or (pd.notna(categories) and categories > 2)
            else ""
        )
        multiplier = group.link_multiplier.iloc[0]
        description += f", link multiplier={multiplier}" if pd.notna(multiplier) else ""
        lines.append("  " + (str(label) + ": " if label else "") + description)
        if details:
            lines.append("    IDs: " + repr(tuple(group.unit)))

    fixed = fixed or {}
    if posterior_calibrated:
        lines.append("Calibration: posterior approximation")
    active = tuple(_active_regressions(prepared.parameters, fixed))
    theta = prepared.parameters.theta_regression
    population = prepared.parameters.population
    with PriorPreparation():
        laws, known = _model_laws(prepared, fixed, active, details=details)

    lines += _population_text(population, known, theta, details=details)
    if population.groups:
        groups = population.groups if details else len(population.groups)
        lines.append(f"  Groups: {groups!r}; reference={population.reference_group!r}")
    if theta is not None:
        lines.append(f"  theta ~ {theta.formula}")
    for key, parts in laws.items():
        if key.model == "Population" and not key.is_fixed:
            count = sum(part.count for part in parts)
            if key.label == "R":
                shape = prepared.parameters.layouts["trait_correlation"].shape
                count = " x ".join(map(str, shape))
            lines.append(f"  {key.label} [{count}] ~ {key.law}")
    if details:
        lines.append(
            f"  parameterization={population.theta_parameterization}; "
            f"theta_residual_scale={population.specification.theta_residual_scale!r}"
        )
        for plan, _ in active:
            settings = plan.design.attrs
            lines.append(
                "  "
                + "; ".join(
                    f"{key}={settings[key]}"
                    for key in ("center_predictors", "standardize", "coefficient_noncentered")
                )
            )

    lines += _regression_text(active, design.unit_models, fixed, mixed=mixed)
    for (role, formula), anchors in prepared.parameters.dif_anchors.items():
        lines.append(f"DIF anchors ({role} ~ {formula}): {anchors!r}")

    sections = {}
    law_counts = Counter((key.model, key.label, key.is_fixed) for key in laws)
    for key, parts in laws.items():
        if key.model == "Population" and not key.is_fixed:
            continue
        label, law = key.label, key.law
        heading = "Constraints:" if key.is_fixed else "Priors:"
        scopes = sorted(set().union(*(part.units for part in parts)))
        ids = tuple(np.asarray(unit_ids[i]).item() for i in scopes)
        if ids and law_counts[key.model, label, key.is_fixed] > 1:
            law += f"; scope={ids!r}" if len(ids) <= 3 else f"; {len(ids)} blocks/items"
        count = sum(part.count for part in parts)
        if key.is_fixed:
            law += f" [{count} fixed]"
        else:
            label += f" [{count}]"
        output = [f"    {label}{': ' if key.is_fixed else ' ~ '}{law}"]
        if details:
            if ids:
                output.append(f"      Blocks/items: {ids!r}")
            if any(part.shared for part in parts):
                output.append("      Parameters shared across blocks/items")
        sections.setdefault(heading, {}).setdefault(key.model, []).extend(output)
    for heading in ("Priors:", "Constraints:"):
        if heading in sections:
            lines.append(
                "Declared priors:" if posterior_calibrated and heading == "Priors:" else heading
            )
            for model, output in sections[heading].items():
                if mixed:
                    lines.append(f"  {model}:")
                lines.extend(output)
    return "\n".join(lines)
