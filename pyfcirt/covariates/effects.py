"""Shared coefficient and respondent effects for native bindings and analysis."""

import jax.numpy as jnp
import pytensor.tensor as pt
from pytensor import wrap_jax

from pyfcirt.covariates.pairwise import PairwiseL1, PairwiseL1RV
from pyfcirt.models.priors import bind_prior


def bind_dif_coefficient(declaration, *, name, shape, strength, upper):
    """Bind one frozen coefficient pool to its declaration's shared strength."""
    op = declaration.owner.op
    if isinstance(op, PairwiseL1RV):
        if upper is not None:
            return PairwiseL1.conditioned(declaration, name, shape, strength, upper)
        unit = PairwiseL1.dist(shape[-1] + 1)
        return bind_prior(unit, name=name, shape=shape) / strength
    return bind_prior(declaration, name=name, shape=shape) / strength


def indexed_mean(matrix, coefficients, rows, pools):
    """Gather the active design and coefficient rows before taking their products."""
    return jnp.einsum("...t,...t->...", matrix[rows], coefficients[pools])


def effective_coefficients(plan, coefficients, scale, *, tensor):
    """Convert standardized draws to the fitted design's coefficient units."""
    if scale is None:
        return coefficients
    return coefficients * tensor.where(plan.standardized_coefficients, scale[..., :, None], 1.0)


def offset_parameter(baseline, offset, link, *, tensor):
    """Apply a respondent offset on the prepared parameter's link scale."""
    return baseline * tensor.exp(offset) if link == "log" else baseline + offset


def apply_person_effects(values, effects, bindings):
    """Apply each bound effect only to matched observed parameter positions."""
    for effect in effects:
        matrix, coefficients = bindings[effect.regression_name]
        offset = wrap_jax(indexed_mean, allow_eval=False)(
            matrix, coefficients, effect.person, effect.pool
        )
        baseline = values[effect.position]
        actual = offset_parameter(baseline, offset, effect.link, tensor=pt)
        values = pt.set_subtensor(values[effect.position], actual)
    return values
