"""Generate one actual dataset from the existing native measurement distributions."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from decimal import Decimal
from secrets import randbits
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import xarray as xr
from numpy.typing import ArrayLike

from pyfcirt.analysis.inputs import read_parameter_point, sample_source
from pyfcirt.analysis.prediction import jax_key, native_forward
from pyfcirt.analysis.samples import inference_method
from pyfcirt.common.validation import validate_seed
from pyfcirt.data.generation import (
    prepare_automatic_generation,
    prepare_generated,
    prepare_generation,
    simulation_parameter_point,
)
from pyfcirt.data.validation import validate_parameters
from pyfcirt.models.assembly import ModelGraph
from pyfcirt.runtime import RuntimeOwner, model_runtime

if TYPE_CHECKING:
    from pyfcirt.data.prepare import PreparedData
    from pyfcirt.models.specification import MeasurementSpec


def generate_simulation(
    model: RuntimeOwner | MeasurementSpec | str | None,
    *,
    source: str,
    parameters: xr.Dataset | Mapping[str, ArrayLike] | None,
    draw: tuple[Hashable, Hashable] | None,
    administration: xr.Dataset | None,
    random_seed: int | None,
    n_persons: int | None,
    n_traits: int | None,
    n_blocks: int | None,
    block_size: int | None,
    response_format: str | None,
) -> tuple[PreparedData, xr.Dataset]:
    """Return prepared generated responses and their validated joint parameter draw."""
    automatic = not isinstance(model, RuntimeOwner)
    if source not in {"prior", "posterior", "fixed"}:
        raise ValueError("source must be prior, posterior or fixed")
    if (source == "fixed") != (parameters is not None):
        raise ValueError("parameters must be supplied exactly when source='fixed'")
    if source != "posterior" and draw is not None:
        raise ValueError("draw is only valid for source='posterior'")
    design_options = n_persons, n_traits, n_blocks, block_size, response_format
    if automatic:
        if source != "prior" or administration is not None:
            raise ValueError("Automatic designs require source='prior' and no administration")
    elif any(value is not None for value in design_options):
        raise ValueError(
            "Automatic design options require a model name or declaration, or no model"
        )
    seed = validate_seed(random_seed)
    entropy = randbits(128) if seed is None else seed
    selection, forward = jax.random.split(jax_key(entropy))
    forward_seed = int(jax.random.bits(forward, dtype=jnp.uint32))
    if automatic:
        prepared = prepare_automatic_generation(
            model,
            n_persons=100 if n_persons is None else n_persons,
            n_traits=3 if n_traits is None else n_traits,
            n_blocks=12 if n_blocks is None else n_blocks,
            block_size=3 if block_size is None else block_size,
            response_format=response_format,
            seed=int(jax.random.bits(selection, dtype=jnp.uint32)),
        )
        # Preparation already owns the full graph contract. Only the completed
        # generated analysis needs a Model and its published result metadata.
        graph = ModelGraph.build(prepared)
        point = selected_draw = None
    else:
        runtime = model_runtime(model)
        prepared = model.prepared
        point, selected_draw = _generation_point(
            model,
            runtime,
            source,
            parameters,
            draw,
            selection,
            existing_people=administration is None,
        )
        if source == "prior":
            runtime.prior_conditioning()
        if administration is None:
            graph = runtime.bindings
        else:
            prepared = prepare_generation(prepared, administration, fixed_parameters=point)
            approximation = runtime.calibration_prior if source == "prior" else None
            graph = ModelGraph.build(prepared, approximation=approximation)
    names = [*prepared.parameters.point_layouts, "theta"]
    response_names = [batch.response_name for batch in prepared.batches]
    if source == "prior" or administration is not None:
        # One native call shares the same joint parameter realization with its answers.
        combined = graph.evaluation().prior_draws(draws=1, random_seed=forward_seed)
    else:
        # These singleton axes adapt a real point to native forward sampling only.
        # They are never saved or presented as a posterior sample group.
        labels = selected_draw if selected_draw is not None else (0, 0)
        trace = point.expand_dims(chain=[labels[0]], draw=[labels[1]])
        combined = native_forward(
            graph,
            trace,
            [*names, *response_names],
            sample_names=response_names,
            random_seed=forward_seed,
            progressbar=False,
        )
    one = combined.isel(chain=0, draw=0, drop=True)
    truth = one[names]
    validate_parameters(prepared, truth, include_theta=True)
    state = prepare_generated(prepared, one[response_names])
    if selected_draw is not None:
        truth = truth.assign_coords(source_chain=selected_draw[0], source_draw=selected_draw[1])
    # Decimal preserves every word even beyond Python's integer-to-string digit limit.
    entropy_text = str(Decimal(entropy))
    truth.attrs = {
        "source": source,
        "random_seed": "unspecified" if seed is None else seed if seed < 2**63 else entropy_text,
        "seed_entropy": entropy_text,
        "rng": "jax.random",
        "forward_seed": forward_seed,
        "source_inference_method": (
            inference_method(model.idata) if source == "posterior" else "none"
        ),
        "person_parameters": "fresh population draw"
        if automatic or administration is not None
        else "same people",
        "response_law": "native measurement events; TIRT/GTUM are comparisons, not joint rankings",
    }
    return state, truth


def _generation_point(model, runtime, source, parameters, draw, selection, *, existing_people):
    """Select and align the supplied point or one actual posterior draw."""
    point = selected_draw = None
    if source == "posterior":
        samples = sample_source(model, runtime.fixed_reference)
        posterior = samples.posterior
        if draw is None:
            index = int(
                jax.random.randint(
                    selection, (), 0, posterior.sizes["chain"] * posterior.sizes["draw"]
                )
            )
            draw = (
                posterior.chain.values[index // posterior.sizes["draw"]],
                posterior.draw.values[index % posterior.sizes["draw"]],
            )
        point = read_parameter_point(samples, draw=draw, include_person=existing_people)
        selected_draw = tuple(draw)
    elif source == "fixed":
        point = simulation_parameter_point(model.prepared, parameters)
        if existing_people:
            point = validate_parameters(
                model.prepared,
                point,
                fixed_parameters=runtime.fixed_reference,
                include_theta=True,
            )

    return point, selected_draw
