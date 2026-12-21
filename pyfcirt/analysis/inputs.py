"""Resolve analysis inputs against one model runtime and its calibration reference."""

from __future__ import annotations

from collections.abc import Hashable

import numpy as np
import xarray as xr

from pyfcirt.analysis.samples import (
    APPROXIMATE_METHODS,
    SampleSource,
    final_parameter_sources,
    inference_method,
    posterior_samples,
    require_mcmc,
)
from pyfcirt.common.validation import fixed_values_match
from pyfcirt.data.prepare import PreparedData
from pyfcirt.data.validation import _require_finite_real, align_ability, align_point_axes
from pyfcirt.runtime import ModelRuntime, RuntimeOwner, model_runtime, posterior_calibrated


def resolve_prepared_inputs(
    data: RuntimeOwner | PreparedData,
) -> tuple[PreparedData, xr.Dataset | None, bool]:
    """Resolve the prepared design and calibration without requiring a graph or samples."""
    if isinstance(data, PreparedData):
        return data, data.fixed_parameters, posterior_calibrated(data)
    runtime = model_runtime(data)
    return data.prepared, runtime.fixed_reference, runtime.posterior_calibrated


def sample_source(
    model: RuntimeOwner, fixed: xr.Dataset | None, *, mcmc: bool = False
) -> SampleSource:
    """Read the current posterior with its resolved calibration and inference provenance."""
    idata = model.idata
    posterior = posterior_samples(idata)
    method = inference_method(idata)
    if mcmc:
        require_mcmc(method)
    return SampleSource(model.prepared, posterior, fixed, method)


def summary_source(
    model: RuntimeOwner, runtime: ModelRuntime, idata: xr.DataTree | None
) -> SampleSource:
    """Check external samples once and allow fixed-only summaries without a fitted posterior."""
    if idata is not None:
        posterior, _ = runtime.checked_samples(idata)
    else:
        idata = model.idata
        posterior = posterior_samples(idata) if "posterior" in idata else xr.Dataset()
    return SampleSource(
        model.prepared,
        posterior,
        runtime.fixed_reference,
        inference_method(idata),
    )


def parameter_point(
    model: RuntimeOwner,
    *,
    draw: tuple[Hashable, Hashable] | None = None,
    include_person: bool = True,
) -> xr.Dataset:
    """Read canonical final parameter values.

    Args:
        model: Prepared model with posterior samples.
        draw: Chain and draw labels for a joint sample. None selects posterior means.
        include_person: Include respondent-specific parameters and abilities.

    Returns:
        A labelled dataset of final values, including any fixed values.

    Raises:
        KeyError: A requested chain or draw label is absent.
        TypeError: include_person is not boolean.
        ValueError: Required posterior values are missing or invalid.
    """
    if not isinstance(include_person, bool):
        raise TypeError("include_person must be boolean")
    source = sample_source(model, model_runtime(model).fixed_reference)
    return read_parameter_point(source, draw=draw, include_person=include_person)


def read_parameter_point(
    samples: SampleSource, *, names=None, draw=None, include_person=True, theta=None
):
    """Project the requested final variables from fixed values and labelled draws."""
    prepared = samples.prepared
    if names is None:
        layouts = {
            name: layout
            for name, layout in prepared.parameters.point_layouts.items()
            if include_person or layout.fixed_for_scoring
        }
        if include_person and theta is None:
            layouts["theta"] = None
    else:
        layouts = {name: prepared.parameters.layouts[name] for name in names}

    shapes = {
        name: layout.dims if layout else ("person", "trait") for name, layout in layouts.items()
    }
    result = {}
    for source, selected, sample_dims in final_parameter_sources(samples, layouts, draw=draw):
        align_point_axes(
            prepared.coords,
            source,
            {name: shapes[name] for name in selected},
            sample_dims=sample_dims,
            exact=True,
        )
        for name in selected:
            value, layout = source[name], layouts[name]
            fixed_entries = layout is not None and len(layout.fixed_flat)
            if value.dtype.kind not in "iuf":
                raise ValueError(f"{name}: final values must be finite real numbers")
            if fixed_entries and not fixed_values_match(
                value.data, layout.fixed, layout.fixed_flat
            ):
                raise ValueError(f"{name}: final values conflict with fixed entries")
            if sample_dims:
                value = value.mean(sample_dims, skipna=False)
                if fixed_entries:
                    value = value.where(np.isnan(layout.fixed), layout.fixed.astype(value.dtype))
            _require_finite_real(value, f"{name}: final values must be finite real numbers")
            result[name] = value

    result = {name: result[name] for name in layouts}
    if theta is not None:
        result["theta"] = align_ability(prepared.coords, theta)
    method = samples.inference_method
    point = xr.Dataset(
        result,
        attrs={
            "inference_method": method or "unspecified",
            "point": "final-node mean" if draw is None else "joint sample",
            "approximate": int(method in APPROXIMATE_METHODS),
        },
    )
    return prepared.annotate_coordinates(point, positions={})
