"""Align and validate external parameter values against the prepared contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from pyfcirt.common.validation import fixed_values_match, identifiers
from pyfcirt.models.population import PopulationFactory


def _require_finite_real(value, message):
    if value.dtype.kind not in "iuf" or not np.isfinite(value.values).all():
        raise ValueError(message)


def align_point_axes(coords, point, shapes, *, sample_dims=(), exact=False):
    """Check each shared physical axis once per source, aligning explicit points only."""
    axes, reorder = {}, {}
    for name, dims in shapes.items():
        actual, expected = point[name].dims, (*sample_dims, *dims)
        if actual != expected:
            can_transpose = not exact and len(actual) == len(dims) and set(actual) == set(dims)
            if not can_transpose:
                raise ValueError(f"{name}: expected final dimensions {expected}, received {actual}")
        axes.update(dict.fromkeys(dims, name))
    for dim, name in axes.items():
        actual, expected = point.get_index(dim), pd.Index(coords[dim])
        if dim not in point.coords or not actual.is_unique or len(actual) != len(expected):
            raise ValueError(f"{name}: final coordinates for {dim!r} must match the frozen design")
        if not exact:
            identifiers(actual, f"{name}.{dim}")
        if not actual.equals(expected):
            if exact or np.any((positions := actual.get_indexer(expected)) < 0):
                raise ValueError(f"{name}: final labels must match the frozen design")
            reorder[dim] = positions
    return point.isel(reorder) if reorder else point


def align_ability(coords, theta):
    if not isinstance(theta, xr.DataArray):
        raise TypeError("theta must be a labelled DataArray")
    dims = ("person", "trait")
    theta = align_point_axes(coords, theta.to_dataset(name="theta"), {"theta": dims}).theta
    _require_finite_real(theta, "theta: fixed values must be finite real numbers")
    return theta.transpose(*dims)


def validate_parameters(
    prepared,
    point: xr.Dataset,
    *,
    scoring: bool = False,
    fixed_parameters: xr.Dataset | None = None,
    include_theta: bool = False,
    theta: xr.DataArray | None = None,
) -> xr.Dataset:
    """Validate one final parameter point against the prepared axes and constraints."""
    if not isinstance(point, xr.Dataset) or {"chain", "draw"}.intersection(point.dims):
        raise TypeError("parameters must be a final-parameter Dataset without chain/draw")
    coords = prepared.coords
    required = {
        layout.kind: layout
        for layout in prepared.parameters.layouts.values()
        if not scoring or layout.fixed_for_scoring
    }
    if scoring:
        needed = {
            name
            for name, layout in required.items()
            if layout.entry_data.fixed_for_scoring.values.ravel()[layout.free_flat].any()
        }
        if missing := needed - point.data_vars.keys():
            raise ValueError(f"Missing final fixed parameters: {sorted(missing)}")
    values, shapes = {}, {}
    if include_theta:
        if theta is None:
            if "theta" not in point:
                raise ValueError(
                    "Provide theta(person, trait), or include final theta in parameters"
                )
            shapes["theta"] = ("person", "trait")
        else:
            values["theta"] = align_ability(coords, theta)
    shapes.update({name: layout.dims for name, layout in required.items() if name in point})
    aligned = align_point_axes(coords, point, shapes)
    for name, dims in shapes.items():
        value = aligned[name].transpose(*dims)
        layout = required.get(name)
        _require_finite_real(value, f"{name}: fixed values must be finite real numbers")
        if (
            layout is not None
            and len(layout.fixed_flat)
            and not fixed_values_match(value.values, layout.fixed, layout.fixed_flat)
        ):
            raise ValueError(f"{name}: fixed values conflict with structural constraints")
        values[name] = value
    result = xr.Dataset(values, attrs=dict(point.attrs))
    if prepared.output_coords.keys() & result.coords.keys():
        # Verify supplied identities before discarding auxiliary coordinates.
        prepared.annotate_coordinates(result, positions={})
    return constrain_parameter_point(result, required, fixed_parameters)


def constrain_parameter_point(point, layouts, fixed_parameters):
    """Check final values after their parameter axes and fixed entries are verified."""
    result = point.reset_coords(drop=True)
    if fixed_parameters is not None:
        result = result.merge(
            fixed_parameters, compat="equals", join="exact", combine_attrs="override"
        )
    validate_parameter_support(point, layouts, fixed=fixed_parameters)
    return result


def validate_parameter_support(parameters, layouts, *, fixed=None):
    """Check prepared constraints on aligned final values, per point or sample state."""
    checked = {}
    for name, layout in layouts.items():
        if name in parameters:
            values = parameters[name].values
        elif fixed is not None and name in fixed:
            values = fixed[name].values
        elif not len(layout.free_flat):
            values = layout.fixed
        else:
            continue
        leading = values.shape[: values.ndim - len(layout.shape)]
        checked[name] = values.reshape((*leading, -1))

    for name, values in checked.items():
        layout = layouts[name]
        entries = layout.entry_data
        if name in parameters:
            domain = entries.domain.values
            positive, unit = domain == "positive", domain == "unit"
            if positive.any() and np.any(values[..., positive] <= 0):
                raise ValueError(f"{name}: values must be positive")
            if unit.any():
                probabilities = values[..., unit]
                if np.any((probabilities < 0) | (probabilities > 1)):
                    raise ValueError(f"{name}: values must lie inside [0, 1]")
            sides = entries.orientation.values
            above = entries.strict_positive.values & (sides > 0)
            below = entries.strict_negative.values & (sides < 0)
            if (above.any() and np.any(values[..., above] < 0)) or (
                below.any() and np.any(values[..., below] > 0)
            ):
                raise ValueError(f"{name}: values violate frozen location-side constraints")
            if name == "covariance":
                covariance = values.reshape((*values.shape[:-1], *layout.shape))
                eps = 8 * np.finfo(values.dtype).eps if values.dtype.kind == "f" else 0
                if not np.allclose(covariance, covariance.swapaxes(-1, -2), rtol=eps, atol=eps):
                    raise ValueError("covariance: covariance must be symmetric")
                try:
                    np.linalg.cholesky(covariance)
                except np.linalg.LinAlgError as error:
                    raise ValueError("covariance: covariance must be positive definite") from error
                correlation = layouts.get("trait_correlation")
                if (
                    len(layout.shape) == 3
                    and correlation is not None
                    and len(correlation.shape) == 2
                ):
                    PopulationFactory.validate_shared_covariance(covariance)
        groups = entries.ordered_group_index.values
        # The catalogue packs each ordered group contiguously in its native order.
        consecutive = np.flatnonzero((groups[:-1] >= 0) & (groups[:-1] == groups[1:]))
        if len(consecutive) and np.any(values[..., consecutive + 1] <= values[..., consecutive]):
            raise ValueError(f"{name}: thresholds must be strictly increasing")

        upper = entries.upper_limit.values
        bounded = ~np.isnan(upper)
        if bounded.any() and np.any(values[..., bounded] > upper[bounded]):
            raise ValueError(f"{name}: values violate declared bounds")
        lower_kinds = entries.lower_kind.values
        lower_indices = entries.lower_entry_index.values
        for lower in set(lower_kinds) & checked.keys():
            linked = lower_kinds == lower
            if np.any(checked[lower][..., lower_indices[linked]] >= values[..., linked]):
                raise ValueError(f"{name}: lower asymptotes must be below upper asymptotes")


def calibration_values(prepared, parameters, *, partial=False, existing=None):
    """Validate and detach calibration values, optionally retaining a fixed snapshot."""
    if existing is not None:
        names = {
            layout.kind
            for layout in prepared.parameters.layouts.values()
            if layout.fixed_for_scoring
        }
        existing = existing[list(names & existing.data_vars.keys())]
    point = validate_parameters(
        prepared, parameters, scoring=not partial, fixed_parameters=existing
    )
    if partial:
        # A partly updated final node can require an actual native RV as a constant.
        native = {name: value for name, value in parameters.data_vars.items() if name not in point}
        if any(not np.isfinite(value.values).all() for value in native.values()):
            raise ValueError("Fixed native calibration values must be finite")
        # Keep the validated auxiliary labels even when every native RV is already final.
        point = point.merge(
            xr.Dataset(native, coords=parameters.coords), join="exact", compat="equals"
        )
    return point.copy(deep=True)
