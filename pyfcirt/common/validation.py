"""Small input primitives shared by data preparation and covariate encoding."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import pandas as pd


def validate_seed(value, *, allow_none=True) -> int | None:
    """Normalize an integer seed while rejecting booleans and negative values."""
    if value is None and allow_none:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        expected = "None or a nonnegative integer" if allow_none else "a nonnegative integer"
        raise ValueError(f"random_seed must be {expected}")
    return int(value)


def identifier(value, context: str) -> str | int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, Integral)):
        raise ValueError(f"{context} must be a nonempty string or integer; got {value!r}")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{context} must not be empty")
        return str(value)
    return int(value)


def identifiers(values, context: str) -> list[str] | list[int]:
    """Validate one entity's labels without casting across integer/string identities."""
    result = [identifier(value, context) for value in values]
    if len({type(value) for value in result}) > 1:
        raise ValueError(f"{context} mixes integer and string IDs; use one type consistently")
    return result


def require_frame(frame: pd.DataFrame, columns: Sequence[str], context: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{context} must be a pandas DataFrame")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{context} is missing columns: {sorted(missing)!r}")


def identity_index(frame, columns, context):
    """Build a unique index of typed entity identifiers."""
    require_frame(frame, columns, context)
    if not frame.columns.is_unique:
        raise ValueError(f"{context} has duplicate column names")
    labels = [identifiers(frame[column], f"{context}.{column}") for column in columns]
    index = (
        pd.Index(labels[0], dtype=object)
        if len(columns) == 1
        else pd.MultiIndex.from_arrays(labels)
    )
    if not index.is_unique:
        duplicates = index[index.duplicated()][:10].tolist()
        raise ValueError(f"{context} has duplicate IDs: {duplicates!r}")
    return index


def align_rows(data, keys, columns, context):
    """Match typed entity keys once and return source positions in requested order."""
    wanted = identity_index(keys, columns, f"{context} keys")
    source = identity_index(data, columns, f"{context} data")
    return match_rows(source, wanted, columns, context)


def match_rows(source, wanted, columns, context):
    """Match validated typed indices in the requested order."""
    if not len(wanted):
        raise ValueError(f"{context} keys must contain at least one entity")
    positions = source.get_indexer(wanted)
    if (missing := positions < 0).any():
        raise ValueError(
            f"{context} is missing required IDs in {columns!r}: {wanted[missing][:10].tolist()!r}"
        )
    return positions, wanted


def has_labelled_axes(data, axes: Sequence[str]) -> bool:
    """Check that each named axis has nonempty, unique, explicit labels."""
    return all(
        data.sizes.get(axis, 0) > 0
        and axis in data.coords
        and data[axis].dims == (axis,)
        and data[axis].to_index().is_unique
        and not data[axis].isnull().any().item()
        for axis in axes
    )


def fixed_values_match(values, template, positions=None):
    """Compare supplied values at their stored precision, with leading sample axes."""
    actual, expected = np.asarray(values), np.asarray(template)
    if positions is not None:
        leading = actual.shape[: actual.ndim - expected.ndim]
        actual = actual.reshape((*leading, -1))[..., positions]
        expected = expected.reshape(-1)[positions]
    if (actual.dtype.kind in "iu" or expected.dtype.kind in "iu") and np.result_type(
        actual, expected
    ).kind == "f":
        # Python compares integers exactly even when NumPy would promote the pair to float64.
        return np.array_equal(
            actual.astype(object), np.broadcast_to(expected.astype(object), actual.shape)
        )
    if actual.dtype.kind == "f":
        expected = expected.astype(actual.dtype)
        return np.allclose(actual, expected, rtol=0, atol=8 * np.finfo(actual.dtype).eps)
    return np.array_equal(actual, np.broadcast_to(expected, actual.shape))
