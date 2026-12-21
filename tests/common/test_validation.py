"""Typed identifiers, labelled axes and precision-aware fixed values."""

import numpy as np
import pytest

from pyfcirt.common.validation import fixed_values_match, identifier


@pytest.mark.parametrize("value", [7, "7"])
def test_identifier_preserves_type(value):
    assert type(identifier(value, "id")) is type(value)


@pytest.mark.parametrize("value", [True, np.bool_(False), 1.2, "", "  "])
def test_identifier_rejects_ambiguous_values(value):
    with pytest.raises(ValueError):
        identifier(value, "id")


def test_fixed_values_match_accepts_lists_with_sample_axes_and_positions():
    values = [[[1.0, 9.0], [8.0, 4.0]], [[1.0, 7.0], [6.0, 4.0]]]
    template = [[1.0, 0.0], [0.0, 4.0]]

    assert fixed_values_match(values, template, positions=[0, 3])
    assert not fixed_values_match(values, template, positions=[1, 3])


def test_exact_integer_fixed_values_above_float_precision():
    import numpy as np

    for integer in (np.int64(2**53 + 1), np.uint64(2**63 + 1)):
        rounded = float(integer)
        assert not fixed_values_match([integer], [rounded])
        assert not fixed_values_match([rounded], [integer])
        assert fixed_values_match([integer], [int(integer)])
    assert not fixed_values_match([np.uint64(2**63)], [np.int64(2**63 - 1)])
    assert fixed_values_match([np.uint64(2**53 + 1)], [np.int64(2**53 + 1)])
    eps = np.finfo(np.float32).eps
    assert fixed_values_match(np.array([1 + 8 * eps], np.float32), [1.0])
    assert not fixed_values_match(np.array([1 + 9 * eps], np.float32), [1.0])


def test_sample_labels_reject_missing_values():
    import numpy as np
    import pandas as pd
    import xarray as xr

    from pyfcirt.common.validation import has_labelled_axes

    for missing in (np.nan, None, pd.NA, pd.NaT):
        data = xr.Dataset(coords={"chain": [0], "draw": [1, missing]})
        assert not has_labelled_axes(data, ("chain", "draw"))
