"""Runtime snapshots and structural preparation comparisons."""

from copy import deepcopy

import xarray as xr


def runtime_snapshot(prepared):
    """Snapshot arrays/metadata while retaining opaque templates and trained encoders."""
    objects = [
        value
        for plan in prepared.parameters.regressions
        for value in (plan.design.attrs["encoder"], *plan.priors.values())
    ]
    groups = {
        **prepared.result_metadata,
        "observed_data": prepared.observed_data,
        **{f"covariates/{plan.name}": plan.design for plan in prepared.parameters.regressions},
    }
    tree = xr.DataTree.from_dict(groups)
    tree.attrs["purpose"] = prepared.observations.purpose
    return deepcopy(tree, memo={id(value): value for value in objects})


def assert_same_preparation(actual, expected):
    """Compare arrays and native statistical declarations, not opaque object identities."""
    from pyfcirt.models.priors import PriorPreparation

    xr.testing.assert_equal(actual.design_dataset, expected.design_dataset)
    xr.testing.assert_equal(actual.parameters.uses, expected.parameters.uses)
    for name, layout in expected.parameters.layouts.items():
        xr.testing.assert_equal(actual.parameters.layouts[name].entry_data, layout.entry_data)
    xr.testing.assert_equal(actual.observed_data, expected.observed_data)
    for a, b in zip(
        (
            *(m.specification for m in actual.parameters.measurements),
            actual.parameters.population.specification,
        ),
        (
            *(m.specification for m in expected.parameters.measurements),
            expected.parameters.population.specification,
        ),
        strict=True,
    ):
        assert type(a) is type(b)
        assert PriorPreparation.key(vars(a)) == PriorPreparation.key(vars(b))
    for left, right in zip(actual.parameters.blocks, expected.parameters.blocks, strict=True):
        assert left.binding_id == right.binding_id
        assert PriorPreparation.key(dict(left.priors)) == PriorPreparation.key(dict(right.priors))
    assert (
        actual.parameters.population.theta_parameterization
        == expected.parameters.population.theta_parameterization
    )
    assert actual.observations.purpose == expected.observations.purpose
    assert [(b.events.response_format, b.events.labels) for b in actual.batches] == [
        (b.events.response_format, b.events.labels) for b in expected.batches
    ]
