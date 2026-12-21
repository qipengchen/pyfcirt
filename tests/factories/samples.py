"""Labelled parameter points and supplied sample trees without inference."""

import numpy as np
import xarray as xr

from tests.factories.inputs import mixed_model


def labelled_point(model, values):
    graph = model.build()
    return xr.Dataset(
        {
            name: xr.DataArray(
                np.asarray(value),
                dims=graph.named_vars_to_dims[name],
                coords={
                    dim: np.asarray(graph.coords[dim], dtype=object)
                    for dim in graph.named_vars_to_dims[name]
                },
            )
            for name, value in values.items()
        }
    )


def prepared_point(model, values):
    """Label final parameters from the prepared layouts without building a native graph."""
    prepared = model.prepared
    coords = prepared.coords
    arrays = {}
    for name, value in values.items():
        dims = prepared.parameters.layouts[name].dims
        arrays[name] = xr.DataArray(value, dims=dims, coords={dim: coords[dim] for dim in dims})
    return xr.Dataset(arrays)


def supplied_samples(model, posterior, *, inference_method):
    """Build a valid supplied tree from labelled draws without publishing it."""
    samples = xr.DataTree.from_dict({"posterior": model.prepared.annotate_coordinates(posterior)})
    samples.attrs.update(
        inference_method=inference_method, sampling_test_provenance="supplied arrays; no inference"
    )
    return samples


def supplied_posterior(model, values, *, inference_method, chains=("supplied",), draws=(3, 9)):
    posterior = values.expand_dims(
        chain=np.asarray(tuple(chains), dtype=object), draw=np.asarray(tuple(draws), dtype=object)
    )
    model.attach_samples(supplied_samples(model, posterior, inference_method=inference_method))
    return model


def workflow_point(model):
    values = {
        "population_mean": np.zeros((1, 2)),
        "covariance": np.eye(2),
        "loading": np.ones(11),
        "statement_intercept": [0.0, 0.1, 0.0, 0.3, 0.4, 0.0, 0.6, 0.7, 0.8],
        "item_intercept": [0.2],
        "lower_asymptote": [0.0],
        "upper_asymptote": [1.0],
        "category_intercept": [0.0, -0.3, -0.8],
        "theta": [[-0.4, 0.2], [0.6, -0.1]],
    }
    for layout in model.prepared.parameters.layouts.values():
        if layout.kind in {"regression_coefficient", "regression_sd"}:
            values[layout.kind] = np.where(
                np.isfinite(layout.fixed),
                layout.fixed,
                0.0 if layout.kind == "regression_coefficient" else 0.2,
            )
    return labelled_point(model, values)


def ranking_samples(model):
    """Explicit labelled final values, not a fitted posterior or convergence claim."""

    graph = model.build()
    values = {
        "theta": [[0.1, -0.2], [-0.1, 0.4]],
        "population_mean": [[0.0, 0.0]],
        "covariance": np.eye(2),
        "loading": [1.0, 1.2, 0.8],
        "residual_variance": [0.5, 0.6, 0.7],
        "statement_effect": [0.0, 0.1, -0.1],
        "threshold": [0.0, 0.0, 0.0],
    }
    posterior = xr.Dataset(
        {
            name: xr.DataArray(
                value,
                dims=graph.named_vars_to_dims[name],
                coords={dim: list(graph.coords[dim]) for dim in graph.named_vars_to_dims[name]},
            )
            for name, value in values.items()
        }
    ).expand_dims(chain=[0, 1], draw=np.arange(6))
    return xr.DataTree.from_dict(
        {
            "posterior": model.prepared.annotate_coordinates(posterior),
            "sample_stats": xr.Dataset(
                {"diverging": (("chain", "draw"), np.zeros((2, 6), dtype=bool))},
                coords={"chain": [0, 1], "draw": np.arange(6)},
            ),
        }
    )


def theta_samples(model):
    theta = xr.Dataset(
        {"theta": (("chain", "draw", "person", "trait"), np.zeros((1, 2, 2, 2)))},
        coords={
            "chain": [0],
            "draw": [3, 7],
            "person": model.prepared.coords["person"],
            "trait": model.prepared.coords["trait"],
        },
    )
    return xr.DataTree.from_dict({"posterior": theta})


def coefficient_model():
    model = mixed_model()
    point = prepared_point(
        model,
        {
            "loading": np.ones(11),
            "statement_intercept": np.zeros(9),
            "item_intercept": [0.0],
            "category_intercept": [0.0, 0.2, -0.3],
        },
    )
    return supplied_posterior(
        model, point, inference_method="mcmc", chains=("a", "b"), draws=range(12)
    )


def attach_stored_draws(model, layouts, values):
    """Publish supplied canonical arrays and prepared constants, without a graph."""
    prepared = model.prepared
    posterior = xr.Dataset(
        {
            layout.kind: xr.DataArray(
                np.where(np.isfinite(layout.fixed), layout.fixed, values[layout.kind]),
                dims=("chain", "draw", *layout.dims),
                coords={dim: prepared.coords[dim] for dim in layout.dims},
            )
            for layout in layouts
            if layout.kind in values
        },
        coords={"chain": ["left", "right"], "draw": np.arange(12)},
    )
    model.attach_samples(supplied_samples(model, posterior, inference_method="mcmc"))
