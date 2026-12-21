"""Supplied information cases and observation of real Fisher evaluations."""

from importlib import import_module

import numpy as np
import pandas as pd
import xarray as xr

import pyfcirt as fc
from tests.factories.samples import labelled_point, supplied_posterior


def fixed_information_model(*, missing=False, regression=False, one_person=False):
    data = fc.ItemInput(
        {"traits": {"A": ["item"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [1, 2],
                    "item_id": ["item"] * 2,
                    "response": [None if missing == "all" else 0, None if missing else 1],
                }
            ).iloc[: 1 if one_person else 2],
            format="item_long",
        ),
    )
    model = fc.Model(fc.PreparedData.from_inputs(data))
    if regression:
        model.add_regressions(
            {
                "theta": fc.Regression(
                    "x", pd.DataFrame({"person_id": [1, 2], "x": [-1.0, 1.0]}), id="person_id"
                )
            }
        )
    point = labelled_point(
        model,
        {
            "theta": [[-0.5]] if one_person else [[-0.5], [0.8]],
            "covariance": [[1.0]],
            "population_mean": [[0.0]],
            "loading": [1.1],
            "item_intercept": [0.2],
            "lower_asymptote": [0.0],
            "upper_asymptote": [1.0],
        },
    )
    if regression:
        point["regression_coefficient"] = labelled_point(model, {"regression_coefficient": [0.2]})[
            "regression_coefficient"
        ]
    # Explicit fixed arrays exercise the MCMC-only gate; no sampler is executed.
    return supplied_posterior(model, point, inference_method="mcmc")


def rank_triad(rows):
    source = fc.FCInput(
        {"traits": {"A": ["a", "c"], "B": ["b"]}, "blocks": {"triad": ["a", "b", "c"]}},
        fc.ResponseTable(
            pd.DataFrame(
                {"person_id": np.arange(rows), "block_id": "triad", "response": [[1, 2, 3]] * rows}
            ),
            format="block_long",
        ),
        model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}),
        response_format="rank",
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    prior = fc.prior_predictive(model, draws=1, random_seed=16, store=False)
    point = prior["prior"].to_dataset().isel(chain=0, draw=0, drop=True)
    point = point.assign(
        theta=point.theta.copy(
            data=np.linspace(-0.5, 0.5, point.theta.size).reshape(point.theta.shape)
        ),
        statement_intercept=xr.zeros_like(point.statement_intercept),
    )
    return model, point


def record_fisher_batches(monkeypatch):
    module = import_module("pyfcirt.analysis.information")
    original = module._batch_fisher
    sizes = []

    def record(ability, *args, **kwargs):
        sizes.append(len(ability))
        return original(ability, *args, **kwargs)

    monkeypatch.setattr(module, "_batch_fisher", record)
    return sizes
