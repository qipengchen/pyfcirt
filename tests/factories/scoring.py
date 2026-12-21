"""Scoring inputs for distinct GTUM designs and prior-draw calibration."""

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from tests.factories.samples import labelled_point


def gtum_model(*, block_effect=False, fixed_parameters=None):
    rows = [("block", 1, "a", "A", 1, 1), ("block", 2, "b", "B", -1, 1)]
    if block_effect:
        rows.append(("block", 3, "c", "A", 1, 1))
    design = pd.DataFrame(
        rows,
        columns=["block_id", "position", "statement_id", "trait", "location_side", "keying"],
    )
    source = fc.FCInput(
        design,
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": [1, 2],
                    "block_id": ["block"] * 2,
                    "response": [[1, 2, 3], [2, 1, 3]] if block_effect else [[1, 2], [2, 1]],
                }
            ),
            format="block_long",
        ),
        model=fc.GTUM(block_effect=block_effect),
    )
    return fc.Model(fc.PreparedData.from_inputs(source, fixed_parameters=fixed_parameters))


def gtum_block_effect_model():
    source = fc.FCInput(
        "[traits]\nA ~ a c\nB ~ b\n[blocks]\ntriple ~ a b c\nside + ~ a b c",
        fc.ResponseTable(
            pd.DataFrame(
                {
                    "person_id": ["p"],
                    "block_id": ["triple"],
                    "statement_1": ["a"],
                    "statement_2": ["b"],
                    "response": [0],
                }
            ),
            format="comparison_long",
        ),
        model=fc.GTUM(block_effect=True),
        response_format=None,
        scale=fc.CategoryScale((0, 1, 2)),
    )
    with pytest.warns(UserWarning, match=r"^Statements without observed comparisons: \['c'\]"):
        return fc.Model(fc.PreparedData.from_inputs(source))


def gtum_fixed_point(model):
    return labelled_point(
        model,
        {
            "population_mean": [[0.0, 0.0]],
            "covariance": np.eye(2),
            "loading": [1.0, 1.0, 1.0],
            "location": [1.0, 1.0, 1.0],
            "threshold": [-0.5, 0.5] * 3,
            "block_effect_scale": [0.4],
        },
    )


def pair_responses(person):
    return fc.ResponseTable(
        pd.DataFrame({"person_id": [person], "block_id": ["pair"], "response": [[1, 2]]}),
        format="block_long",
    )


def attach_prior_draws(model, native, seed):
    # Native draws exercise labelled handoff without running calibration MCMC.
    graph = model.build()
    native = [native] if isinstance(native, str) else native
    names = [*native, "loading", "theta"]
    sampled = pm.sample_prior_predictive(draws=20, var_names=names, model=graph, random_seed=seed)[
        "prior"
    ].to_dataset()
    posterior = model.prepared.annotate_coordinates(sampled)
    model.attach_samples(xr.DataTree.from_dict({"posterior": posterior}), assume_same_batch=True)
