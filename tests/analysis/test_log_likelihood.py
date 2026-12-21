"""Marginal event densities, observation pooling and likelihood cache validity."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_model, pair_input
from tests.factories.samples import supplied_posterior


def test_log_likelihood_matches_direct_native_event_logp(supplied_model):
    model = supplied_model
    actual = fc.log_likelihood(model, progressbar=False)
    assert actual.dims == ("chain", "draw", "obs")
    assert actual.attrs["observation_unit"] == "prepared actual events"
    np.testing.assert_array_equal(actual.obs, model.prepared.coords["obs"])
    for name, value in model.prepared.output_coords.items():
        if name.startswith("obs_"):
            assert name in actual.coords
            np.testing.assert_array_equal(actual[name], value)
    assert actual.obs_person_id.values.tolist() == [1, 2, 1, 1, 1, 2, 1]
    assert actual.obs_unit_index.values.tolist() == [0, 0, 1, 2, 3, 3, 4]
    assert actual.obs_block_index.values.tolist() == [0, 0, 1, 2, -1, -1, -1]
    assert actual.obs_item_index.values.tolist() == [-1, -1, -1, -1, 0, 0, 1]
    assert actual.obs_response_format.values.tolist() == [
        "rank",
        "rank",
        "pick",
        "mole",
        "",
        "",
        "",
    ]
    assert_allclose(actual.isel(draw=0), actual.isel(draw=1))
    predictions = fc.posterior_predictive(model, store=False, random_seed=1, progressbar=False)
    expected, positions = [], []
    for response in model_runtime(model).bindings.responses:
        b = response.batch
        probs = predictions["response_probabilities"][f"{b.name}_p"].values
        expected.append(
            np.log(
                np.take_along_axis(
                    probs, np.broadcast_to(b.y, probs.shape[:-1])[..., None], axis=-1
                )[..., 0]
            )
        )
        positions.extend(range(b.obs_slice.start, b.obs_slice.stop))
    assert_allclose(
        actual, np.concatenate(expected, axis=-1)[..., np.argsort(positions)], atol=1e-12
    )
    assert fc.log_likelihood(model, store=False, progressbar=False).identical(actual)


@pytest.mark.parametrize(
    "family,link", [("TIRT", "beta_probit"), ("TIRT", "beta_logit"), ("GTUM", "beta_logit")]
)
def test_pooled_likelihood_keeps_joint_comparison_and_beta_units_without_augmentation(family, link):
    from itertools import combinations

    import pandas as pd
    import pymc as pm
    from scipy.stats import beta

    groups = {"joint": [11, 12, 13], "comparison": [21, 22, 23], "continuous": [31, 32]}
    design = pd.DataFrame(
        [
            (block, position, statement, ("A", "B", "C")[position - 1], 1)
            for block, statements in groups.items()
            for position, statement in enumerate(statements, 1)
        ],
        columns=["block_id", "position", "statement_id", "trait", "location_side"],
    )
    design["keying"] = 1
    answers = pd.DataFrame(
        [
            (101, block, first, second, 0.4 if block == "continuous" else 1)
            for block, statements in groups.items()
            for first, second in combinations(statements, 2)
        ],
        columns=["person_id", "block_id", "statement_1", "statement_2", "response"],
        dtype=object,
    )
    options = {"link": link, "priors": {"response_precision": pm.Gamma.dist(alpha=3, beta=1)}}
    if family == "TIRT":
        options["loading_anchors"] = {31: 1.0, 32: 1.1}
    source = fc.FCInput(
        design,
        fc.ResponseTable(answers, format="comparison_long"),
        blocks={
            "joint": {"model": fc.TIRTRank(), "response_format": "rank"},
            "comparison": {"model": fc.TIRT(), "response_format": None},
            "continuous": {
                "model": getattr(fc, family)(**options),
                "response_format": None,
                "scale": fc.UnitIntervalScale(),
            },
        },
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    # Native prior values serve only as explicitly supplied final-array test inputs.
    point = (
        fc.prior_predictive(model, draws=1, random_seed=79, store=False)["prior"]
        .to_dataset()
        .isel(chain=0, draw=0, drop=True)
    )
    supplied_posterior(model, point, inference_method="mcmc")
    predictions = fc.posterior_predictive(model, random_seed=80, progressbar=False)
    actual = fc.log_likelihood(model, progressbar=False)
    assert actual.sizes["obs"] == 5
    assert actual.obs_unit_index.values.tolist() == [0, 1, 1, 1, 2]
    assert actual.obs_block_index.values.tolist() == [0, 1, 1, 1, 2]
    assert actual.obs_item_index.values.tolist() == [-1] * 5
    assert actual.obs_pair_index.values[0] == -1
    assert (actual.obs_pair_index.values[1:] >= 0).all()
    for name, value in model.prepared.output_coords.items():
        if name.startswith("obs_"):
            np.testing.assert_array_equal(actual[name], value)
    design = predictions["design"]
    np.testing.assert_array_equal(design.obs, actual.obs)
    np.testing.assert_array_equal(design.obs_unit, actual.obs_unit_index)
    np.testing.assert_array_equal(design.obs_batch, actual.obs_batch_index)
    assert any(response.augmentation for response in model_runtime(model).bindings.responses)
    for response in model_runtime(model).bindings.responses:
        batch = response.batch
        if batch.likelihood_kind == "beta":
            expected = beta.logpdf(
                batch.y,
                predictions["response_parameters"][f"{batch.name}_alpha"],
                predictions["response_parameters"][f"{batch.name}_beta"],
            )
        else:
            probability = predictions["response_probabilities"][f"{batch.name}_p"].values
            expected = np.log(
                np.take_along_axis(
                    probability,
                    np.broadcast_to(batch.y, probability.shape[:-1])[..., None],
                    axis=-1,
                )[..., 0]
            )
        assert_allclose(actual.isel(obs=batch.obs_slice), expected, atol=2e-10, rtol=2e-10)
        np.testing.assert_array_equal(predictions["observed_data"][batch.response_name], batch.y)
    for block, dtype in (("joint", "i"), ("comparison", "i"), ("continuous", "f")):
        view = fc.predictive_view(predictions, block=block)
        values = view["observed_data"]["response"]
        assert values.dtype.kind == dtype
        xr.testing.assert_equal(values.obs, view["posterior_predictive"].obs)


def test_native_partial_likelihood_retains_true_obs_labels_and_reuses_cached_batch(
    monkeypatch,
):
    import pandas as pd
    import pymc as pm

    forced_choice = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 1.1}))
    items = fc.ItemInput(
        {"traits": {"A": ["item"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": ["p"], "item_id": ["item"], "response": [1]}),
            format="item_long",
        ),
    )
    model = fc.Model(fc.PreparedData.from_inputs((forced_choice, items)))
    point = (
        fc.prior_predictive(model, draws=1, random_seed=53, store=False)["prior"]
        .to_dataset()
        .isel(chain=0, draw=0, drop=True)
    )
    supplied_posterior(model, point, inference_method="mcmc")
    (ordinary,) = [
        response
        for response in model_runtime(model).bindings.responses
        if not response.augmentation
    ]
    (rank,) = [
        response for response in model_runtime(model).bindings.responses if response.augmentation
    ]
    assert rank.augmentation[1] in model.build().observed_RVs
    batch = ordinary.batch
    posterior = model.idata["posterior"].to_dataset()

    def sample(**kwargs):
        assert kwargs["idata_kwargs"]["log_likelihood"] is False
        return xr.DataTree.from_dict({"posterior": posterior})

    monkeypatch.setattr(pm, "sample", sample)
    model.fit(draws=2, overwrite=True, progressbar=False, idata_kwargs={"log_likelihood": True})
    partial = model.idata["log_likelihood"]["response"]
    assert rank.batch.log_likelihood_name not in model_runtime(model).bindings.evaluation().model
    assert partial.sizes["obs"] == 1 and not partial.attrs["complete_observations"]
    np.testing.assert_array_equal(partial.obs_unit_index, [1])
    np.testing.assert_array_equal(partial.obs_block_index, [-1])
    np.testing.assert_array_equal(partial.obs_item_index, [0])
    from pyfcirt.analysis import prediction

    evaluate = prediction.response_log_densities

    def rank_only(bindings, posterior, batches, *, progressbar):
        assert len(batches) == 1 and batches[0] is rank.batch
        return evaluate(bindings, posterior, batches, progressbar=progressbar)

    monkeypatch.setattr(prediction, "response_log_densities", rank_only)
    full = fc.log_likelihood(model, store=False, progressbar=False)
    assert full.attrs["complete_observations"]
    assert rank.batch.log_likelihood_name in model_runtime(model).bindings.evaluation().model
    xr.testing.assert_allclose(partial, full.isel(obs=batch.obs_slice))
    assert model.idata["log_likelihood"]["response"].identical(partial)
    stored = fc.log_likelihood(model, store=True, progressbar=False)
    xr.testing.assert_identical(stored, full)
    xr.testing.assert_identical(stored, model.idata["log_likelihood"]["response"])
    xr.testing.assert_identical(fc.log_likelihood(model, store=False, progressbar=False), stored)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("conflict", "obs_person_index.*conflicts"),
        ("missing_origin", "Missing prepared.*obs_person_index"),
        ("duplicate", "obs"),
        ("unknown", "obs"),
        ("float", "string or integer"),
        ("unlabelled", "obs"),
        ("transposed", "chain.*draw.*obs"),
    ],
)
def test_complete_likelihood_cache_requires_prepared_observation_identities(
    supplied_model, damage, message
):
    model = supplied_model
    cache = _complete_likelihood_cache(model)
    if damage == "conflict":
        cache = cache.assign_coords(obs_person_index=cache.obs_person_index + 1)
    elif damage == "missing_origin":
        cache = cache.drop_vars("obs_person_index")
    elif damage == "duplicate":
        cache = cache.isel(obs=[0] * cache.sizes["obs"])
    elif damage == "unknown":
        cache = cache.assign_coords(obs=[f"unknown-{i}" for i in range(cache.sizes["obs"])])
    elif damage == "float":
        cache = cache.assign_coords(obs=np.arange(cache.sizes["obs"], dtype=float))
    elif damage == "unlabelled":
        cache = cache.drop_vars("obs")
    else:
        cache = cache.transpose("obs", "chain", "draw")
    model.idata["log_likelihood"] = cache
    before = model.idata.copy(deep=True)
    with pytest.raises(ValueError, match=message):
        model.log_likelihood(progressbar=False)
    xr.testing.assert_identical(model.idata, before)


def _complete_likelihood_cache(model):
    posterior = model.idata["posterior"]
    coords = {"chain": posterior.chain, "draw": posterior.draw, "obs": model.prepared.coords["obs"]}
    response = xr.DataArray(
        np.zeros(tuple(map(len, coords.values()))),
        dims=tuple(coords),
        coords=coords,
        attrs={"complete_observations": 1},
    )
    return model.prepared.annotate_coordinates(response.to_dataset(name="response")).assign_attrs(
        posterior_run_id=model.idata.attrs["posterior_run_id"]
    )


def test_complete_likelihood_cache_cannot_supply_actual_responses(supplied_model):
    from pyfcirt.data.generation import prepare_generation

    schedule = fc.generation_schedule(supplied_model, person_ids=[1, 2])
    model = fc.Model(prepare_generation(supplied_model.prepared, schedule))
    model.attach_samples(
        xr.DataTree.from_dict({"posterior": supplied_model.idata["posterior"].to_dataset()})
    )
    model.idata["log_likelihood"] = _complete_likelihood_cache(model)
    with pytest.raises(ValueError, match="actual observed responses"):
        model.log_likelihood(store=False, progressbar=False)


@pytest.mark.parametrize("complete_cache", [False, True])
def test_log_likelihood_reuses_shuffled_complete_batches(
    supplied_model, monkeypatch, complete_cache
):
    from pyfcirt.analysis import prediction

    model = supplied_model
    expected = fc.log_likelihood(model, store=False, progressbar=False)
    positions = np.arange(expected.sizes["obs"])[::-1]
    incomplete = next(
        batch
        for batch in model.prepared.batches
        if batch.obs_slice.stop - batch.obs_slice.start > 1
    )
    if not complete_cache:
        positions = positions[positions != incomplete.obs_slice.stop - 1]
    partial = expected.isel(obs=positions).copy(deep=True)
    if not complete_cache:
        # A row from an incomplete batch must be replaced together with that batch.
        partial.loc[{"obs": expected.obs.values[incomplete.obs_slice.start]}] = -100
    partial.attrs["complete_observations"] = 0
    model.idata["log_likelihood"] = partial.to_dataset().assign_attrs(
        posterior_run_id=model.idata.attrs["posterior_run_id"]
    )
    evaluate = prediction.response_log_densities
    requested = []

    def record(bindings, posterior, batches, *, progressbar):
        requested.extend(batches)
        return evaluate(bindings, posterior, batches, progressbar=progressbar)

    monkeypatch.setattr(prediction, "response_log_densities", record)
    result = fc.log_likelihood(model, store=False, progressbar=False)
    xr.testing.assert_identical(result, expected)
    assert len(requested) == (0 if complete_cache else 1)
    if requested:
        assert requested[0] is incomplete
    xr.testing.assert_identical(model.idata["log_likelihood"].response, partial)


@pytest.mark.parametrize("run", [None, "stale", "current", "missing_response"])
def test_log_likelihood_requires_matching_posterior_run(supplied_model, run):
    model = supplied_model
    expected = fc.log_likelihood(model, progressbar=False)
    assert (
        model.idata["log_likelihood"].attrs["posterior_run_id"]
        == model.idata.attrs["posterior_run_id"]
    )
    cached = model.idata["log_likelihood"].to_dataset().copy(deep=True)
    cached.response.values[...] = -100
    if run is None:
        del cached.attrs["posterior_run_id"]
    elif run == "stale":
        cached.attrs["posterior_run_id"] = run
    elif run == "missing_response":
        cached = cached.drop_vars("response")
    model.idata["log_likelihood"] = cached

    actual = fc.log_likelihood(model, store=False, progressbar=False)
    if run == "current":
        np.testing.assert_array_equal(actual.values, -100)
    else:
        xr.testing.assert_identical(actual, expected)


def test_attached_draws_keep_their_likelihood_cache_when_the_source_changes(
    supplied_model, monkeypatch
):
    model = fc.Model(supplied_model.prepared)
    source = supplied_model.idata.copy(deep=True)
    model.attach_samples(source)
    expected = model.log_likelihood(progressbar=False)
    theta = model.idata.posterior.theta.copy(deep=True)
    source.posterior.theta.values[:] += 10
    xr.testing.assert_identical(model.idata.posterior.theta, theta)
    monkeypatch.setattr(
        "pyfcirt.analysis.prediction.response_log_densities",
        lambda *a, **kw: pytest.fail("A matching cached likelihood should be reused"),
    )
    xr.testing.assert_identical(model.log_likelihood(progressbar=False), expected)


@pytest.mark.parametrize("include_raw", [False, True])
def test_log_likelihood_uses_final_nodes_with_extra_raw_and_partial_cache(
    supplied_model, include_raw
):
    model = supplied_model
    expected = fc.log_likelihood(model, store=False, progressbar=False)
    if include_raw:
        posterior = model.idata["posterior"].to_dataset()
        for rv in model.build().free_RVs:
            if rv.name not in posterior:
                # Extra sampler fields, including LKJ raw coordinates, are not inputs.
                posterior[rv.name] = (("chain", "draw"), np.ones((1, 2)))
        model.idata["posterior"] = posterior
    model.idata["log_likelihood"] = xr.Dataset(
        {"response": (("chain", "draw", "obs"), np.zeros((1, 2, 1)))}
    )
    result = fc.log_likelihood(model, store=False, progressbar=False)
    assert result.sizes["obs"] == 7 and result.attrs["complete_observations"]
    xr.testing.assert_allclose(result, expected)
    assert model.idata["log_likelihood"].sizes["obs"] == 1


@pytest.mark.parametrize("all_factors", [False, True])
def test_fit_checks_final_likelihood_dependencies_before_sampling(all_factors):
    model = mixed_model()
    before = model.idata
    requested = True if all_factors else [model.prepared.batches[0].response_name]
    with pytest.raises(ValueError, match="Missing required final posterior nodes"):
        model.fit(var_names=["theta"], idata_kwargs={"log_likelihood": requested})
    assert model.idata is before
