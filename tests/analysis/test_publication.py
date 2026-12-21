"""Validation, attachment and atomic publication of complete result trees."""

import numpy as np
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_inputs, mixed_model, pair_input, ranking_input
from tests.factories.samples import labelled_point, ranking_samples, theta_samples, workflow_point


@pytest.mark.parametrize(
    "problem",
    [
        "person",
        "type",
        "float",
        "dimension",
        "sample_stats",
        "duplicate_unindexed_sample_label",
        "empty",
        "parameter_identity",
        "legacy_name",
        "missing_parameter",
        "parameter_as_coordinate",
    ],
)
def test_attachment_rejects_mismatches_atomically(problem):
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    idata = ranking_samples(model)
    if problem == "person":
        idata["posterior"] = idata["posterior"].to_dataset().sel(person=[102, 101])
    elif problem == "type":
        idata["posterior"] = idata["posterior"].to_dataset().assign_coords(person=["101", "102"])
    elif problem == "float":
        idata["posterior"] = idata["posterior"].to_dataset().assign_coords(person=[101.0, 102.0])
    elif problem == "dimension":
        posterior = idata["posterior"].to_dataset()
        posterior["theta"] = posterior.theta.transpose("chain", "draw", "trait", "person")
        idata["posterior"] = posterior
    elif problem == "sample_stats":
        idata["sample_stats"] = (
            idata["sample_stats"].to_dataset().assign_coords(draw=np.arange(6) + 1)
        )
    elif problem == "duplicate_unindexed_sample_label":
        for group in ("posterior", "sample_stats"):
            idata[group] = (
                idata[group].to_dataset().assign_coords(chain=[0.5, 0.5]).drop_indexes("chain")
            )
    elif problem == "empty":
        idata["posterior"] = idata["posterior"].to_dataset().isel(draw=[])
    elif problem == "parameter_identity":
        idata["posterior"] = (
            idata["posterior"].to_dataset().drop_vars("loading_parameter_set_index")
        )
    elif problem == "legacy_name":
        idata["posterior"] = (
            idata["posterior"].to_dataset().rename({"loading": "o0::loading_magnitude"})
        )
    elif problem == "missing_parameter":
        idata["posterior"] = idata["posterior"].to_dataset().drop_vars("loading")
    else:
        idata["posterior"] = idata["posterior"].to_dataset().set_coords("loading")
    with pytest.raises(ValueError):
        model.attach_samples(idata)
    assert "posterior" not in model.idata


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("theta", np.nan),
        ("theta", np.inf),
        ("theta", -np.inf),
        ("loading", np.inf),
        ("retained_raw", np.nan),
    ],
)
def test_attachment_rejects_nonfinite_draws_and_allows_retry(variable, value):
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    valid = ranking_samples(model)
    valid["posterior"]["retained_raw"] = xr.zeros_like(valid["posterior"]["theta"])
    invalid = valid.copy(deep=True)
    draws = invalid["posterior"][variable].values.copy()
    index = (0, 0, 1) if variable == "loading" else (0, 0, 0, 0)
    draws[index] = value
    invalid["posterior"][variable] = invalid["posterior"][variable].copy(data=draws)
    before, graph, prepared = model.idata, model.build(), model.prepared

    with pytest.raises(ValueError, match=rf"{variable}: .*finite"):
        model.attach_samples(invalid)

    assert model.idata is before and "posterior" not in model.idata
    assert model.prepared is prepared and model.build() is graph
    model.attach_samples(valid)
    xr.testing.assert_identical(model.idata.posterior, valid.posterior)
    xr.testing.assert_identical(model.idata.sample_stats, valid.sample_stats)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("residual_variance", [0.5, 0.6, -10.0], "positive"),
        ("covariance", [[1.0, 0.3], [0.0, 1.0]], "symmetric"),
        ("covariance", [[1.0, 1.2], [1.2, 1.0]], "positive definite"),
    ],
)
def test_attachment_validates_prepared_support_in_each_state(name, value, message):
    model = fc.Model(ranking_input())
    valid = ranking_samples(model)
    invalid = valid.copy(deep=True)
    # Keep the other states valid so validation cannot pass by checking a mean.
    invalid.posterior[name].values[1, 4] = value
    before = model.idata

    with pytest.raises(ValueError, match=message):
        model.attach_samples(invalid)

    assert model.idata is before
    model.attach_samples(valid)
    likelihood = fc.log_likelihood(model, store=False, progressbar=False)
    assert np.isfinite(likelihood).all()


def test_attachment_checks_linked_asymptotes_within_each_draw():
    model = fc.Model(fc.load_example("single_binary", model=fc.DichotomousIRT(kind="4PL")).data)
    shape = model.prepared.parameters.layouts["lower_asymptote"].shape
    point = labelled_point(
        model, {"lower_asymptote": np.full(shape, 0.1), "upper_asymptote": np.full(shape, 0.3)}
    )
    posterior = point.expand_dims(chain=[2], draw=[3, 9]).copy(deep=True)
    posterior.upper_asymptote.values[0, 1] = 0.9
    posterior = model.prepared.annotate_coordinates(posterior)
    valid = xr.DataTree.from_dict({"posterior": posterior})
    invalid = valid.copy(deep=True)
    invalid.posterior.lower_asymptote.values[0, 0] = 0.4

    with pytest.raises(ValueError, match="lower asymptotes must be below upper"):
        model.attach_samples(invalid)

    model.attach_samples(valid)
    xr.testing.assert_identical(model.idata.posterior, valid.posterior)


def test_native_sampler_output_does_not_become_preparation(monkeypatch):
    import pymc as pm

    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    supplied = ranking_samples(model)
    supplied["constant_data"] = xr.Dataset({"backend_data": 1})
    monkeypatch.setattr(pm, "sample", lambda **kwargs: supplied)
    result = model.fit(draws=6, tune=0, chains=2, progressbar=False)
    assert "constant_data" not in result
    assert "posterior" in result and "sample_stats" in result
    assert result.attrs["scoring_batch_identity"] == model.prepared.scoring_batch_identity
    assert len(model.prepared.cohort.people) == 2


@pytest.mark.parametrize("backing", ["numpy", "loaded", "lazy"])
def test_attachment_detaches_writable_samples(tmp_path, backing):
    reference = fc.Model(ranking_input())
    first, second = fc.Model(reference.prepared), fc.Model(reference.prepared)
    source = ranking_samples(reference).copy(deep=True)
    if backing != "numpy":
        path = tmp_path / "detached.nc"
        source.to_netcdf(path, engine="h5netcdf")
        source = xr.open_datatree(path, engine="h5netcdf")
        if backing == "loaded":
            source.load()
    try:
        first.attach_samples(source)
        second.attach_samples(source)
        identity = "loading_trait_index"
        assert np.shares_memory(
            second.idata.posterior[identity].values,
            reference.prepared.output_coords[identity].values,
        )
        assert not second.idata.posterior[identity].values.flags.writeable
        run = second.idata.attrs["posterior_run_id"]
        source.load()
        before = second.idata.copy(deep=True)
        source.posterior.theta.values[...] = 4.2
        source.sample_stats.diverging.values[...] = True
        assert first.idata.posterior.theta.values[0, 0, 0, 0] == 0.1
        assert not first.idata.sample_stats.diverging.values.any()
        first.idata.load()
        first.idata.posterior.theta.values[...] = -5.2
        first.idata.sample_stats.diverging.values[...] = True
        xr.testing.assert_identical(second.idata, before)
        assert second.idata.attrs["posterior_run_id"] == run
    finally:
        source.close()


@pytest.mark.parametrize("name", ["theta", "covariance", "population_mean"])
def test_attachment_rejects_multiaxis_parameters_as_coordinates(name):
    model = fc.Model(ranking_input())
    tree = ranking_samples(model)
    before = model.idata
    dataset = tree.posterior.to_dataset().copy(deep=True)
    dataset[name].values.flat[0] = np.nan
    tree["posterior"] = dataset.set_coords(name)
    with pytest.raises(ValueError, match="data variables"):
        model.attach_samples(tree)
    assert model.idata is before


def test_calibration_evidence_cannot_change_ordinary_model_mode():
    model = fc.Model(ranking_input())
    incoming = ranking_samples(model)
    incoming["calibration_evidence"] = xr.Dataset(
        {"people": ("evidence_person", ["a" * 64]), "batches": ("evidence_batch", ["b" * 64])},
        attrs={"incoming_approximation_id": "c" * 32},
    )
    for assume in (False, True):
        with pytest.raises(ValueError, match="posterior calibration"):
            model.attach_samples(incoming, assume_same_batch=assume)
        assert "posterior" not in model.idata
        assert not model_runtime(model).posterior_calibrated


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("offset", [-8, -2, 2, 8])
@pytest.mark.parametrize("point_scoring", [False, True], ids=["structural", "point"])
def test_attachment_accepts_native_precision_roundoff_without_repair(
    precision, offset, point_scoring
):
    from dataclasses import replace

    import jax
    import pandas as pd
    import pytensor

    source = replace(
        pair_input(),
        design=pd.DataFrame(
            dict(
                block_id=["pair", "pair"],
                position=[1, 2],
                statement_id=["a", "b"],
                trait=["A", "B"],
                keying=[1, 1],
                fix_loading=[0.7, 1.1],
            )
        ),
    )
    with pytensor.config.change_flags(floatX=precision):
        if point_scoring:
            reference = mixed_model()
            responses = {
                channel: data.responses
                for channel, data in zip(("fc", "items"), mixed_inputs(), strict=True)
            }
            point = workflow_point(reference).drop_dims("person").astype(precision)
            model = fc.score_model(reference, responses, parameters=point)
            node = model.build()["item_intercept"]
            message = "item_intercept: sample values conflict with fixed calibration values"
        else:
            model = fc.Model(fc.PreparedData.from_inputs(source))
            node = model.build()["loading"]
            message = "loading: sample values conflict with fixed entries"
        assert node.dtype == precision
        values = node.eval().copy()
        (entry_dim,) = model.build().named_vars_to_dims[node.name]
    posterior = xr.Dataset(
        {node.name: (("chain", "draw", entry_dim), values[None, None])},
        coords={"chain": [0], "draw": [0], entry_dim: model.prepared.coords[entry_dim]},
    )
    posterior = model.prepared.annotate_coordinates(posterior)
    epsilon = np.finfo(values.dtype).eps
    posterior[node.name].values += offset * epsilon
    before = posterior.copy(deep=True)
    model.attach_samples(xr.DataTree.from_dict({"posterior": posterior}))
    xr.testing.assert_equal(model.idata["posterior"].to_dataset(), posterior)
    xr.testing.assert_identical(posterior, before)
    invalid = posterior.copy(deep=True)
    invalid[node.name].values += np.copysign(16 * epsilon, offset)
    fresh = fc.Model(model.prepared)
    with jax.enable_x64(False), pytest.raises(ValueError, match=message):
        fresh.attach_samples(xr.DataTree.from_dict({"posterior": invalid}))
    assert "posterior" not in fresh.idata
    wrong_labels = posterior.assign_coords({entry_dim: posterior[entry_dim] + 100})
    with pytest.raises(ValueError, match=f"{entry_dim}: sample coordinates differ"):
        fresh.attach_samples(xr.DataTree.from_dict({"posterior": wrong_labels}))
    assert "posterior" not in fresh.idata


@pytest.mark.parametrize("common", [1.2, -0.7])
def test_attached_one_pl_samples_preserve_shared_identity_without_changing_prior_support(
    common, monkeypatch, graph_builds
):
    import pandas as pd

    source = fc.ItemInput(
        {"traits": {"A": ["x", "y"]}},
        fc.ResponseTable(
            pd.DataFrame(dict(person_id=[1, 1], item_id=["x", "y"], response=[0, 1])),
            format="item_long",
        ),
        model=fc.DichotomousIRT(kind="1PL", priors={"loading_magnitude": pm.Normal.dist()}),
    )
    with pytest.warns(fc.IdentificationWarning, match="orientation"):
        prepared = fc.PreparedData.from_inputs(source)
    model = fc.Model(prepared)
    values = {
        "loading": [common],
        "item_intercept": [0.2, -0.3],
        "lower_asymptote": [0.0, 0.0],
        "upper_asymptote": [1.0, 1.0],
        "population_mean": [[0.0]],
        "covariance": [[1.0]],
    }
    point = xr.Dataset(
        {
            layout.kind: xr.DataArray(
                values[layout.kind],
                dims=layout.dims,
                coords={dim: prepared.coords[dim] for dim in layout.dims},
            )
            for layout in prepared.parameters.layouts.values()
            if layout.kind in values
        }
    )
    point["theta"] = xr.DataArray(
        [[0.4]],
        dims=("person", "trait"),
        coords={dim: prepared.coords[dim] for dim in ("person", "trait")},
    )
    posterior = point.expand_dims(chain=[0], draw=[0, 1])
    posterior = model.prepared.annotate_coordinates(posterior)
    conflict = posterior.reindex(loading_id=[0, 1], fill_value=common)
    conflict["loading"][..., 1] += 0.2
    with pytest.raises(ValueError, match="coordinate"):
        model.attach_samples(xr.DataTree.from_dict({"posterior": conflict}))
    assert "posterior" not in model.idata and not graph_builds.called
    supplied = xr.DataTree.from_dict({"posterior": posterior})
    supplied.attrs.update(inference_method="supplied", test_provenance="final arrays; no inference")
    with monkeypatch.context() as patch:
        annotate = type(prepared).annotate_coordinates
        checks = []

        def count_annotation(self, dataset, **kwargs):
            checks.append(kwargs)
            return annotate(self, dataset, **kwargs)

        patch.setattr(type(prepared), "annotate_coordinates", count_annotation)
        model.attach_samples(supplied)
    assert checks == [{"positions": {}, "require": True}]
    xr.testing.assert_equal(model.idata["posterior"].to_dataset(), posterior)
    assert not graph_builds.called
    before = model.idata.copy(deep=True)
    point = fc.parameter_point(model)
    assert point.loading.item() == common
    np.testing.assert_array_equal(point.item_intercept, values["item_intercept"])
    answers = fc.ResponseTable(
        pd.DataFrame(dict(person_id=[9, 9], item_id=["x", "y"], response=[0, 1])),
        format="item_long",
    )
    scored = fc.score_model(model, answers)
    assert scored.prepared.coords["person"].tolist() == [9]
    assert scored.idata["fixed_parameters"]["loading"].item() == common
    assert {rv.name for rv in scored.build().free_RVs} == {"theta"}
    np.testing.assert_array_equal(scored.build()["loading"].eval(), [common])

    generated = fc.simulate(model, source="fixed", parameters=point, random_seed=17)
    sampled = fc.simulate(model, source="posterior", draw=(0, 1), random_seed=17)
    assert generated.idata["parameters/generation"]["loading"].item() == common
    xr.testing.assert_equal(generated.prepared.observed_data, sampled.prepared.observed_data)
    explicit = fc.information(model, parameters=point, store=False, progressbar=False)
    implicit = fc.information(model, store=False, progressbar=False)
    eta = common * 0.4 - np.asarray(values["item_intercept"])
    probability = 1 / (1 + np.exp(-eta))
    np.testing.assert_allclose(
        explicit.item_information.values[0, :, 0, 0],
        common**2 * probability * (1 - probability),
        atol=1e-12,
    )
    xr.testing.assert_equal(explicit.test_information, implicit.test_information)
    xr.testing.assert_identical(model.idata, before)


def test_output_publication_checks_the_complete_tree_before_replacing_results():
    model = mixed_model()
    model.idata["information"] = xr.Dataset({"old": 1})
    model.idata["information/stale/detail"] = xr.Dataset({"old_detail": 2})
    model.idata["report"] = xr.Dataset(coords={"entry": ["a"]}, attrs={"source": "retained"})
    model.idata["report/detail"] = xr.Dataset({"report_score": ("entry", [3.0])})
    previous = model.idata
    before = previous.copy(deep=True)
    parent = xr.Dataset({"score": ("entry", [1.0])}, coords={"entry": ["a"]})
    child = xr.Dataset({"point": ("entry", [2.0])}, coords={"entry": ["b"]})
    with pytest.raises(ValueError):
        model_runtime(model).publish_outputs(
            {"information": parent, "information/parameters": child},
            remove=("information",),
        )
    assert model.idata is previous
    xr.testing.assert_identical(previous, before)

    detail = xr.Dataset({"point": ("entry", [2.0])})
    model_runtime(model).publish_outputs(
        {"information/parameters": detail, "information": parent}, remove=("information",)
    )
    assert model.idata is not previous
    xr.testing.assert_identical(previous, before)
    xr.testing.assert_equal(model.idata["information"].to_dataset(), parent)
    assert set(model.idata["information"].children) == {"parameters"}
    xr.testing.assert_equal(
        model.idata["information/parameters"].to_dataset(),
        detail.assign_coords(entry=["a"]),
    )
    xr.testing.assert_identical(model.idata["report"], before["report"])
    assert "entry" not in model.idata["report/detail"].to_dataset(inherit=False).coords
    for name in model.prepared.result_metadata:
        xr.testing.assert_identical(model.idata[name].to_dataset(), before[name].to_dataset())


def test_refit_replaces_optional_groups_and_rejects_late_coordinate_failures(monkeypatch):
    model = mixed_model()
    metadata_groups = set(model.idata.children)
    posterior = workflow_point(model).expand_dims(chain=[0], draw=[0, 1])
    model.idata["prior"] = xr.Dataset({"retained": 1.0})
    native = xr.DataTree.from_dict(
        {
            "posterior": posterior,
            "sample_stats": xr.Dataset({"old": 1.0}),
            "warmup_posterior": posterior,
            "log_prior": posterior[["theta"]],
            "warmup_log_prior": posterior[["theta"]],
            "warmup_log_likelihood": xr.Dataset({"old": 1.0}),
            "warmup_sample_stats": xr.Dataset({"old": 1.0}),
        }
    )
    monkeypatch.setattr(pm, "sample", lambda **kwargs: native)
    first = model.fit()
    assert {"log_prior", "warmup_log_prior", "warmup_log_likelihood"} <= first.children.keys()
    assert "warmup_posterior" in first
    first_run = first.attrs["posterior_run_id"]

    native = xr.DataTree.from_dict({"posterior": posterior.assign_coords(draw=[4, 7])})
    second = model.fit(overwrite=True)
    assert set(second.children) == {"posterior", "prior"} | metadata_groups
    assert "warmup_posterior" in first
    assert second.attrs["posterior_run_id"] != first_run
    before = second.copy(deep=True)

    native = xr.DataTree.from_dict({"posterior": posterior.assign_coords(person=[99, 98])})
    with pytest.raises(ValueError, match="coordinate"):
        model.fit(overwrite=True)
    assert model.idata is second
    xr.testing.assert_identical(second, before)


def test_fit_requires_native_tree_output():
    with pytest.raises(ValueError, match="InferenceData"):
        mixed_model().fit(return_inferencedata=False)


@pytest.mark.parametrize(
    "damage", ["missing", "empty", "chain", "draw", "duplicate", "unlabelled", "reversed"]
)
def test_fit_requires_a_valid_posterior_before_overwrite(monkeypatch, damage):
    model = mixed_model()
    native = theta_samples(model)
    monkeypatch.setattr(pm, "sample", lambda **kw: native)
    previous = model.fit(var_names=["theta"])
    assert set(previous.posterior.data_vars) == {"theta"}
    before = previous.copy(deep=True)
    dataset = native.posterior.to_dataset()
    if damage == "missing":
        native = xr.DataTree()
    else:
        if damage == "empty":
            dataset = dataset.drop_vars("theta")
        elif damage in ("chain", "draw"):
            dataset = dataset.isel({damage: []})
        elif damage == "duplicate":
            dataset = dataset.assign_coords(draw=[3, 3])
        elif damage == "unlabelled":
            dataset = dataset.drop_vars("chain")
        else:
            dataset["theta"] = dataset.theta.transpose("chain", "draw", "trait", "person")
        native = xr.DataTree.from_dict({"posterior": dataset})
    with pytest.raises(ValueError, match="posterior|sample dimensions"):
        model.fit(overwrite=True)
    assert model.idata is previous
    xr.testing.assert_identical(previous, before)


def test_fit_protects_canonical_dimensions(monkeypatch):
    model = mixed_model()
    dims = {"theta": ["trait", "person"], "loading": ["person"], "custom": ["extra"]}

    def sample(*, model, idata_kwargs, **kwargs):
        effective = {**model.named_vars_to_dims, **idata_kwargs["dims"]}
        assert tuple(effective["theta"]) == ("person", "trait")
        assert tuple(effective["loading"]) == ("loading_id",)
        assert effective["custom"] == ["extra"]
        return partial

    partial = theta_samples(model)
    monkeypatch.setattr(pm, "sample", sample)
    model.fit(var_names=["theta"], idata_kwargs={"dims": dims})
    assert dims["theta"] == ["trait", "person"]


@pytest.mark.parametrize("fixed_analysis", [False, True])
def test_attachment_rejects_conflicting_fixed_entries_atomically(
    supplied_model, fixed_analysis, graph_builds
):
    point = fc.parameter_point(supplied_model)
    model = fc.Model(
        fc.PreparedData.from_inputs(
            mixed_inputs(), **({"fixed_parameters": point} if fixed_analysis else {})
        )
    )
    before = model.idata.copy(deep=True)
    posterior = supplied_model.idata["posterior"].to_dataset().copy(deep=True)
    # Identified statement references remain fixed in ordinary and conditioned analyses.
    posterior["statement_intercept"][..., 0] = 4.0
    with pytest.raises(ValueError, match="fixed|conflict"):
        model.attach_samples(xr.DataTree.from_dict({"posterior": posterior}))
    xr.testing.assert_identical(model.idata, before)
    assert not graph_builds.called


def test_attachment_checks_full_calibration_conditions_as_well_as_structural_entries(
    supplied_model, graph_builds
):
    point = fc.parameter_point(supplied_model)
    model = fc.Model(fc.PreparedData.from_inputs(mixed_inputs(), fixed_parameters=point))
    posterior = point.expand_dims(chain=[0], draw=[0, 1])
    conflict = posterior.copy(deep=True)
    conflict["loading"][..., 1] += 0.2
    with pytest.raises(ValueError, match="conflict with fixed calibration values"):
        model.attach_samples(xr.DataTree.from_dict({"posterior": conflict}))
    assert "posterior" not in model.idata
    model.attach_samples(xr.DataTree.from_dict({"posterior": posterior}))
    xr.testing.assert_equal(model.idata["posterior"].to_dataset(), posterior)
    assert not graph_builds.called
