"""Calibration evidence, persistence, restoration and scoring continuation."""

from dataclasses import replace

import numpy as np
import pymc as pm
import pytest
import xarray as xr
from pytensor.graph.traversal import ancestors

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_inputs, mixed_model, pair_input
from tests.factories.samples import workflow_point
from tests.factories.scoring import attach_prior_draws, pair_responses


def test_published_fixed_group_cannot_replace_runtime_calibration(monkeypatch, tmp_path):
    import pymc as pm

    from pyfcirt.data import validation

    reference = mixed_model()
    point = workflow_point(reference).drop_dims("person")
    responses = {
        name: data.responses for name, data in zip(("fc", "items"), mixed_inputs(), strict=True)
    }
    scored = fc.score_model(reference, responses, parameters=point)
    saved = scored.idata["fixed_parameters"].to_dataset()
    scored.idata["fixed_parameters"] = saved.assign(item_intercept=saved.item_intercept + 0.6)

    posterior = saved.expand_dims(chain=[0], draw=[0, 1])
    scored.attach_samples(
        xr.DataTree.from_dict({"posterior": posterior, "fixed_parameters": saved})
    )
    xr.testing.assert_identical(
        fc.parameter_point(scored, include_person=False).item_intercept, saved.item_intercept
    )
    np.testing.assert_array_equal(pm.draw(scored.build()["item_intercept"]), saved.item_intercept)

    xr.testing.assert_identical(scored.idata.fixed_parameters.to_dataset(), saved)
    path = tmp_path / "reconciled.nc"
    scored.idata.to_netcdf(path, engine="h5netcdf")
    restored = fc.Model(scored.prepared)
    with xr.open_datatree(path, engine="h5netcdf") as archived:
        restored.attach_samples(archived.load())
    xr.testing.assert_identical(restored.idata.fixed_parameters.to_dataset(), saved)
    xr.testing.assert_identical(
        restored.parameter_point(include_person=False), scored.parameter_point(include_person=False)
    )
    np.testing.assert_array_equal(pm.draw(restored.build()["item_intercept"]), saved.item_intercept)
    scored.idata["fixed_parameters"] = saved.assign(item_intercept=saved.item_intercept + 0.6)
    monkeypatch.setattr(pm, "sample", lambda **kw: xr.DataTree.from_dict({"posterior": posterior}))
    scored.fit(overwrite=True)
    xr.testing.assert_identical(scored.idata.fixed_parameters.to_dataset(), saved)

    def duplicate_validation(*args, **kwargs):
        pytest.fail("The prepared fixed snapshot has already been validated")

    monkeypatch.setattr(validation, "calibration_values", duplicate_validation)
    replayed = fc.score_model(scored, responses)
    xr.testing.assert_identical(replayed.idata["fixed_parameters"].to_dataset(), saved)


def test_tree_only_fixed_reference_is_cleared_only_by_successful_full_prior_fit(monkeypatch):
    model = mixed_model()
    point = workflow_point(model)
    posterior = point.expand_dims(chain=[0], draw=[0, 1])
    sample = xr.DataTree.from_dict({"posterior": model.prepared.annotate_coordinates(posterior)})
    model.attach_samples(sample)
    model.idata["fixed_parameters"] = point.drop_dims("person").assign(
        item_intercept=point.item_intercept + 0.8
    )
    before = model.idata
    xr.testing.assert_allclose(
        model.parameter_point().item_intercept.reset_coords(drop=True), point.item_intercept + 0.8
    )
    monkeypatch.setattr(pm, "sample", lambda **kwargs: xr.DataTree())
    with pytest.raises(ValueError, match="posterior"):
        model.fit(overwrite=True)
    assert model.idata is before and "fixed_parameters" in before
    monkeypatch.setattr(pm, "sample", lambda **kwargs: sample)
    model.fit(overwrite=True)
    assert "fixed_parameters" not in model.idata
    xr.testing.assert_allclose(
        model.parameter_point().item_intercept.reset_coords(drop=True), point.item_intercept
    )


def test_runtime_approximation_reuses_rank_scoring_graph_and_saves_only_evidence(
    tmp_path, monkeypatch
):
    from pyfcirt.data import prepare

    pytest.importorskip("h5netcdf")
    source = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}))
    reference = fc.Model(fc.PreparedData.from_inputs(source))
    graph = reference.build()
    selected = [
        rv.name for rv in graph.free_RVs if rv in set(ancestors([graph["statement_intercept"]]))
    ]
    (intercept,) = selected
    attach_prior_draws(reference, [intercept, "covariance"], seed=61)
    approximation = reference.posterior_approximation(var_names=selected, random_seed=62)
    scored = fc.score_model(
        reference, pair_responses("first"), calibration="posterior", approximation=approximation
    )
    scoring_graph = scored.build()
    response = model_runtime(scored).bindings.responses[0]
    assert scoring_graph.coords["person"] == ("first",)
    contrast, indicator = response.augmentation
    assert indicator in scoring_graph.observed_RVs
    assert contrast in scoring_graph.free_RVs
    roots = set(scoring_graph.free_RVs)
    assert roots == {
        scoring_graph["theta"],
        scoring_graph["calibrated_prior_0_raw"],
        contrast,
    }
    np.testing.assert_allclose(
        scored.idata.fixed_parameters["covariance"],
        reference.idata.posterior["covariance"].mean(("chain", "draw")),
    )
    assert scoring_graph[intercept] not in roots
    assert np.isfinite(scoring_graph.compile_logp()(scoring_graph.initial_point()))
    schedule = fc.generation_schedule(scored, ["simulated"])
    result = fc.simulate(scored, administration=schedule, random_seed=34)
    assert result.prepared.coords["person"].tolist() == ["simulated"]
    attach_prior_draws(scored, [intercept, "statement_intercept"], seed=63)
    assert "posterior_approximation" not in scored.idata
    next_prior = scored.posterior_approximation(random_seed=64)
    assert next_prior.evidence_people == (
        reference.prepared.observed_person_keys | scored.prepared.observed_person_keys
    )
    assert next_prior.evidence_batches == {
        reference.prepared.scoring_batch_identity,
        scored.prepared.scoring_batch_identity,
    }
    before = scored.idata

    def replace_people(*args, **kwargs):
        pytest.fail("Evidence validation must precede rebuilding the person axis")

    with monkeypatch.context() as patch:
        patch.setattr(prepare, "replay_cohort", replace_people)
        for person in ("p", "first"):
            with pytest.raises(ValueError, match="respondents absent"):
                scored.score_model(
                    pair_responses(person), calibration="posterior", approximation=next_prior
                )
        for missing_history in (
            replace(next_prior, evidence_people=approximation.evidence_people),
            replace(next_prior, evidence_batches=approximation.evidence_batches),
        ):
            with pytest.raises(ValueError, match="omits evidence already committed"):
                scored.score_model(
                    pair_responses("second"), calibration="posterior", approximation=missing_history
                )
        unpaired_history = replace(next_prior, evidence_batches=frozenset())
        with pytest.raises(ValueError, match="must track both people and batches"):
            scored.score_model(
                pair_responses("second"), calibration="posterior", approximation=unpaired_history
            )
    assert scored.idata is before and scored.build() is scoring_graph
    next_model = scored.score_model(
        pair_responses("second"), calibration="posterior", approximation=next_prior
    )
    assert next_model.build().coords["person"] == ("second",)
    path = tmp_path / "scores.nc"
    scored.idata.to_netcdf(path, engine="h5netcdf")
    restored = fc.Model(scored.prepared)
    with pytest.raises(ValueError, match="original incoming approximation"):
        restored.build()
    with pytest.raises(ValueError, match="original incoming approximation"):
        restored.fit()
    with xr.open_datatree(path, engine="h5netcdf") as saved:
        saved.load()

        def scoring(prior):
            return reference.score_model(
                pair_responses("first"), calibration="posterior", approximation=prior
            )

        weights, means, scales = approximation.densities[intercept]
        shifted = replace(approximation, densities={intercept: (weights, means + 2.0, scales)})
        mismatched = scoring(shifted)
        assert mismatched.prepared.scoring_batch_identity == scored.prepared.scoring_batch_identity
        assert mismatched.idata.calibration_evidence.equals(scored.idata.calibration_evidence)
        before_mismatch = mismatched.idata
        for assume in (False, True):
            with pytest.raises(ValueError, match="different incoming approximation"):
                mismatched.attach_samples(saved, assume_same_batch=assume)
        assert mismatched.idata is before_mismatch

        replayed = scoring(approximation)
        different_history = saved.copy(deep=True)
        different_history["calibration_evidence"]["people"] = xr.DataArray(
            ["different-respondent"], dims=saved.calibration_evidence.people.dims
        )
        before_replay = replayed.idata
        with pytest.raises(ValueError, match="different incoming evidence"):
            replayed.attach_samples(different_history, assume_same_batch=True)
        assert replayed.idata is before_replay
        replayed.attach_samples(saved)
        xr.testing.assert_identical(replayed.idata.posterior, scored.idata.posterior)
        replayed_state = model_runtime(replayed).calibration_state()
        scored_state = model_runtime(scored).calibration_state()
        assert replayed_state.people == scored_state.people
        assert replayed_state.batches == scored_state.batches

        legacy = saved.copy(deep=True)
        del legacy.calibration_evidence.attrs["incoming_approximation_id"]
        confirmed = scoring(approximation)
        with pytest.raises(ValueError, match="lack a batch or incoming approximation identity"):
            confirmed.attach_samples(legacy)
        confirmed.attach_samples(legacy, assume_same_batch=True)
        xr.testing.assert_identical(
            confirmed.idata.calibration_evidence, replayed.idata.calibration_evidence
        )

        # A current-batch match does not identify the evidence in the incoming prior.
        missing = saved.drop_nodes("calibration_evidence")
        malformed = saved.copy(deep=True)
        del malformed["calibration_evidence"]["people"]
        before_restore = restored.idata
        for invalid in (missing, malformed):
            for assume in (False, True):
                with pytest.raises(ValueError, match="calibration_evidence"):
                    restored.attach_samples(invalid, assume_same_batch=assume)
                assert restored.idata is before_restore

        with pytest.raises(ValueError, match="Restore calibration_evidence"):
            restored.score_model(
                pair_responses("second"), calibration="posterior", approximation=next_prior
            )

        active = scoring(approximation)
        active.attach_samples(missing, assume_same_batch=True)
        xr.testing.assert_identical(active.idata.calibration_evidence, saved.calibration_evidence)

        changed = saved.copy(deep=True)
        changed["fixed_parameters"]["covariance"] = changed["fixed_parameters"]["covariance"] + 0.1
        with pytest.raises(ValueError, match="different fixed calibration snapshot"):
            restored.attach_samples(changed)
        assert "posterior" not in restored.idata
        restored.attach_samples(saved)
    assert "calibration_evidence" in restored.idata
    attached = restored.idata
    with pytest.raises(ValueError, match="original incoming approximation"):
        restored.fit(overwrite=True)
    with pytest.raises(ValueError, match="original incoming approximation"):
        fc.prior_predictive(restored, draws=1)
    with pytest.raises(ValueError, match="original incoming approximation"):
        fc.simulate(restored, administration=schedule)
    assert restored.idata is attached
    xr.testing.assert_identical(
        restored.log_likelihood(store=False, progressbar=False),
        scored.log_likelihood(store=False, progressbar=False),
    )
    rebuilt = restored.posterior_approximation(var_names=selected, random_seed=65)
    assert rebuilt.evidence_people == next_prior.evidence_people
    assert rebuilt.evidence_batches == next_prior.evidence_batches
    with pytest.raises(ValueError, match="respondents absent"):
        restored.score_model(pair_responses("p"), calibration="posterior", approximation=rebuilt)
    assert restored.idata is attached
    continued = restored.score_model(
        pair_responses("second"), calibration="posterior", approximation=rebuilt
    )
    assert continued.build().coords["person"] == ("second",)
    assert reference.build() is graph
    assert "calibration_evidence" not in reference.idata


def test_restored_evidence_and_explicit_selection_across_three_batches(tmp_path, monkeypatch):
    from pyfcirt.analysis.description import model_summary

    source = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}))
    initial = fc.Model(source)
    native = initial.build()
    (intercept,) = [
        rv.name for rv in native.free_RVs if rv in set(ancestors([native["statement_intercept"]]))
    ]
    groups = {"shared_intercept": (intercept,)}
    transforms = {intercept: pm.distributions.transforms.Interval(lower=-100, upper=100)}
    attach_prior_draws(initial, [intercept, "covariance"], seed=71)
    prior = initial.posterior_approximation(var_names=groups, transforms=transforms, method="mvn")
    second = initial.score_model(
        pair_responses("second"), calibration="posterior", approximation=prior
    )
    attach_prior_draws(second, [intercept, "statement_intercept"], seed=72)
    incoming = second.posterior_approximation(method="mvn")
    assert incoming.groups == groups
    third = second.score_model(
        pair_responses("third"), calibration="posterior", approximation=incoming
    )
    assert "Calibration: posterior approximation" in model_summary(third.prepared)
    assert third.summary() == model_summary(third.prepared)
    original_history = third.idata.calibration_evidence.copy(deep=True)
    third.idata.calibration_evidence.people.values[:] = "0" * 64
    attach_prior_draws(third, [intercept, "statement_intercept"], seed=73)
    xr.testing.assert_identical(third.idata.calibration_evidence, original_history)
    posterior = third.idata.posterior.to_dataset()
    third.idata.calibration_evidence.batches.values[:] = "0" * 64
    monkeypatch.setattr(pm, "sample", lambda **kw: xr.DataTree.from_dict({"posterior": posterior}))
    third.fit(overwrite=True)
    xr.testing.assert_identical(third.idata.calibration_evidence, original_history)
    path = tmp_path / "round-three.nc"
    third.idata.to_netcdf(path, engine="h5netcdf")
    with xr.open_datatree(path, engine="h5netcdf") as saved:
        saved.load()
    restored = fc.Model(third.prepared)
    restored.attach_samples(saved)
    original_tree = restored.idata
    for damage in (
        "missing",
        "empty",
        "partial",
        "duplicate",
        "duplicate_batch",
        "malformed",
        "replaced",
        "replaced_batch",
        "overlap",
        "same_batch",
        "other_prior",
        "missing_id",
        "mode",
    ):
        invalid = saved.copy(deep=True)
        group = invalid.calibration_evidence
        if damage == "missing":
            invalid = invalid.drop_nodes("calibration_evidence")
        elif damage in {"empty", "partial"}:
            invalid["calibration_evidence"] = group.to_dataset().isel(
                evidence_batch=[], evidence_person=[] if damage == "empty" else slice(None)
            )
        elif damage == "duplicate":
            group.people.values[1] = group.people.values[0]
        elif damage == "duplicate_batch":
            group.batches.values[1] = group.batches.values[0]
        elif damage == "malformed":
            group.people.values[0] = "A" * 64
        elif damage == "replaced":
            group.people.values[0] = "a" * 64
        elif damage == "replaced_batch":
            group.batches.values[0] = "b" * 64
        elif damage == "overlap":
            group.people.values[0] = next(iter(third.prepared.observed_person_keys))
        elif damage == "same_batch":
            group.batches.values[0] = third.prepared.scoring_batch_identity
        elif damage == "other_prior":
            group.attrs["incoming_approximation_id"] = "c" * 32
        elif damage == "missing_id":
            del group.attrs["incoming_approximation_id"]
        else:
            invalid.attrs["calibration_uncertainty"] = "fixed_final_point"
        fresh = fc.Model(third.prepared)
        before = fresh.idata
        for assume in (False, True):
            with pytest.raises(ValueError, match="calibration|incoming"):
                fresh.attach_samples(invalid, assume_same_batch=assume)
            assert fresh.idata is before
        for operation in (restored.coef, restored.trait_summary):
            with pytest.raises(ValueError, match="calibration|incoming"):
                operation(idata=invalid)
        assert restored.idata is original_tree
    saved.calibration_evidence.people.values[:] = "f" * 64
    xr.testing.assert_identical(restored.idata.calibration_evidence, original_history)
    with pytest.raises(ValueError, match="explicit var_names"):
        restored.posterior_approximation()
    with pytest.raises(ValueError, match="transforms"):
        restored.posterior_approximation(var_names=groups)
    rebuilt = restored.posterior_approximation(
        var_names=groups, transforms=transforms, method="mvn"
    )
    assert rebuilt.groups == groups
    assert rebuilt.evidence_people == incoming.evidence_people | third.prepared.observed_person_keys
    assert rebuilt.evidence_batches == incoming.evidence_batches | {
        third.prepared.scoring_batch_identity
    }
    reset = restored.posterior_approximation(var_names=groups, transforms={}, method="mvn")
    assert reset.transforms[intercept] is None
    assert rebuilt.transforms[intercept] is transforms[intercept]
