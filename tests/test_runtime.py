"""State isolation, configuration replacement and rollback."""

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.assertions import runtime_snapshot
from tests.factories.inputs import location_input, mixed_inputs, mixed_model, ranking_input
from tests.factories.samples import ranking_samples, theta_samples


def test_model_update_transaction_preserves_cache_and_outputs_on_failure(formulae):
    source, features = location_input()
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.add_regressions("items.location ~ x * group", item_data=features)
    graph = model.build()
    before = model.idata.copy(deep=True)
    with pytest.raises(ValueError, match="linearly dependent"):
        model.add_regressions(
            "items.location_positive ~ x + twice", item_data=features.assign(twice=2 * features.x)
        )
    assert model.idata.identical(before)
    assert model.build() is graph
    with pytest.raises((ValueError, TypeError)):
        model.set_priors(
            {"items.location_positive": pm.Normal.dist(), "items.typo": pm.Normal.dist()}
        )
    assert model.idata.identical(before)
    assert model.build() is graph
    model.add_regressions("items.location_positive ~ 1", item_data=features)
    assert model.build() is not graph


def test_preparation_and_results_have_separate_ownership():
    prepared = fc.PreparedData.from_inputs(ranking_input())
    assert isinstance(prepared, fc.PreparedData)
    model = fc.Model(prepared)
    assert model.prepared is prepared
    assert set(model.idata.children) == {
        "design",
        "parameter_data",
        "parameter_uses",
        "categories",
        "response_support",
    }
    assert model.build() is model.build()
    assert fc.data_coverage(prepared).equals(fc.data_coverage(model))
    assert not hasattr(fc, "save") and not hasattr(fc, "load")
    with pytest.raises(TypeError, match="FCInput or ItemInput"):
        fc.Model(xr.DataTree())


def test_attachment_locks_declarations_and_does_not_import_saved_configuration():
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    idata = ranking_samples(model)
    idata["constant_data"] = xr.Dataset(attrs={"ignored": "not model declarations"})
    model.attach_samples(idata)
    assert "constant_data" not in model.idata
    with pytest.raises(ValueError, match="already"):
        model.attach_samples(idata)
    with pytest.raises(ValueError, match="declarations"):
        model.set_priors({"fc.loading_magnitude": object()})


def test_item_prior_updates_do_not_restore_a_serialized_specification():
    import pymc as pm

    from pyfcirt.models.priors import same_prior

    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    prior = pm.LogNormal.dist(mu=0.1, sigma=0.3)
    model.set_priors({"fc.loading_magnitude": prior})
    (loading,) = model.prepared.parameters.blocks_by_kind["loading"]
    assert same_prior(loading.priors["loading_magnitude"], prior)
    assert "mu=0.1" in model.summary()
    model.build()


def test_models_share_read_only_metadata_and_isolate_edits():
    prepared = mixed_model().prepared
    first, second = fc.Model(prepared), fc.Model(prepared)
    graph = first.build()
    identity = prepared.scoring_batch_identity
    loading = prepared.parameters.layouts["loading"].entry_data
    with pytest.raises((AttributeError, TypeError)):
        prepared.observations.index.person = np.array([100])
    with pytest.raises(ValueError, match="read-only"):
        prepared.observations.index.person[0] = 100
    with pytest.raises(TypeError):
        prepared.coords["person"] = np.array([100])
    for group, column, authority in (
        ("design", "obs_person", prepared.design_dataset["obs_person"]),
        ("parameter_data/loading", "trait_index", loading["trait_index"]),
        ("categories", "position", prepared.result_metadata["categories"]["position"]),
    ):
        published = first.idata[group][column]
        assert np.shares_memory(published.values, authority.values)
        with pytest.raises(ValueError, match="read-only"):
            published.values.flat[0] = 100
        editable = first.idata[group].to_dataset().copy(deep=True)
        editable[column].values.flat[0] = 100
        first.idata[group] = editable
        xr.testing.assert_identical(second.idata[group][column].variable, authority.variable)
    assert first.build() is graph
    assert second.prepared.scoring_batch_identity == identity

    editable = first.idata["design"].to_dataset().copy(deep=True)
    editable.obs_batch.values[0] = 100
    first.idata["design"] = editable
    prediction = first.prior_predictive(draws=2, random_seed=42, store=False)
    xr.testing.assert_identical(
        prediction["design"]["obs_batch"].variable,
        prepared.result_metadata["design"].obs_batch.variable,
    )
    first.set_priors({"items.intercept": pm.Normal.dist(mu=0.2, sigma=1)})
    xr.testing.assert_identical(
        first.idata["design"].to_dataset(), second.idata["design"].to_dataset()
    )
    assert not first.idata["design"]["obs_person"].values.flags.writeable
    prediction = second.prior_predictive(draws=2, random_seed=42, store=False)
    assert not prediction["design"]["obs_batch"].values.flags.writeable
    assert not next(iter(prediction["observed_data"].data_vars.values())).values.flags.writeable


def test_incremental_updates_scope_existing_prior_cache_and_restore_it_after_failure(monkeypatch):
    import pandas as pd

    from pyfcirt import model as model_module
    from pyfcirt.models.priors import PriorPreparation

    model = mixed_model()
    templates = []
    prepare_regressions, prepare_priors = (
        model_module.prepare_regressions,
        model_module.prepare_priors,
    )

    def template():
        return PriorPreparation.default(pm.Normal.dist, mu=2.75, sigma=1.5)

    def remember_template():
        current = template()
        assert template() is current
        templates.append(current)

    def regression(*args, **kwargs):
        remember_template()
        return prepare_regressions(*args, **kwargs)

    def prior(*args, **kwargs):
        remember_template()
        return prepare_priors(*args, **kwargs)

    monkeypatch.setattr(model_module, "prepare_regressions", regression)
    monkeypatch.setattr(model_module, "prepare_priors", prior)
    assert template() is not template()
    with PriorPreparation():
        outer = template()
        people = pd.DataFrame({"person_id": [1, 2], "x": [-1.0, 1.0]})
        model.add_regressions("theta ~ x", person_data=people)
        assert template() is outer
        model.set_priors({"items.intercept": pm.Normal.dist(mu=0.2, sigma=1)})
        assert template() is outer
        before = model.prepared
        with pytest.raises(ValueError):
            model.add_regressions("theta ~ missing", person_data=people)
        assert model.prepared is before and template() is outer
        assert len(templates) == 3 and all(value is not outer for value in templates)
        assert len({id(value) for value in templates}) == 3
    assert template() is not template()


@pytest.mark.parametrize("update", ["prior", "regression"])
def test_successful_specification_change_invalidates_prior_results_atomically(update, graph_builds):
    import pandas as pd

    model = mixed_model()
    fc.prior_predictive(model, draws=1, random_seed=60, save_responses=True)
    previous, graph = model.idata, model.build()
    before = previous.copy(deep=True)
    with pytest.raises(ValueError):
        model.set_priors({"fc.unknown": pm.Normal.dist()})
    assert model.idata is previous and model.build() is graph
    xr.testing.assert_identical(model.idata, before)
    if update == "prior":
        model.set_priors({"fc.loading_magnitude": pm.LogNormal.dist(mu=0.2, sigma=0.3)})
    else:
        model.add_regressions(
            "theta ~ x", person_data=pd.DataFrame({"person_id": [1, 2], "x": [0.0, 1.0]})
        )
    assert model.idata is not previous and graph_builds.call_count == 1
    assert not {"prior", "prior_predictive"}.intersection(model.idata.children)
    assert {"prior", "prior_predictive"}.issubset(previous.children)
    xr.testing.assert_identical(previous, before)
    for group in ("design", "categories", "response_support"):
        xr.testing.assert_identical(model.idata[group], previous[group])
    for name, support in previous["response_support"].children.items():
        current = model.idata[f"response_support/{name}"]
        for variable in support.data_vars:
            assert np.shares_memory(current[variable].data, support[variable].data)
            assert not current[variable].values.flags.writeable
        current.attrs["display_label"] = "Current"
        assert "display_label" not in support.attrs


def test_add_regressions_preserves_cache_on_failure_and_replaces_only_after_success(graph_builds):
    import pandas as pd

    prepared = fc.PreparedData.from_inputs(mixed_inputs())
    original = runtime_snapshot(prepared)
    model = fc.Model(prepared)
    graph = model.build()
    bindings = model_runtime(model).bindings
    with pytest.raises(ValueError, match="missing"):
        model.add_regressions(
            "theta ~ age",
            person_data=pd.DataFrame({"person_id": [1], "age": [20.0]}),
        )
    assert (
        model_runtime(model).bindings is bindings
        and model.build() is graph
        and model.prepared is prepared
    )
    xr.testing.assert_identical(runtime_snapshot(prepared), original)

    assert (
        model.add_regressions(
            "theta ~ age",
            person_data=pd.DataFrame({"person_id": [1, 2], "age": [20.0, 40.0]}),
        )
        is None
    )
    assert graph_builds.call_count == 1
    assert "regression_coefficient" not in graph
    assert "regression_coefficient" in model.build()
    xr.testing.assert_identical(runtime_snapshot(prepared), original)
    with pytest.raises(TypeError, match="regressions"):
        fc.Model(prepared, regressions={})


def test_runtime_is_persistent_and_owns_the_model_state():
    from pyfcirt import model as facade

    model = fc.Model()
    runtime = model_runtime(model)
    assert model_runtime(model) is runtime
    assert not hasattr(facade, "model_runtime")
    assert (
        not {"_idata", "_prepared", "_built", "_calibration_prior", "_person_data"}
        & vars(model).keys()
    )
    assert model.idata is runtime.idata
    model.prepare(mixed_inputs())
    assert model_runtime(model) is runtime
    assert model.prepared is runtime.prepared and model.build() is runtime.bindings.model
    with pytest.raises(AttributeError):
        model.idata = xr.DataTree()
    with pytest.raises(AttributeError):
        model.prepared = model.prepared


def test_person_data_snapshot_boundary():
    people = pd.DataFrame({"person_id": [1, 2], "site": ["A", "B"], "language": ["en", "fr"]})
    model = fc.Model().set_population(group="site", reference_group="A", person_data=people)
    people["site"] = "unknown"
    people["language"] = "changed"
    model.prepare(mixed_inputs())
    assert set(model.prepared.coords["population_group"]) == {"A", "B"}
    people["language"] = "changed again"
    model.add_dif_terms("items.intercept", formula="language")
    (plan,) = model.prepared.parameters.person_effect_regressions
    assert set(plan.feature_records[0].levels) == {"en", "fr"}


def test_fit_rejects_stale_configuration_candidate(monkeypatch):
    model = mixed_model()
    old = model.prepared
    sampled = theta_samples(model)
    installed = []

    def update():
        model.set_priors({"items.intercept": pm.Normal.dist(mu=1.3, sigma=1)})
        installed.append((model.prepared, model.idata, model.build()))

    def sample(*, callback, **kwargs):
        callback()
        return sampled

    monkeypatch.setattr(pm, "sample", sample)
    with pytest.raises(ValueError, match="configuration changed"):
        model.fit(callback=update)
    prepared, tree, graph = installed[0]
    assert model.prepared is prepared and model.prepared is not old
    assert model.idata is tree and "posterior" not in tree and model.build() is graph
