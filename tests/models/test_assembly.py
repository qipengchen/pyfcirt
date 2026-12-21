"""Native graph assembly, evaluation outputs and registration lifetimes."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import pyfcirt as fc
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import (
    graded_input,
    mixed_inputs,
    mixed_model,
    pair_input,
    ranking_input,
)
from tests.factories.samples import labelled_point, workflow_point


def test_gaussian_rank_build_and_fit_keep_marginal_integration_out_of_calibration(monkeypatch):
    import xarray as xr
    from pytensor.graph.traversal import ancestors

    import pyfcirt as fc
    from pyfcirt.models.thurstonian import rank

    def forbidden(*args, **kwargs):
        raise AssertionError("Marginal integration entered calibration build or fit")

    calls = []

    def sample(**kwargs):
        assert pm.modelcontext(None) is calibration
        calls.append(kwargs)
        assert kwargs["idata_kwargs"]["log_likelihood"] is False
        assert all(not name.endswith("_raw") for name in kwargs["var_names"])
        posterior = labelled_point(model, {"theta": [[0.2, -0.1]]}).expand_dims(chain=[0], draw=[0])
        return xr.DataTree.from_dict({"posterior": posterior})

    inputs_seen = []
    log_probabilities = rank._GaussianEvent.log_probabilities

    def record_inputs(event, *inputs):
        inputs_seen.append(inputs)
        return log_probabilities(event, *inputs)

    monkeypatch.setattr(rank._GaussianEvent, "log_probabilities", record_inputs)
    with monkeypatch.context() as guard:
        guard.setattr(rank, "sobol_nodes", forbidden)
        guard.setattr(rank.TIRTRankDistribution, "_log_probs", forbidden)
        guard.setattr(pm, "sample", sample)
        source = pair_input(model=fc.TIRTRank(loading_anchors={"a": 1.0, "b": 0.8}))
        model = fc.Model(fc.PreparedData.from_inputs(source))
        calibration = model.build()
        nodes = dict(calibration.named_vars)
        observed_rvs = tuple(calibration.observed_RVs)
        free_rvs = tuple(calibration.free_RVs)
        point = calibration.initial_point(random_seed=146)
        target = calibration.compile_logp(mode="JAX")
        density = target(point)
        assert np.isfinite(density)
        fitted = model.fit(
            draws=1, tune=0, chains=1, nuts_sampler=None, idata_kwargs={"log_likelihood": True}
        )
        assert "log_likelihood" not in fitted
        assert len(calls) == 1 and model.build() is calibration
        assert model_runtime(model).bindings._evaluation is None

    response = model_runtime(model).bindings.responses[0]
    batch = response.batch
    requested = [f"{batch.name}_log_probability", f"{batch.name}_log_likelihood"]
    evaluation = model_runtime(model).bindings.evaluation(var_names=[f"{batch.name}_p"])
    assert model_runtime(model).bindings.evaluation(var_names=requested[:1]) is evaluation
    (actual_inputs,) = inputs_seen
    response_rv = evaluation.responses[0].distribution
    native_node = response_rv.owner
    expected_inputs = native_node.op.dist_params(native_node)
    assert all(
        actual is expected for actual, expected in zip(actual_inputs, expected_inputs, strict=True)
    )
    assert model_runtime(model).bindings.evaluation(var_names=requested[1:]) is evaluation
    assert len(inputs_seen) == 1
    assert evaluation.model[requested[0]] in set(ancestors([evaluation.model[requested[1]]]))
    assert evaluation.model is not calibration and not evaluation.model.potentials
    assert response_rv in evaluation.model.observed_RVs
    for name in (*requested, f"{batch.name}_p"):
        assert name in evaluation.model.named_vars and name not in calibration.named_vars
        inputs = set(ancestors([evaluation.model[name]]))
        assert evaluation.model["theta"] in inputs
        assert not set(free_rvs).intersection(inputs)
        assert not set(evaluation.responses[0].augmentation).intersection(inputs)
    assert dict(calibration.named_vars) == nodes
    assert tuple(calibration.observed_RVs) == observed_rvs
    assert not calibration.potentials
    assert tuple(calibration.free_RVs) == free_rvs
    assert_allclose(calibration.compile_logp(mode="JAX")(point), density, atol=1e-12)


def test_point_cache_precision_and_shared_graph_isolation(monkeypatch):
    from unittest.mock import Mock

    import pytensor

    model = mixed_model()
    point = workflow_point(model)
    graph = model_runtime(model).bindings
    theta = graph.parameters["theta"]
    offset = pytensor.shared(np.array(0.5))
    shifted = theta + offset
    compile_graph = Mock(wraps=pm.compile)
    monkeypatch.setattr(pm, "compile", compile_graph)
    graph.evaluate_at([theta], point)
    changed = point.assign(theta=point.theta + 1)
    assert_allclose(graph.evaluate_at([theta], changed)[0], changed.theta)
    assert compile_graph.call_count == 1
    with pytensor.config.change_flags(floatX="float32"):
        graph.evaluate_at([theta], point)
        assert compile_graph.call_count == 2
    for value in (2.0, 4.0):
        offset.set_value(np.array(value))
        assert_allclose(graph.evaluate_at([shifted], point)[0], point.theta + value)
    assert compile_graph.call_count == 4


def test_failed_evaluation_output_registration_is_atomic():
    from dataclasses import replace

    import pyfcirt as fc

    beta = replace(
        graded_input(0.5, beta=True),
        model=fc.TIRT(
            link="beta_logit",
            loading_anchors={"a": 1.0, "b": 1.0},
            priors={"response_precision": pm.Gamma.dist(5, 1)},
        ),
    )
    beta.responses.frame["person_id"] = 1
    model = fc.Model().prepare((mixed_inputs()[1], beta))
    graph = model_runtime(model).bindings
    view = graph.evaluation()
    categorical = view.responses[0].batch
    continuous = next(r.batch for r in view.responses if r.batch.likelihood_kind == "beta")
    assert categorical.likelihood_kind != "beta"
    before = dict(view.model.named_vars)
    name = categorical.log_probability_name
    for invalid in (continuous.log_probability_name, "missing_output"):
        with pytest.raises(ValueError):
            graph.evaluation(var_names=[name, invalid])
        assert graph.evaluation() is view
        assert dict(view.model.named_vars) == before
    names = [name, *continuous.distribution_names]
    assert graph.evaluation(var_names=names) is view
    assert view.model.named_vars.keys() - before.keys() == set(names)
    assert graph.evaluation(var_names=names) is view
    assert not set(names).intersection(graph.model.named_vars)


def declaration_input(declaration, kind):
    """Build a high-level declaration and the native responses for its scale."""
    import pandas as pd

    import pyfcirt as fc

    name, _, link = declaration.partition("-")
    options = (
        {"link": link, "priors": {"response_precision": pm.Gamma.dist(alpha=4.0, beta=0.5)}}
        if link
        else {}
    )
    if declaration == "TIRT":
        options["statement_effect_parameterization"] = "centered"
    if declaration == "GTUM":
        options["block_effect"] = True
    spec = getattr(fc, name)(**options)
    if "item" in kind:
        design = pd.DataFrame(
            {"item_id": ["a", "b", "c"], "trait": ["A", "B", "C"], "location_side": [1, 1, 1]}
        )
        answers = pd.DataFrame(
            {
                "person_id": [1] * 3 + [2] * 3,
                "item_id": ["a", "b", "c"] * 2,
                "response": [0, 1, 0, 1, 0, 1] if kind == "binary-item" else [0, 3, 6, 2, 4, 1],
            }
        )
        data = fc.ItemInput(
            design,
            fc.ResponseTable(answers, format="item_long"),
            model=spec,
            categories=(0, 1) if kind == "binary-item" else tuple(range(7)),
        )
    else:
        design = pd.DataFrame(
            {
                "block_id": ["block"] * 3,
                "position": [1, 2, 3],
                "statement_id": ["a", "b", "c"],
                "trait": ["A", "B", "C"],
                "location_side": [1, 1, 1],
                "keying": [1, 1, 1],
            }
        )
        if kind == "rank":
            answers = pd.DataFrame(
                {"person_id": [1, 2], "block_id": ["block"] * 2, "response": [[1, 2, 3], [2, 3, 1]]}
            )
            data = fc.FCInput(design, fc.ResponseTable(answers, format="block_long"), model=spec)
        else:
            answers = pd.DataFrame(
                {
                    "person_id": [1] * 3 + [2] * 3,
                    "block_id": ["block"] * 6,
                    "statement_1": ["a", "a", "b"] * 2,
                    "statement_2": ["b", "c", "c"] * 2,
                    "response": [0.2, 0.8, 0.4, 0.7, 0.3, 0.6]
                    if kind == "beta"
                    else [0, 3, 6, 2, 4, 1],
                }
            )
            data = fc.FCInput(
                design,
                fc.ResponseTable(answers, format="comparison_long"),
                model=spec,
                response_format=None,
                scale=fc.UnitIntervalScale()
                if kind == "beta"
                else fc.CategoryScale(tuple(range(7))),
            )
    return data


@pytest.mark.parametrize(
    "declaration,kind",
    [
        pytest.param("MGPPM", "rank", id="mgppm"),
        pytest.param("TwoPLRank", "rank", id="2pl-rank"),
        pytest.param("GGUMRank", "rank", id="ggum-rank"),
        pytest.param("TIRTRank", "rank", id="gaussian-rank"),
        pytest.param("TIRT", "graded", id="tirt-graded"),
        pytest.param("GTUM", "graded", id="gtum-graded-effect"),
        pytest.param("DichotomousIRT", "binary-item", id="binary-item"),
        pytest.param("GPCM", "ordinal-item", id="gpcm-seven-categories"),
        pytest.param("GGUM", "ordinal-item", id="ggum-seven-categories"),
        pytest.param("TIRT-beta_probit", "beta", id="tirt-beta-probit"),
        pytest.param("TIRT-beta_logit", "beta", id="tirt-beta-logit"),
        pytest.param("GTUM-beta_logit", "beta", id="gtum-beta-logit"),
    ],
)
def test_high_level_declaration_native_target_and_real_prior_generation(
    declaration, kind, monkeypatch
):
    import pyfcirt as fc

    name = declaration.split("-", maxsplit=1)[0]
    if name == "TIRTRank":
        from pyfcirt.models.thurstonian.normal import qmc

        def unexpected_nodes(*args, **kwargs):
            pytest.fail("Rank fitting or response generation allocated marginal Sobol nodes")

        monkeypatch.setattr(qmc, "Sobol", unexpected_nodes)
    data = declaration_input(declaration, kind)
    model = fc.Model(fc.PreparedData.from_inputs(data))
    graph = model.build()
    assert np.isfinite(graph.compile_logp(mode="JAX")(graph.initial_point(random_seed=29)))
    initializations = dict(graph.rvs_to_initial_values)
    generated = fc.prior_predictive(model, draws=2, random_seed=31, store=False)
    assert dict(graph.rvs_to_initial_values) == initializations
    point = generated["prior"].to_dataset().isel(chain=0, draw=0, drop=True)
    assert "theta" in point and not any(name.endswith("_raw") for name in point)
    assert all(np.isfinite(value.values).all() for value in point.data_vars.values())
    for block in model.prepared.parameters.blocks:
        values = point[block.kind].values.ravel()[block.entry_index]
        if block.ordered:
            assert (np.diff(values, axis=-1) > 0).all()
        if declaration == "GGUM" and block.key == "threshold":
            assert (values[..., 0] == 0).all()
    for response in model_runtime(model).bindings.responses:
        values = generated["prior_predictive"][response.batch.response_name].values
        if kind == "beta":
            # Native Beta sampling can round extreme-tail draws to an endpoint.
            # The package neither clips those draws nor changes its prior law.
            assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
        else:
            assert np.issubdtype(values.dtype, np.integer)
            category_count = len(model.prepared.coords[response.batch.category_dim])
            assert ((values >= 0) & (values < category_count)).all()
    if declaration in {"TwoPLRank", "TIRT-beta_logit", "GGUM"}:
        fixed = fc.score_model(model, data.responses, parameters=point)
        assert (
            fixed.build() is not graph
            and model_runtime(fixed).bindings.parameters["theta"]
            is not model_runtime(model).bindings.parameters["theta"]
        )
        assert "posterior" not in fixed.idata
        for layout in fixed.prepared.parameters.layouts.values():
            if layout.fixed_for_scoring:
                assert fixed.build()[layout.kind] is not graph[layout.kind]
        assert np.isfinite(
            fixed.build().compile_logp(mode="JAX")(fixed.build().initial_point(random_seed=32))
        )


@pytest.mark.parametrize(
    ("declaration", "kind", "targets"),
    [
        ("TIRT", "graded", ("thresholds", "residual_variance")),
        ("GTUM", "graded", ("location",)),
        ("TIRTRank", "rank", ("intercept", "residual_variance")),
        ("TwoPLRank", "rank", ("intercept",)),
        ("GGUMRank", "rank", ("location", "threshold")),
        ("MGPPM", "rank", ("intercept",)),
        ("DichotomousIRT", "binary-item", ("loading_magnitude", "intercept")),
        ("GTUM-beta_logit", "beta", ("response_precision",)),
    ],
)
def test_dif_targets_feed_each_native_measurement_law(declaration, kind, targets):
    import pandas as pd

    import pyfcirt as fc

    pytest.importorskip("formulae")
    source = declaration_input(declaration, kind)
    model = fc.Model(source)
    people = pd.DataFrame({"person_id": [1, 2], "site": ["A", "B"]})
    channel = "items" if isinstance(source, fc.ItemInput) else "fc"
    available = model.available_covariate_targets(kind="dif").set_index("target")
    selection = available.loc[[f"{channel}.{target}" for target in targets]]
    assert set(selection.predictor_level) == {"person"}
    if "response_precision" in targets:
        assert selection.loc["fc.response_precision", "level"] == "measurement"
    model.add_dif_terms(
        selection.index.tolist(),
        person_data=people,
        groups="site",
    )
    prepared = model.prepared
    for slot in (slot for batch in prepared.batches for slot in batch.slots if slot.key in targets):
        assert slot.effects
        layout = prepared.parameters.layouts[slot.kind]
        affected = slot.entry_index.ravel()[slot.effects[0].position]
        assert np.isnan(layout.fixed.ravel()[affected]).all()
        if slot.kind in {"location", "residual_variance", "response_precision", "loading"}:
            assert slot.effects[0].link == "log"
    native = model.build()
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point(random_seed=29)))
    prior = fc.prior_predictive(model, draws=2, random_seed=31, store=False)
    for response in model_runtime(model).bindings.responses:
        simulated = prior.prior_predictive[response.batch.response_name].values
        assert np.isfinite(simulated).all()

    if "response_precision" in targets or declaration == "DichotomousIRT":
        point = prior.prior.dataset.isel(chain=0, draw=0, drop=True)
        fixed = fc.score_model(model, source.responses, parameters=point, person_data=people)
        assert {rv.name for rv in fixed.build().free_RVs} == {"theta"}
        assert np.isfinite(fixed.build().compile_logp(mode="JAX")(fixed.build().initial_point()))


@pytest.mark.parametrize("family", ["MGPPM", "TwoPLRank", "GGUMRank", "TIRT", "TIRTRank", "GTUM"])
def test_fc_families_build_from_native_runtime_declarations(family):
    source = ranking_input(model=family)
    design = pd.DataFrame(
        {
            "block_id": ["B1"] * 3,
            "position": [1, 2, 3],
            "statement_id": ["s1", "s2", "s3"],
            "trait": ["a", "b", "a"],
            "keying": [1, 1, 1],
            "location_side": [1, -1, -1],
        }
    )
    model = fc.Model(fc.PreparedData.from_inputs(replace(source, design=design)))
    assert model_runtime(model).bindings.prepared is model.prepared
    assert "theta" in model.build().named_vars
    assert set(model.idata.children) == {
        "design",
        "parameter_data",
        "parameter_uses",
        "categories",
        "response_support",
    }


@pytest.mark.parametrize(
    "family",
    [fc.DichotomousIRT(kind=kind) for kind in ("1PL", "2PL", "3PL", "4PL")]
    + [fc.GPCM(), fc.GGUM()],
)
def test_likert_families_and_mixed_models_keep_runtime_layouts(family):
    item = fc.ItemInput(
        pd.DataFrame({"item_id": ["I1"], "trait": ["a"], "location_side": [1]}),
        fc.ResponseTable(
            pd.DataFrame({"person_id": [101, 102], "item_id": ["I1", "I1"], "response": [0, 1]}),
            format="item_long",
        ),
        model=family,
    )
    model = fc.Model(fc.PreparedData.from_inputs((ranking_input(), item)))
    assert "theta" in model.build().named_vars
    assert set(fc.data_coverage(model, by="item").index) == {"I1"}


def test_loading_regression_builds_from_runtime_templates():
    model = fc.Model(fc.PreparedData.from_inputs(ranking_input()))
    model.add_regressions(
        "fc.loading_magnitude ~ length",
        statement_data=pd.DataFrame(
            {
                "statement_id": ["s1", "s2", "s3"],
                "length": [1.0, 2.0, 4.0],
            }
        ),
    )
    assert len(model.prepared.parameters.regressions) == 1
    assert "regression_coefficient" in model.build().named_vars


def test_build_is_lazy_cached_native_and_shares_one_theta(monkeypatch, graph_builds):
    from pyfcirt.models import assembly

    def unexpected_graph_replace(*args, **kwargs):
        pytest.fail("The forward clone already owns these observed responses")

    monkeypatch.setattr(assembly, "graph_replace", unexpected_graph_replace)
    model = mixed_model()
    assert not graph_builds.called
    graph = model.build()
    assert isinstance(graph, pm.Model) and model.build() is graph
    assert [rv.name for rv in graph.free_RVs].count("theta") == 1
    assert model_runtime(model).bindings.evaluation().model is not graph
    view = model_runtime(model).bindings.evaluation()
    (name,) = view.responses[0].batch.distribution_names
    assert view is model_runtime(model).bindings.evaluation(var_names=[name])
    assert name in view.model.named_vars
    assert all(binding is view.model[binding.name] for binding in view.parameters.values())
    assert view.parameters["theta"] is view.model["theta"]
    assert all(r.distribution is view.model[r.batch.response_name] for r in view.responses)
    assert isinstance(model.idata, xr.DataTree)
    assert "MGPPM" in model.summary()


@pytest.mark.parametrize("ranking", [False, True])
@pytest.mark.parametrize("generation", [False, True])
def test_native_response_axes_and_plates_preserve_observed_forward_lifecycles(ranking, generation):
    import pandas as pd
    from pymc.model_graph import ModelGraph

    from pyfcirt.data.generation import prepare_generation

    model = mixed_model()
    if ranking:
        inputs = fc.FCInput(
            {"traits": {"A": ["a", "c"], "B": ["b"]}, "blocks": {"triple": ["a", "b", "c"]}},
            fc.ResponseTable(
                pd.DataFrame({"person_id": ["p"], "block_id": ["triple"], "response": [[1, 2, 3]]}),
                format="block_long",
            ),
            model=fc.TIRTRank(),
        )
        model = fc.Model(fc.PreparedData.from_inputs(inputs))
    if generation:
        schedule = fc.generation_schedule(model, person_ids=["new", "new2"])
        model = fc.Model(prepare_generation(model.prepared, schedule))

    native = model.build()
    assert bool(native.observed_RVs) == (not generation)
    assert not native.potentials
    for response in model_runtime(model).bindings.responses:
        batch = response.batch
        if generation:
            assert response.distribution not in native.basic_RVs and not response.augmentation
        elif ranking:
            contrast, indicator = response.augmentation
            assert indicator is native[f"{batch.name}_event_in_region"]
            assert native.named_vars_to_dims[indicator.name] == (batch.obs_dim,)
            assert contrast in native.free_RVs and response.distribution not in native.basic_RVs
        else:
            assert response.distribution is native[batch.response_name]
            assert native.named_vars_to_dims[batch.response_name] == (batch.obs_dim,)
    forward = model_runtime(model).bindings.evaluation()
    for graph in (native, forward.model):
        assert set(graph.coords) == set(model.prepared.coords)
        for dim, labels in model.prepared.coords.items():
            np.testing.assert_array_equal(graph.coords[dim], labels)
        ModelGraph(graph).get_plates(var_names=[rv.name for rv in graph.observed_RVs] or ["theta"])
    from pytensor.graph.traversal import ancestors

    for fitting, response in zip(
        model_runtime(model).bindings.responses, forward.responses, strict=True
    ):
        fitting_names = {rv.name for rv in fitting.augmentation}
        assert fitting_names.isdisjoint(forward.model.named_vars)
        assert fitting_names.isdisjoint(node.name for node in ancestors([response.distribution]))
        assert response.distribution is forward.model[response.batch.response_name]
        assert forward.model.named_vars_to_dims[response.batch.response_name] == (
            response.batch.obs_dim,
        )
        assert (response.distribution in forward.model.observed_RVs) == (not generation)
        assert (response.distribution in forward.model.free_RVs) == generation
