"""Native person effects on ordered thresholds and independent DIF terms."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pytensor.graph.replace import graph_replace

import pyfcirt as fc
from pyfcirt.data.prepare import prepare_regressions
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import expand_responses, item_design, item_input, threshold_input


@pytest.mark.parametrize("baseline_first", [True, False])
def test_person_threshold_effect_uses_tirt_pair_rows_and_preserves_order(formulae, baseline_first):
    source, pair_info = threshold_input()
    responses = pd.concat(
        [source.responses.frame.assign(person_id=person) for person in ("p1", "p2", "p3", "p4")],
        ignore_index=True,
    )
    source = replace(
        source,
        responses=fc.ResponseTable(responses, format="block_long"),
        model=fc.TIRT(loading_anchors={"a": 0.9, "b": 1.1}),
        blocks={key: {"scale": options["scale"]} for key, options in source.blocks.items()},
    )
    model = fc.Model(source)
    people = pd.DataFrame({"person_id": ["p4", "p3", "p2", "p1"], "site": ["B", "B", "A", "A"]})
    target = ("fc", "thresholds")
    effect = fc.Regression("site", people, id="person_id", parameter_residual_sd=0.5)

    def add_effect(spec):
        model_runtime(model).update_parameters(
            prepare_regressions, [(target, spec)], person_effects=True
        )

    def add_baseline():
        model.add_regressions(
            "fc.thresholds ~ 1",
            pair_data=pair_info,
            id_columns={"pair": ("block", "first", "second")},
        )

    if baseline_first:
        add_baseline()
        add_effect(effect)
    else:
        add_effect(effect)
        add_baseline()
    prepared = model.prepared
    effect_plan = next(plan for plan in prepared.parameters.regressions if plan.person_effects)
    native = model.build()
    model_graph = model_runtime(model).bindings
    for binding in model_graph.responses:
        batch = binding.batch
        thresholds = next(slot for slot in batch.slots if slot.key == "thresholds")
        (offset,) = thresholds.effects
        ((_, lookup, _),) = prepared.parameters.person_effect_pools[thresholds.kind]
        assert not any(
            array.flags.writeable for array in (lookup, offset.person, offset.pool, offset.position)
        )
        assert_array_equal(offset.person, np.repeat(batch.person, thresholds.entry_index.shape[-1]))
        assert effect_plan.design.key_0.values.tolist() == ["p1", "p2", "p3", "p4"]
        baseline = model_graph.parameters[thresholds.kind]
        beta = model_graph.parameters["regression_coefficient"]
        baseline_values = np.arange(
            prepared.parameters.layouts[thresholds.kind].fixed.size, dtype=baseline.dtype
        )
        for coefficient in (0, 2):
            fixed = {
                baseline: pt.as_tensor_variable(baseline_values),
                beta: pt.ones_like(beta) * coefficient,
            }
            actual = pm.draw(
                graph_replace(binding.parameters[1], fixed, strict=False), random_seed=7
            )
            deviation = effect_plan.design.X.values[batch.person, :] * (0.5 * coefficient)
            assert_allclose(actual, thresholds.entry_index + deviation)
            assert np.all(np.diff(actual, axis=-1) > 0)
    assert np.isfinite(native.compile_logp(mode="JAX")(native.initial_point(random_seed=7)))

    with pytest.raises(ValueError, match="unknown|missing|absent|unmatched"):
        add_effect(replace(effect, data=people.iloc[:-1]))
    assert model.prepared is prepared and model.build() is native
    with pytest.raises(ValueError, match="linearly dependent"):
        add_effect(replace(effect, formula="1 + site"))
    assert model.prepared is prepared and model.build() is native
    add_effect(replace(effect, parameter_residual_sd=0.25))
    assert len(model.prepared.parameters.regressions) == 2

    from pyfcirt.data.generation import prepare_generation
    from pyfcirt.data.prepare import prepare_scoring

    new = pd.DataFrame({"person_id": ["new2", "new1"], "site": ["A", "B"]})
    schedule = fc.generation_schedule(model, ["new1", "new2"], person_data=new)
    generated = prepare_generation(model.prepared, schedule)
    answers = fc.ResponseTable(
        pd.concat(
            [responses.iloc[:4].assign(person_id=person) for person in ("new1", "new2")],
            ignore_index=True,
        ),
        format="block_long",
    )
    scored = prepare_scoring(model.prepared, answers, person_data=new)
    assert (
        generated.calibration_identity
        == scored.calibration_identity
        == model.prepared.calibration_identity
    )
    assert_array_equal(
        generated.parameters.person_effect_regressions[0].design.X,
        scored.parameters.person_effect_regressions[0].design.X,
    )
    assert_array_equal(scored.parameters.person_effect_regressions[0].design.X[:, 0], [1, 0])
    assert {kind for kind in scored.parameters.point_layouts if kind.startswith("regression_")} == {
        "regression_coefficient",
        "regression_sd",
    }
    changed = prepare_scoring(model.prepared, answers, person_data=new.assign(site=["B", "A"]))
    assert changed.scoring_batch_identity != scored.scoring_batch_identity
    with pytest.raises(ValueError, match="unknown training categories"):
        prepare_scoring(model.prepared, answers, person_data=new.assign(site=["C", "A"]))


@pytest.mark.parametrize(
    ("law", "settings"),
    [("laplace", {"b": 0.25}), ("spike_and_slab", {"inclusion_prob": 0.3, "slab_sd": 0.4})],
)
def test_dif_terms_bind_independent_native_coefficients_from_one_template(
    formulae, monkeypatch, law, settings
):
    from pyfcirt.covariates import spike_slab

    source = item_input(item_design("ab"))
    people = pd.DataFrame(
        {"person_id": list("pqrs"), "site": ["A", "A", "B", "B"], "language": ["en", "fr"] * 2}
    )
    source = expand_responses(source, people.person_id)
    model = fc.Model(source)
    templates = []
    owner, attribute = (pm.Laplace, "dist") if law == "laplace" else (spike_slab, "spike_and_slab")
    original = getattr(owner, attribute)

    def capture_template(*args, **kwargs):
        template = original(*args, **kwargs)
        templates.append(template)
        return template

    monkeypatch.setattr(owner, attribute, capture_template)
    model.add_dif_terms(
        "items.intercept",
        person_data=people,
        groups=["site", "language"],
        prior=law,
        prior_options=settings,
    )
    assert len(templates) == 1
    assert [plan.formula for plan in model.prepared.parameters.person_effect_regressions] == [
        "site",
        "language",
    ]
    native = model.build()
    bindings = (
        [(pm.Laplace.rv_type, "", 1, settings["b"])]
        if law == "laplace"
        else [
            (pm.Bernoulli.rv_type, "_included", 0, settings["inclusion_prob"]),
            (pm.Normal.rv_type, "_slab", 1, settings["slab_sd"]),
        ]
    )
    for op, suffix, index, expected in bindings:
        first, second = (
            rv for rv in native.free_RVs if isinstance(rv.owner.op, op) and rv.name.endswith(suffix)
        )
        assert first.owner.inputs[0] is not second.owner.inputs[0]
        for rv in (first, second):
            assert_allclose(rv.owner.op.dist_params(rv.owner)[index].eval(), expected)
