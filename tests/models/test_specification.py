"""Model declarations, identification and role-specific prior defaults."""

from dataclasses import replace

import numpy as np
import pymc as pm
import pytest
from pytensor.graph.traversal import ancestors

import pyfcirt as fc
from pyfcirt.models.priors import require_proper, same_prior, validate_prior
from tests.factories.inputs import graded_input, mixed_inputs, rebind_prior


@pytest.mark.parametrize("sigma", [-1.0, np.nan])
def test_ordinary_prior_arguments_are_validated_by_native_logp(sigma):
    source = fc.load_example("single_binary", model="DichotomousIRT", n_persons=1).data
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.set_priors({"items.intercept": pm.Normal.dist(sigma=sigma)})
    native = model.build()
    assert np.isneginf(native.compile_logp()(native.initial_point()))


def test_direct_precision_prior_is_used_without_support_preflight():
    source = replace(
        graded_input(0.25, beta=True),
        design="[traits]\nA~ a\nB~ b\n[blocks]\ngraded ~ a b\nside +~ a\nside -~ b",
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    model.set_priors({"fc.response_precision": pm.Normal.dist(mu=3, sigma=1)})
    native = model.build()
    (precision,) = set(native.free_RVs).intersection(ancestors([native["response_precision"]]))
    logp = native.compile_logp()
    point = native.initial_point()
    assert np.isfinite(logp(point))
    point[precision.name] = np.asarray(-1.0)
    assert np.isneginf(logp(point))


@pytest.mark.parametrize("law", [pm.Flat, pm.HalfFlat])
def test_improper_laws_are_rejected_for_proper_roles(law):
    with pytest.raises(ValueError, match="proper"):
        require_proper(law.dist(), role="scale")


@pytest.mark.parametrize(
    "prior", [pm.Beta.dist(alpha=2, beta=3), pm.Uniform.dist(lower=0.1, upper=0.9)]
)
def test_unit_support_accepts_native_bounded_priors(prior):
    validate_prior(prior, role="asymptote", domain="unit", shape=(2,))


def test_unknown_roles_and_non_native_values_fail_at_declaration():
    with pytest.raises(ValueError, match="Unknown prior"):
        fc.MGPPM(priors={"nonexistent": pm.Normal.dist()})
    with pytest.raises(TypeError):
        fc.MGPPM(priors={"ranking_intercept": "Normal"})
    assert not hasattr(fc, "Prior")


def test_signed_loading_warns_and_preserves_the_declared_density():
    source = mixed_inputs()[0]
    template = pm.Normal.dist(sigma=0.7)
    spec = fc.MGPPM(priors={"loading_magnitude": template})
    with pytest.warns(fc.IdentificationWarning):
        state = fc.PreparedData.from_inputs(replace(source, model=spec))
    (loading,) = state.parameters.blocks_by_kind["loading"]
    record = loading.priors["loading_magnitude"]
    assert same_prior(record, template)


@pytest.mark.parametrize(
    "constructor, options, error",
    [
        (fc.TIRT, {"link": "identity"}, ValueError),
        (fc.TIRT, {"residuals": "none"}, ValueError),
        (fc.TIRT, {"statement_effect_parameterization": "other"}, ValueError),
        (fc.GTUM, {"link": "probit"}, ValueError),
        (fc.GTUM, {"block_effect": 1}, TypeError),
        (fc.GTUM, {"link": "beta_logit", "block_effect": True}, ValueError),
        (fc.DichotomousIRT, {"kind": "5PL"}, ValueError),
        (fc.PopulationSpec, {"regression_by_group": 1}, TypeError),
        (fc.PopulationSpec, {"theta_residual_scale": "free"}, ValueError),
    ],
)
def test_model_declarations_reject_unsupported_options(constructor, options, error):
    with pytest.raises(error):
        constructor(**options)


@pytest.mark.parametrize(
    "spec, active, message",
    [
        (
            fc.MGPPM(priors={"graded_intercept": pm.Normal.dist()}),
            {"ranking_intercept"},
            "inactive roles",
        ),
        (fc.TIRT(link="beta_probit"), {"response_precision"}, "Explicit priors required"),
    ],
)
def test_resolved_priors_require_exactly_the_active_roles(spec, active, message):
    from pyfcirt.models.specification import resolve_spec

    with pytest.raises(ValueError, match=message):
        resolve_spec(spec, active_roles=frozenset(active))


def test_beta_gtum_uses_its_documented_loading_prior_scale():
    from pyfcirt.models.specification import resolve_spec

    resolved = resolve_spec(
        fc.GTUM(link="beta_logit"), active_roles=frozenset({"loading_magnitude"})
    )
    assert same_prior(resolved.priors["loading_magnitude"], pm.LogNormal.dist(mu=0.0, sigma=0.25))


@pytest.mark.parametrize(
    "lower, upper, valid",
    [
        (pm.Uniform.dist(lower=0.05, upper=0.2), pm.Uniform.dist(lower=0.4, upper=0.9), True),
        (pm.Beta.dist(alpha=1, beta=4), pm.Beta.dist(alpha=4, beta=1), True),
        (pm.Uniform.dist(lower=0.1, upper=0.9), pm.Uniform.dist(lower=0.2, upper=0.5), False),
        (pm.Normal.dist(mu=0.2, sigma=0.1), pm.Beta.dist(alpha=8, beta=2), False),
    ],
)
def test_four_pl_priors_require_unit_support_and_nonempty_conditional_domain(lower, upper, valid):
    import pandas as pd

    source = fc.ItemInput(
        {"traits": {"A": ["a"]}},
        fc.ResponseTable(
            pd.DataFrame({"person_id": [1, 2], "item_id": ["a", "a"], "response": [0, 1]}),
            format="item_long",
        ),
        model=fc.DichotomousIRT(
            kind="4PL", priors={"lower_asymptote": lower, "upper_asymptote": upper}
        ),
    )
    if valid:
        model = fc.Model(fc.PreparedData.from_inputs(source))
        layouts = model.prepared.parameters.layouts
        graph = model.build()
        lower_name, upper_name = (
            layouts[key].kind for key in ("lower_asymptote", "upper_asymptote")
        )
        draws = pm.draw([graph[lower_name], graph[upper_name]], draws=8, random_seed=42)
        assert np.all(draws[0] < draws[1])
        text = model.summary()
        assert "lower=lower_asymptote, upper=1.0" in text
    else:
        with pytest.raises(ValueError, match="support|4PL"):
            fc.PreparedData.from_inputs(source)


@pytest.mark.parametrize(
    "updates,valid",
    [
        ({"lower_asymptote": (0.1, 0.95)}, False),
        ({"upper_asymptote": (0.05, 0.15)}, False),
        ({"lower_asymptote": (0.1, 0.85)}, True),
        ({"upper_asymptote": (0.3, 0.4)}, True),
        ({"lower_asymptote": (0.9, 0.95), "upper_asymptote": (0.96, 0.99)}, True),
    ],
)
def test_four_pl_prior_replacement_checks_the_complete_candidate_pair(updates, valid):
    source = fc.load_example(
        "single_binary",
        model=fc.DichotomousIRT(
            kind="4PL",
            priors={
                "lower_asymptote": pm.Uniform.dist(lower=0.05, upper=0.2),
                "upper_asymptote": pm.Uniform.dist(lower=0.4, upper=0.9),
            },
        ),
        n_persons=1,
    ).data
    model = fc.Model(fc.PreparedData.from_inputs(source))
    previous = model.prepared
    priors = {f"items.{key}": pm.Uniform.dist(lower=a, upper=b) for key, (a, b) in updates.items()}
    if valid:
        model.set_priors(priors)
        for key in updates:
            (layout,) = model.prepared.parameters.blocks_by_kind[key]
            assert same_prior(layout.priors[key], priors[f"items.{key}"])
        floor, ceiling = updates.get("upper_asymptote", (0.4, 0.9))
        graph = model.build()
        lower, upper = pm.draw(
            [graph["lower_asymptote"], graph["upper_asymptote"]], draws=16, random_seed=43
        )
        assert np.all((upper > lower) & (upper >= floor) & (upper <= ceiling))
    else:
        with pytest.raises(ValueError, match="empty support"):
            model.set_priors(priors)
        assert model.prepared is previous


def test_four_pl_unsupported_joint_prior_does_not_publish_a_candidate(graph_builds):
    source = fc.load_example("single_binary", model=fc.DichotomousIRT(kind="4PL")).data
    prepared = fc.PreparedData.from_inputs(source)
    count = len(prepared.parameters.layouts["upper_asymptote"].free_flat)
    model = fc.Model(prepared)
    with pytest.raises(ValueError, match=r"support inside \[0, 1\]"):
        model.set_priors({"items.upper_asymptote": pm.Dirichlet.dist(a=np.ones(count))})
    assert model.prepared is prepared and not graph_builds.called


@pytest.mark.parametrize(
    "spec, role, center, intercept_sd, slope_sd, residual_sd",
    [
        *[
            (constructor(), "loading_magnitude", 0, 0.5, 0.25, 0.2)
            for constructor in (
                fc.MGPPM,
                fc.TwoPLRank,
                fc.GGUMRank,
                fc.TIRT,
                fc.GTUM,
                fc.TIRTRank,
                fc.DichotomousIRT,
                fc.GPCM,
                fc.GGUM,
            )
        ],
        (fc.GTUM(), "location_positive", 2, 1, 1, 1),
        (fc.GGUMRank(), "location_negative", -2, 1, 1, 1),
        (fc.GGUM(), "location_positive", 1, 1, 1, 1),
        (fc.GGUM(), "location_negative", -1, 1, 1, 1),
        (fc.GGUM(), "location_free", 0, 1, 1, 1),
        (fc.MGPPM(), "ranking_intercept", 0, 1, 1, 1),
        (fc.MGPPM(), "graded_intercept", 0, 1, 1, 1),
        (fc.GGUMRank(), "threshold", 0, 1, 1, 1),
        (fc.GGUM(), "threshold", 0, 1, 1, 1),
        (fc.TIRT(), "thresholds", 0, 1, 1, 1),
    ],
)
def test_uniform_regression_defaults_leave_ordinary_laws_and_conditionals_unchanged(
    spec, role, center, intercept_sd, slope_sd, residual_sd
):
    from pyfcirt.models.specification import (
        conditional_defaults,
        default_prior,
        regression_defaults,
    )

    ordinary = default_prior(spec, role)
    conditional = conditional_defaults(spec, role)
    intercept, scale, actual_slope_sd = regression_defaults(spec, role)
    assert same_prior(
        intercept, pm.Normal.dist(mu=0.0 if center == 0 else center, sigma=float(intercept_sd))
    )
    assert same_prior(scale, pm.HalfNormal.dist(sigma=float(residual_sd)))
    assert actual_slope_sd == slope_sd
    assert same_prior(default_prior(spec, role), ordinary)
    if isinstance(spec, (fc.DichotomousIRT, fc.GPCM)) and role == "loading_magnitude":
        assert same_prior(default_prior(spec, role), pm.LogNormal.dist(mu=0.25, sigma=0.5))
    assert conditional_defaults(spec, role) == conditional
    if role.startswith("location_"):
        assert conditional["family"] == ("Normal" if role == "location_free" else "TruncatedNormal")
        assert conditional["bounds"] == (
            [0, None]
            if role == "location_positive"
            else [None, 0]
            if role == "location_negative"
            else None
        )


def test_numpy_anchor_metadata_and_repeated_preparation_keep_independent_records():
    import pandas as pd

    design = pd.DataFrame(
        dict(
            block_id=["b"] * 3,
            position=[1, 2, 3],
            statement_id=[10, 20, 30],
            trait=["A", "B", "C"],
            keying=[1, -1, 1],
            fix_var=[0.5] * 3,
        )
    )
    source = fc.FCInput(
        design,
        fc.ResponseTable(
            pd.DataFrame(
                dict(person_id=[1, 2], block_id=["b", "b"], response=[[1, 2, 3], [3, 2, 1]])
            ),
            format="block_long",
        ),
        model=fc.TIRT(loading_anchors={np.int64(10): np.float64(1.0)}),
    )
    first = fc.PreparedData.from_inputs(source)
    (first_loading,) = first.parameters.blocks_by_kind["loading"]
    prior = first_loading.priors["loading_magnitude"]
    same_configuration = rebind_prior(prior)
    assert same_prior(prior, same_configuration)
    second = fc.PreparedData.from_inputs(source)
    (second_loading,) = second.parameters.blocks_by_kind["loading"]
    assert same_prior(second_loading.priors["loading_magnitude"], prior)
    np.testing.assert_array_equal(
        second.design_dataset.statement_label, first.design_dataset.statement_label
    )
    assert source.model.loading_anchors[np.int64(10)] == 1.0


def test_reference_statements_are_immutable():
    labels = [np.int64(7), "7"]
    spec = fc.MGPPM(reference_statements=labels)
    labels.clear()
    assert spec.reference_statements == (7, "7")
    assert fc.TIRTRank(reference_statements={"b", "a"}).reference_statements == ("a", "b")
    assert fc.TwoPLRank(reference_statements=("b", "a")).reference_statements == ("b", "a")
    for invalid in ("abc", b"abc", {"a": 1}, (True,), (1.5,), ("",)):
        with pytest.raises((TypeError, ValueError), match="reference_statements"):
            fc.MGPPM(reference_statements=invalid)
