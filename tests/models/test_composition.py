"""Measurement models embedded in larger native graphs."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from pyfcirt.models.thurstonian.tirt import TIRTDistribution
from pyfcirt.runtime import model_runtime
from tests.factories.inputs import mixed_inputs, pair_input
from tests.factories.samples import labelled_point, supplied_posterior


@pytest.mark.parametrize("law", ["1PL", "2PL", "3PL", "4PL", "GPCM", "GGUM"])
def test_item_graph_prunes_zero_q_inputs_preserving_dense_values_and_gradients(law):
    from functools import partial

    import jax
    import jax.numpy as jnp
    import pandas as pd
    import xarray as xr

    import pyfcirt as fc

    spec = fc.DichotomousIRT(kind=law) if law.endswith("PL") else getattr(fc, law)()
    source = fc.ItemInput(
        pd.DataFrame(
            dict(
                item_id=["x", "x", "y", "y", "z"],
                trait=["A", "C", "B", "C", "D"],
                location_side=[1, 1, -1, 1, 1],
            )
        ),
        fc.ResponseTable(
            pd.DataFrame(
                dict(
                    person_id=[1, 1, 1, 2, 2, 2],
                    item_id=["x", "y", "z"] * 2,
                    response=[0, 1, 0, 1, 0, 1],
                )
            ),
            format="item_long",
        ),
        model=spec,
        categories=(0, 1) if law.endswith("PL") else (0, 1, 2),
    )
    model = fc.Model(fc.PreparedData.from_inputs(source))
    constant = model.prepared.design_dataset
    before = constant.copy(deep=True)
    values = {"theta": np.array([[0.1, -0.3, 0.2, 0.7], [0.5, 0.2, -0.1, -0.2]])}
    for layout in model.prepared.parameters.layouts.values():
        default = 1.2 if layout.kind == "loading" else 0.2
        if layout.kind == "upper_asymptote":
            default = 0.9
        value = np.where(np.isnan(layout.fixed), default, layout.fixed)
        if layout.kind == "location":
            value = np.where(
                np.isnan(layout.fixed),
                0.8 * layout.entry_data.orientation.values.reshape(layout.shape),
                layout.fixed,
            )
        values[layout.kind] = value
    point = labelled_point(model, values)
    xr.testing.assert_identical(model.prepared.design_dataset, before)

    def evaluate(theta, *, indices, kernel, parameters):
        return kernel(theta[..., indices], *parameters)

    for batch, response in zip(
        model.prepared.batches, model_runtime(model).bindings.responses, strict=True
    ):
        assert response.batch is batch
        # Resolve the item through its frozen unit, including unequal active counts.
        unit = response.batch.unit_index
        item = int(constant.unit_item.values[unit])
        active = np.flatnonzero(constant.item_q.values[item])
        assert batch.trait.shape[-1] == len(active)
        assert_allclose(response.batch.trait, np.broadcast_to(active, response.batch.trait.shape))
        aligned = model_runtime(model).bindings.evaluate_at(response.parameters, point)
        component = model.prepared.parameters.measurements[unit].specification.distribution
        full = {}
        uses = model.prepared.parameters.uses
        uses = uses.isel(parameter_use=np.flatnonzero(uses.unit_index.values == unit))
        for slot in batch.slots:
            selected = uses.key.values == slot.key
            entries = uses.entry_index.values[selected]
            positions = uses.slot_position.values[selected]
            shape = (
                (constant.sizes["trait"],)
                if slot.key in {"loading_magnitude", "location"}
                else slot.entry_index.shape[1:]
            )
            dense_values = np.zeros(shape)
            dense_values.flat[positions] = point[slot.kind].values.ravel()[entries]
            full[slot.key] = dense_values
        full = tuple(full[key] for key in component.parameter_keys)
        ability = jnp.asarray(point.theta.values[response.batch.person])

        sparse = partial(evaluate, indices=active, kernel=response.kernel, parameters=aligned)
        dense = partial(
            evaluate,
            indices=np.arange(4),
            parameters=full,
            kernel=component.kernel,
        )

        assert_allclose(sparse(ability), dense(ability), atol=1e-12)
        assert_allclose(jax.jacrev(sparse)(ability), jax.jacrev(dense)(ability), atol=1e-12)
        (density,) = model_runtime(model).bindings.evaluate_at(
            (pm.logp(response.distribution, response.batch.y),), point
        )
        expected = np.take_along_axis(
            np.asarray(dense(ability)), response.batch.y[:, None], axis=-1
        )
        assert_allclose(density, expected[:, 0], atol=1e-12)


def test_shared_latent_density_and_gradient_in_joint_response_time_model():
    with pm.Model() as model:
        latent = pm.Normal("latent", shape=2)
        response = TIRTDistribution.dist(
            pt.stack((latent[0], latent[1])),
            [1.2, 0.7],
            [0.0],
            statement_effect=[0.2, -0.1],
            residual_variance=[0.5, 0.5],
            link="probit",
        )
        model.register_rv(response, "response", observed=1)
        pm.LogNormal("rt", mu=2 - latent[0], sigma=0.3, observed=5.4)
    point = np.array([0.4, -0.2])
    contrast = 1.2 * point[0] - 0.7 * point[1] + 0.3
    expected = norm.logpdf(point).sum() + norm.logcdf(contrast)
    expected += norm.logpdf(np.log(5.4), 2 - point[0], 0.3) - np.log(5.4)
    assert_allclose(
        model.compile_logp(mode="FAST_COMPILE")({"latent": point}), expected, atol=1e-12
    )
    score = np.exp(norm.logpdf(contrast) - norm.logcdf(contrast))
    gradient = -point + score * np.array([1.2, -0.7])
    gradient[0] -= (np.log(5.4) - (2 - point[0])) / 0.3**2
    assert_allclose(
        model.compile_dlogp(mode="FAST_COMPILE")({"latent": point}), gradient, atol=1e-12
    )


def test_native_joint_prior_binds_batch_axes_and_preserves_correlated_event_gradient():
    from pyfcirt.models.priors import bind_prior, validate_prior

    mean = np.array([0.2, -0.3])
    covariance = np.array([[1.0, 0.4], [0.4, 0.7]])
    template = pm.MvNormal.dist(mu=mean, cov=covariance)
    validate_prior(template, role="coefficients", domain="real", shape=(2, 2))
    with pm.Model() as model:
        owned = bind_prior(template, name="coefficients", shape=(2, 2))
    point = np.array([[0.5, 0.1], [-0.2, 0.7]])
    delta = point - mean
    precision = np.linalg.inv(covariance)
    expected = -0.5 * np.einsum("ni,ij,nj->", delta, precision, delta)
    expected -= len(point) * (len(mean) * np.log(2 * np.pi) + np.linalg.slogdet(covariance)[1]) / 2
    assert owned.ndim == 2 and owned.owner.op.ndim_supp == 1
    assert_allclose(
        model.compile_logp(mode="FAST_COMPILE")({"coefficients": point}), expected, atol=1e-12
    )
    assert_allclose(
        model.compile_dlogp(mode="FAST_COMPILE")({"coefficients": point}),
        (-delta @ precision).ravel(),
        atol=1e-12,
    )


def test_ordinary_parameter_extension_reuses_preparation_graph_summary_and_scoring(monkeypatch):
    """A test-only statement shift changes only the declaration and response binding."""

    import pandas as pd

    import pyfcirt as fc
    from pyfcirt.models.mgppm import MGPPMDistribution
    from pyfcirt.models.specification import _normal_role, _Parameter

    monkeypatch.setattr(
        fc.MGPPM,
        "_parameters",
        (
            *fc.MGPPM._parameters,
            _Parameter(key="statement_shift", axes=("statement",), regression=True),
        ),
    )
    monkeypatch.setattr(
        fc.MGPPM, "defaults", {**fc.MGPPM.defaults, "statement_shift": _normal_role()}
    )
    original_bind = MGPPMDistribution.bind.__func__

    def bind(cls, spec, batch, *, ability, values):
        values = dict(values, intercept=values["intercept"] + values["statement_shift"])
        return original_bind(cls, spec, batch, ability=ability, values=values)

    monkeypatch.setattr(MGPPMDistribution, "bind", classmethod(bind))
    source = pair_input()
    model = fc.Model(fc.PreparedData.from_inputs(source))
    layout = model.prepared.parameters.layouts["statement_shift"]
    assert layout.dims == ("statement_shift_id",) and layout.shape == (2,)
    np.testing.assert_array_equal(layout.free_flat, [0, 1])
    assert np.isnan(layout.fixed).all()
    model.add_regressions(
        "fc.statement_shift ~ 1", statement_data=pd.DataFrame({"statement_id": ["a", "b"]})
    )
    assert model.prepared.parameters.regressions[0].targets[0].kind == layout.kind
    model.set_priors({"fc.statement_shift": pm.Normal.dist(sigma=0.4)})
    assert not model.prepared.parameters.regressions
    point = labelled_point(
        model,
        {
            "population_mean": [[0.0, 0.0]],
            "covariance": np.eye(2),
            "loading": [1.0, 1.0],
            "statement_intercept": [0.0, 0.3],
            "statement_shift": [0.15, -0.2],
            "theta": [[0.4, -0.1]],
        },
    )
    response = model_runtime(model).bindings.responses[0]
    node = response.distribution.owner
    (actual,) = model_runtime(model).bindings.evaluate_at(node.op.dist_params(node), point)
    scores = response.batch.events.scores
    utility = np.array([0.4, -0.1]) - np.array([0.0, 0.3]) - np.array([0.15, -0.2])
    logits = scores @ utility
    expected = logits - np.logaddexp.reduce(logits)
    assert_allclose(actual, expected[None, response.batch.category_order], atol=1e-12)
    supplied_posterior(model, point, inference_method="mcmc", draws=range(12))
    snapshot = fc.parameter_point(model, include_person=False)
    assert_allclose(snapshot[layout.kind], point[layout.kind])
    table = fc.coef(model, var_names=["statement_shift"], kind="stats")
    assert len(table) == 2
    assert_allclose(table["mean"], [0.15, -0.2])
    scored = fc.score_model(model, source.responses)
    assert_allclose(scored.idata["fixed_parameters"][layout.kind], point[layout.kind])
    assert scored.build()[layout.kind] not in scored.build().free_RVs


def test_heterogeneous_gaussian_rank_shares_theta_and_has_distinct_evaluation_events():
    from dataclasses import replace

    import pandas as pd
    from pytensor.graph.traversal import ancestors

    import pyfcirt as fc

    forced_choice, items = mixed_inputs()
    design = forced_choice.design
    rank_statements = ["rank_a", "rank_b", "rank_c"]
    forced_choice = replace(
        forced_choice,
        design={
            "traits": {**design["traits"], "A": [*design["traits"]["A"], *rank_statements]},
            "blocks": {**design["blocks"], "gaussian_rank": rank_statements},
            "keying": {**design["keying"], "rank_b": -1},
        },
        responses=fc.ResponseTable(
            pd.concat(
                [
                    forced_choice.responses.frame,
                    pd.DataFrame(
                        {
                            "person_id": [1, 2],
                            "block_id": ["gaussian_rank"] * 2,
                            "response": [[1, 3, 2], [2, 1, 3]],
                        }
                    ),
                ],
                ignore_index=True,
            ),
            format="block_long",
        ),
        blocks={
            **forced_choice.blocks,
            "gaussian_rank": {"model": fc.TIRTRank(loading_anchors={"rank_a": 1.0})},
        },
    )
    model = fc.Model(fc.PreparedData.from_inputs((forced_choice, items)))
    calibration = model.build()
    bindings = model_runtime(model).bindings
    assert {type(m.specification).__name__ for m in bindings.prepared.parameters.measurements} >= {
        "MGPPM",
        "TIRTRank",
        "DichotomousIRT",
        "GPCM",
    }
    assert [rv.name for rv in calibration.free_RVs].count("theta") == 1
    assert all(
        calibration["theta"] in ancestors([response.distribution])
        for response in bindings.responses
    )
    rank_responses = [response for response in bindings.responses if response.augmentation]
    (rank_response,) = rank_responses
    contrasts, indicator = rank_response.augmentation
    assert not calibration.potentials
    assert indicator in calibration.observed_RVs
    assert contrasts in calibration.free_RVs
    assert contrasts in ancestors([indicator])
    assert np.isfinite(
        calibration.compile_logp(mode="JAX")(calibration.initial_point(random_seed=146))
    )

    evaluation = bindings.evaluation()
    assert evaluation.model is not calibration and not evaluation.model.potentials
    assert [rv.name for rv in evaluation.model.free_RVs].count("theta") == 1
    forward_rank = next(
        response for response in evaluation.responses if response.batch is rank_response.batch
    )
    assert not forward_rank.augmentation and not forward_rank.parameters
    assert indicator.name not in evaluation.model.named_vars
    assert contrasts.name not in evaluation.model.named_vars
    assert forward_rank.distribution.name == rank_response.batch.response_name
    assert contrasts.name not in {node.name for node in ancestors([forward_rank.distribution])}
    assert all(
        response.distribution in evaluation.model.observed_RVs for response in evaluation.responses
    )
    assert all(
        evaluation.model["theta"] in ancestors([response.distribution])
        and calibration["theta"] not in ancestors([response.distribution])
        for response in evaluation.responses
    )
