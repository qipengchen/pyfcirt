"""Independent new-person models with point or posterior calibration priors."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import xarray as xr

from pyfcirt.analysis.inputs import read_parameter_point, sample_source
from pyfcirt.data.prepare import Calibration, IncomingEvidence, PreparedData, prepare_scoring
from pyfcirt.models.assembly import ModelGraph
from pyfcirt.runtime import POSTERIOR_CALIBRATION, RuntimeOwner, model_runtime
from pyfcirt.scoring.approximation import PosteriorApproximation


def posterior_approximation(
    model: RuntimeOwner,
    *,
    var_names=None,
    joint: bool | None = None,
    method="auto",
    components=(2, 3),
    random_seed=None,
    transforms=None,
):
    """Fit a calibration prior, pooling the automatic selection by default."""

    if joint is not None and not isinstance(joint, bool):
        raise TypeError("joint must be a bool or None")
    if joint and var_names is not None:
        raise ValueError("joint=True requires automatic selection; omit var_names")
    runtime = model_runtime(model)
    state = runtime.calibration_state()
    if runtime.posterior_calibrated and state.incoming is None:
        if var_names is None:
            raise ValueError("Supply explicit var_names when continuing a restored scoring round")
        if model.prepared.calibration.requires_transforms and transforms is None:
            raise ValueError("Supply transforms again or pass {} to reset to native defaults")
    previous = state.incoming
    if joint is None:
        joint = var_names is None and previous is None
    if var_names is None and previous is not None:
        var_names = previous.groups
        if transforms is None:
            transforms = {name: previous.transforms[name] for name in previous.transform_overrides}
    bindings = state.bindings
    native, dependencies = bindings.calibration_source()
    source = sample_source(model, state.fixed)
    posterior = source.posterior
    if var_names is None:
        var_names = bindings.calibration_groups(native, dependencies)
        if not var_names:
            raise ValueError("No supported free shared calibration variables")
        names = {name for group in var_names.values() for name in group}
        if missing := names - posterior.data_vars.keys():
            raise ValueError(
                f"Missing calibration draws for {sorted(missing)}. "
                "Use Model.fit(retain_calibration=True) when fitting the initial calibration."
            )
    if joint:
        var_names = {"joint": tuple(name for group in var_names.values() for name in group)}
    approximation = PosteriorApproximation.from_native(
        posterior,
        model=native,
        var_names=var_names,
        method=method,
        components=components,
        random_seed=random_seed,
        transforms=transforms,
        eligible=set().union(*dependencies.values()),
        fixed=model.prepared.intervention_values,
    )
    finals, free = bindings.calibration_complement(native, dependencies, approximation.var_names)
    point = read_parameter_point(source, names=sorted(finals))
    fixed = state.fixed
    if fixed is not None:
        free -= fixed.data_vars.keys()
    if missing := free - posterior.data_vars.keys():
        raise ValueError(f"Missing calibration draws to fix native RV {min(missing)!r}")
    means = {name: posterior[name].mean(("chain", "draw"), skipna=False) for name in sorted(free)}
    return replace(
        approximation,
        evidence_people=state.people,
        evidence_batches=state.batches,
        design_identity=model.prepared.calibration_identity,
        coordinate_identity=state.coordinate_identity,
        strength_coordinates=bindings.strength_coordinates(model.prepared),
        fixed_parameters=xr.merge(
            (point, fixed if fixed is not None else xr.Dataset(), means),
            compat="equals",
            join="exact",
            combine_attrs="override",
        ),
    )


def prepare_scoring_model(
    reference: RuntimeOwner,
    new_responses,
    *,
    format: str | None,
    person_data: pd.DataFrame | None,
    administration,
    parameters: xr.Dataset | None,
    calibration: str,
    approximation: PosteriorApproximation | None,
) -> tuple[PreparedData, PosteriorApproximation | None]:
    """Resolve the calibration law and prepare the new cohort for independent scoring."""
    if not isinstance(reference, RuntimeOwner):
        raise TypeError("The scoring reference must be a Model")
    excluded_people = frozenset()
    if calibration == "point":
        if approximation is not None:
            raise ValueError("approximation requires posterior calibration")
        if parameters is not None:
            fixed, point_source = parameters, "explicit_parameters"
        else:
            runtime = model_runtime(reference)
            fixed = runtime.scoring_point_reference()
            if fixed is not None:
                point_source = "fixed_parameters"
            else:
                fixed = read_parameter_point(
                    sample_source(reference, runtime.fixed_reference), include_person=False
                )
                point_source = "posterior_mean"
        conditioning = Calibration(fixed, "fixed_final_point", point_source)
    elif calibration == "posterior":
        if parameters is not None:
            raise ValueError("parameters cannot be supplied with posterior calibration")
        if approximation is None:
            approximation = posterior_approximation(reference)
            # The fit already used this design, native coordinates and committed evidence.
            excluded_people = approximation.evidence_people
        else:
            if not isinstance(approximation, PosteriorApproximation):
                raise TypeError("Posterior scoring requires a runtime PosteriorApproximation")
            if approximation.design_identity != reference.prepared.calibration_identity:
                raise ValueError("Approximation belongs to a different calibration design")
            if approximation.coordinate_identity != ModelGraph.calibration_coordinates(
                reference.prepared
            ) or approximation.strength_coordinates != ModelGraph.strength_coordinates(
                reference.prepared
            ):
                raise ValueError("Approximation requires matching native calibration coordinates")
            excluded_people = model_runtime(reference).scoring_exclusions(approximation)
        fixed = approximation.fixed_parameters
        conditioning = Calibration(
            fixed,
            POSTERIOR_CALIBRATION,
            incoming=IncomingEvidence(
                approximation.fit_id, excluded_people, approximation.evidence_batches
            ),
            requires_transforms=bool(approximation.transform_overrides),
        )
    else:
        raise ValueError("calibration must be 'point' or 'posterior'")
    state = prepare_scoring(
        reference.prepared,
        new_responses,
        format=format,
        calibration=conditioning,
        partial=approximation is not None,
        excluded_people=excluded_people,
        person_data=person_data,
        administration=administration,
    )
    return state, approximation
