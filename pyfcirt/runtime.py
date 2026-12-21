"""Persistent prepared state, native graph lifetime and atomic result publication."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import xarray as xr

from pyfcirt.analysis.publication import (
    calibration_attrs,
    finalize_samples,
    prepare_outputs,
    replace_configuration_metadata,
    validate_attached_samples,
)
from pyfcirt.analysis.samples import inference_method, posterior_samples
from pyfcirt.data.prepare import IncomingEvidence, PreparedData
from pyfcirt.models.assembly import ModelGraph
from pyfcirt.models.priors import PriorPreparation

if TYPE_CHECKING:
    import pandas as pd

    from pyfcirt.scoring.approximation import PosteriorApproximation


POSTERIOR_CALIBRATION = "parameter_kind_posterior_approximation"
CALIBRATION_COORDINATES = "calibration_coordinate_identity"
_EVIDENCE_DIMS = {"people": "evidence_person", "batches": "evidence_batch"}


def posterior_calibrated(prepared: PreparedData) -> bool:
    calibration = prepared.calibration
    return calibration is not None and calibration.uncertainty == POSTERIOR_CALIBRATION


def _checked_evidence_ids(
    people, batches, *, committed=None
) -> tuple[frozenset[str], frozenset[str]]:
    if not people or not batches:
        raise ValueError("calibration_evidence must track both people and batches")
    for name, values in (("people", people), ("batches", batches)):
        if any(not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key) for key in values):
            raise ValueError(
                f"calibration_evidence has different incoming evidence: invalid {name} identities"
            )
    person_ids, batch_ids = frozenset(people), frozenset(batches)
    if len(person_ids) != len(people) or len(batch_ids) != len(batches):
        raise ValueError("calibration_evidence has duplicate identities")
    if committed is not None:
        known_people, known_batches = committed
        if not (known_people <= person_ids and known_batches <= batch_ids):
            raise ValueError("Approximation omits evidence already committed by the reference")
    if len(batch_ids) > len(person_ids):
        raise ValueError("calibration_evidence requires at least one person per batch")
    return person_ids, batch_ids


def _read_evidence(group, fit_id, prepared) -> IncomingEvidence:
    if not isinstance(fit_id, str) or not re.fullmatch("[0-9a-f]{32}", fit_id):
        raise ValueError("calibration_evidence requires a valid incoming approximation identity")
    for name, dim in _EVIDENCE_DIMS.items():
        if name not in group.data_vars or group[name].dims != (dim,):
            raise ValueError(f"calibration_evidence requires valid {name} identities")
    people, batches = _checked_evidence_ids(
        group["people"].values.tolist(), group["batches"].values.tolist()
    )
    if people & prepared.observed_person_keys or prepared.scoring_batch_identity in batches:
        raise ValueError("calibration_evidence overlaps the current observed batch")
    return IncomingEvidence(fit_id, people, batches)


def _evidence_dataset(incoming: IncomingEvidence) -> xr.Dataset:
    return xr.Dataset(
        {
            name: (dim, np.asarray(sorted(getattr(incoming, name)), dtype=str))
            for name, dim in _EVIDENCE_DIMS.items()
        },
        attrs={"incoming_approximation_id": incoming.fit_id},
    )


@dataclass(frozen=True)
class CalibrationState:
    """The verified reference for fitting a new runtime calibration prior."""

    incoming: PosteriorApproximation | None
    people: frozenset[str]
    batches: frozenset[str]
    coordinate_identity: str
    bindings: ModelGraph
    fixed: xr.Dataset | None


class ModelRuntime:
    """Own one configuration, its lazy graph and the last complete result tree."""

    def __init__(self, approximation: PosteriorApproximation | None = None):
        self._prepared: PreparedData | None = None
        self._idata = xr.DataTree()
        self._built: ModelGraph | None = None
        self._calibration_prior = approximation
        self._incoming: IncomingEvidence | None = None
        self._person_data: pd.DataFrame | None = None

    @property
    def is_prepared(self) -> bool:
        return self._prepared is not None

    @property
    def prepared(self) -> PreparedData:
        if self._prepared is None:
            raise ValueError("Prepare the model's data first")
        return self._prepared

    @property
    def idata(self) -> xr.DataTree:
        return self._idata

    @property
    def person_data(self) -> pd.DataFrame | None:
        return self._person_data

    def install_prepared(self, prepared: PreparedData, person_data: pd.DataFrame | None) -> None:
        groups = dict(prepared.result_metadata)
        calibration = prepared.calibration
        incoming = None
        if (prior := self.calibration_prior) is not None:
            if not posterior_calibrated(prepared) or calibration.incoming is None:
                raise ValueError("Posterior calibration requires incoming evidence")
            incoming = calibration.incoming
            if incoming != IncomingEvidence(
                prior.fit_id, prior.evidence_people, prior.evidence_batches
            ):
                raise ValueError("Prepared calibration uses a different incoming approximation")
            groups["calibration_evidence"] = _evidence_dataset(incoming)
        tree = xr.DataTree.from_dict(groups)
        tree.attrs.update(calibration_attrs(prepared))
        people = None if person_data is None else person_data.copy(deep=True)
        self._prepared, self._idata, self._person_data, self._incoming = (
            prepared,
            tree,
            people,
            incoming,
        )

    def require_mutable(self) -> None:
        if (
            self.calibration_prior is not None
            or self.fixed_reference is not None
            or any(name in self.idata for name in ("posterior", "estimates"))
        ):
            raise ValueError("Complete model declarations before fitting or attaching samples")

    def update_parameters(self, prepare, declarations, **options) -> None:
        """Scope prior bindings to one candidate and swap only a complete configuration."""
        self.require_mutable()
        with PriorPreparation():
            candidate = prepare(self.prepared, declarations, **options)
        tree = replace_configuration_metadata(self.idata, self.prepared, candidate)
        self._prepared, self._idata, self._built = candidate, tree, None

    @property
    def calibration_prior(self) -> PosteriorApproximation | None:
        return self._calibration_prior

    @property
    def bindings(self) -> ModelGraph:
        """Return the lazy graph for analysis regardless of prior availability."""
        if self._built is None:
            self._built = ModelGraph.build(self.prepared, approximation=self.calibration_prior)
        return self._built

    @property
    def posterior_calibrated(self) -> bool:
        return posterior_calibrated(self.prepared)

    @property
    def fixed_reference(self) -> xr.Dataset | None:
        """Use the prepared point or an externally supplied reference for analysis."""
        if (fixed := self.prepared.fixed_parameters) is not None:
            return fixed
        if (group := self.idata.get("fixed_parameters")) is not None:
            return group.dataset
        return None

    @property
    def point_calibrated(self) -> bool:
        return self.scoring_point_reference() is not None

    def scoring_point_reference(self) -> xr.Dataset | None:
        """Return the reusable fixed scoring point, if the reference has one."""
        return None if self.posterior_calibrated else self.fixed_reference

    def prior_conditioning(self) -> str:
        """Report the runtime prior and require it for a reconstructed scoring round."""
        if self.calibration_prior is not None:
            return POSTERIOR_CALIBRATION
        if self.posterior_calibrated:
            raise ValueError(
                "This scoring round requires its original incoming approximation. "
                "Reconstruct the round with that prior before executing it."
            )
        return "fixed_parameters" if self.prepared.fixed_parameters is not None else "full prior"

    def fit_bindings(self, overwrite: bool) -> ModelGraph:
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be boolean")
        if self.prepared.observations.purpose != "observed":
            raise ValueError("Generate real responses before fitting a generation schedule")
        if "posterior" in self.idata and not overwrite:
            raise ValueError("A posterior already exists; pass overwrite=True to replace it")
        self.prior_conditioning()
        return self.bindings

    def _checked_incoming(self, idata, *, assume_same_batch) -> IncomingEvidence | None:
        prepared = self.prepared
        calibration = prepared.calibration
        mode = None if calibration is None else calibration.uncertainty
        group = idata.get("calibration_evidence")
        if (
            "calibration_uncertainty" in idata.attrs
            and idata.attrs["calibration_uncertainty"] != mode
        ):
            raise ValueError("Samples use a different calibration mode")
        if not self.posterior_calibrated:
            if group is not None:
                raise ValueError("calibration_evidence requires posterior calibration")
            return None

        expected = self._incoming or calibration.incoming
        fit_id = None if group is None else group.attrs.get("incoming_approximation_id")
        if fit_id is not None and expected is not None and fit_id != expected.fit_id:
            raise ValueError("Scoring samples used a different incoming approximation")
        if self.calibration_prior is not None:
            if (
                idata.attrs.get("scoring_batch_identity") is None or fit_id is None
            ) and not assume_same_batch:
                raise ValueError(
                    "Scoring samples lack a batch or incoming approximation identity; use "
                    "assume_same_batch=True only when both match"
                )
            if group is None:
                return expected
            if fit_id is None:
                fit_id = expected.fit_id
        if group is None:
            raise ValueError("Recursive scoring samples require the calibration_evidence group")
        incoming = _read_evidence(group, fit_id, prepared)
        if expected is not None and incoming != expected:
            raise ValueError("calibration_evidence contains different incoming evidence")
        return incoming

    def checked_samples(
        self, idata: xr.DataTree, *, assume_same_batch: bool = False, detach: bool = False
    ) -> tuple[xr.Dataset, IncomingEvidence | None]:
        """Check external sample and calibration identities before use or installation."""
        if idata is self.idata:
            return posterior_samples(idata), self._incoming
        prepared = self.prepared
        fixed = prepared.result_metadata.get("fixed_parameters")
        posterior = validate_attached_samples(prepared, idata, fixed=fixed, detach=detach)
        if "fixed_parameters" in idata and (
            fixed is None or not fixed.equals(idata["fixed_parameters"].dataset)
        ):
            raise ValueError("Samples use a different fixed calibration snapshot")
        identity = idata.attrs.get("scoring_batch_identity")
        if identity is not None and (
            not isinstance(identity, str) or identity != prepared.scoring_batch_identity
        ):
            raise ValueError("Samples belong to a different prepared response batch")
        return posterior, self._checked_incoming(idata, assume_same_batch=assume_same_batch)

    def attach_samples(self, idata: xr.DataTree, *, assume_same_batch: bool = False) -> None:
        if not isinstance(assume_same_batch, bool):
            raise TypeError("assume_same_batch must be boolean")
        if "posterior" in self.idata:
            raise ValueError("This model already has samples; create a fresh Model")
        posterior, incoming = self.checked_samples(
            idata, assume_same_batch=assume_same_batch, detach=True
        )
        attrs = {
            key: value
            for key, value in idata.attrs.items()
            if key.startswith("sampling_") or key == "sampling"
        }
        coordinates = idata.attrs.get(CALIBRATION_COORDINATES)
        if CALIBRATION_COORDINATES not in idata.attrs and assume_same_batch:
            coordinates = ModelGraph.calibration_coordinates(self.prepared)
        attrs.update(
            inference_method=inference_method(idata),
            posterior_run_id=idata.attrs.get("posterior_run_id") or uuid4().hex,
        )
        tree = finalize_samples(
            self.prepared,
            self.idata,
            idata,
            sampling_attrs=attrs,
            evidence=None if incoming is None else _evidence_dataset(incoming),
            attached_posterior=posterior,
            posterior_batch_verified=assume_same_batch
            or idata.attrs.get("scoring_batch_identity") is not None,
        )
        if coordinates is None:
            tree.attrs.pop(CALIBRATION_COORDINATES, None)
        else:
            tree.attrs[CALIBRATION_COORDINATES] = coordinates
        self._idata, self._incoming = tree, incoming

    def publish_outputs(self, groups=None, **options) -> None:
        self._idata = prepare_outputs(self.prepared, self.idata, groups, **options)

    def publish_samples(self, sampled, *, candidate: PreparedData, sampling_attrs) -> xr.DataTree:
        if self.prepared is not candidate:
            raise ValueError("Model configuration changed during sampling")
        self._idata = finalize_samples(
            candidate,
            self.idata,
            sampled,
            sampling_attrs={
                **sampling_attrs,
                CALIBRATION_COORDINATES: ModelGraph.calibration_coordinates(candidate),
            },
            evidence=None if self._incoming is None else _evidence_dataset(self._incoming),
        )
        return self.idata

    def _committed_evidence(self) -> tuple[frozenset[str], frozenset[str]]:
        people, batches = frozenset(), frozenset()
        if self._incoming is not None:
            people, batches = self._incoming.people, self._incoming.batches
        elif self.posterior_calibrated:
            raise ValueError("Restore calibration_evidence before continuing recursive scoring")
        if "posterior" in self.idata and (observed := self.prepared.observed_person_keys):
            batch = self.prepared.scoring_batch_identity
            if self.idata.attrs.get("scoring_batch_identity") != batch:
                raise ValueError(
                    "Posterior samples lack a verified batch identity for observed evidence; "
                    "recreate the model and attach_samples(..., assume_same_batch=True) "
                    "only when the samples used these prepared answers and predictors"
                )
            return people | observed, batches | {batch}
        return people, batches

    def calibration_state(self) -> CalibrationState:
        """Resolve the native reference, fixed values and committed evidence for scoring."""
        people, batches = self._committed_evidence()
        coordinates = ModelGraph.calibration_coordinates(self.prepared)
        if coordinates != self.idata.attrs.get(CALIBRATION_COORDINATES):
            raise ValueError("Posterior draws require matching native calibration coordinates")
        return CalibrationState(
            incoming=self.calibration_prior,
            people=people,
            batches=batches,
            coordinate_identity=coordinates,
            bindings=self.bindings,
            fixed=self.fixed_reference,
        )

    def scoring_exclusions(self, approximation: PosteriorApproximation) -> frozenset[str]:
        """Return the verified incoming respondent IDs for new data preparation."""
        people, batches = approximation.evidence_people, approximation.evidence_batches
        if not isinstance(people, frozenset) or not isinstance(batches, frozenset):
            raise ValueError("Approximation requires immutable person and batch identities")
        people, _ = _checked_evidence_ids(people, batches, committed=self._committed_evidence())
        return people

    def sampling_names(self, var_names=None) -> list[str]:
        """Select outputs and retain final calibration parameters needed by consumers."""
        if isinstance(var_names, str):
            raise TypeError("var_names must be a sequence of variable names")
        selected = self.bindings.sampling_names() if var_names is None else list(var_names)
        if (approximation := self.calibration_prior) is not None:
            selected.extend(name for name in approximation.var_names if name not in selected)
        return selected

    def final_sampling_names(self, var_names=None) -> list[str]:
        """Apply the prepared final-node storage policy for specialized samplers."""
        selected = self.sampling_names(var_names)
        required = {"theta"} | {
            layout.kind
            for layout in self.prepared.parameters.layouts.values()
            if len(layout.free_flat) and layout.point_parameter
        }
        if (fixed := self.prepared.fixed_parameters) is not None:
            required -= fixed.data_vars.keys()
        if missing := required - set(selected):
            raise ValueError(f"Missing required final storage nodes: {sorted(missing)}")
        return selected


class RuntimeOwner:
    """Read-only public projections of the composed runtime."""

    _runtime: ModelRuntime

    @property
    def prepared(self) -> PreparedData:
        return self._runtime.prepared

    @property
    def idata(self) -> xr.DataTree:
        return self._runtime.idata


def model_runtime(owner: RuntimeOwner) -> ModelRuntime:
    if not isinstance(owner, RuntimeOwner):
        raise TypeError("Analysis requires the matching Model and its prepared data")
    return owner._runtime
