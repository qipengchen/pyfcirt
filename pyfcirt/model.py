"""Runtime preparation and one native graph, separate from persisted result arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self
from uuid import uuid4

import jax
import numpy as np
import pymc as pm
import xarray as xr

from pyfcirt import simulation
from pyfcirt.analysis import (
    checks,
    description,
    dif,
    information,
    prediction,
    reliability,
    summary,
    traits,
)
from pyfcirt.analysis.output import (
    POSTERIOR_DEPENDENT_GROUPS,
    finalize_samples,
    parameter_point,
    posterior_samples,
    prepare_outputs,
    replace_output_groups,
    validate_attached_samples,
)
from pyfcirt.covariates.specification import dif_declarations, regression_declarations
from pyfcirt.data import generation, regressions
from pyfcirt.data.inputs import (
    ComparisonColumn,
    FCInput,
    ItemInput,
    ResponseTable,
)
from pyfcirt.data.prepare import PreparedData, prepare_priors, prepare_regressions
from pyfcirt.models.assembly import ModelGraph
from pyfcirt.models.population import population_output_attrs
from pyfcirt.models.priors import PriorPreparation
from pyfcirt.models.specification import PopulationSpec
from pyfcirt.scoring import scoring

if TYPE_CHECKING:
    import pandas as pd
    from pymc.util import RandomState
    from pytensor.tensor.variable import TensorVariable

    from pyfcirt.analysis.dif import DIFContrasts, DIFProfile
    from pyfcirt.covariates.specification import Regression, RegressionOptions
    from pyfcirt.scoring.approximation import PosteriorApproximation


_EVIDENCE_DIMS = {"people": "evidence_person", "batches": "evidence_batch"}


def _checked_evidence_ids(people, batches) -> tuple[frozenset[str], frozenset[str]]:
    for name, values in (("people", people), ("batches", batches)):
        if any(not isinstance(key, str) or not key for key in values):
            raise ValueError(f"calibration_evidence requires valid {name} identities")
    if bool(people) != bool(batches):
        raise ValueError("calibration_evidence must track both people and batches")
    return frozenset(people), frozenset(batches)


def _read_evidence(evidence: xr.DataTree) -> tuple[frozenset[str], frozenset[str]]:
    for name, dim in _EVIDENCE_DIMS.items():
        if name not in evidence or evidence[name].dims != (dim,):
            raise ValueError(f"calibration_evidence requires valid {name} identities")
    return _checked_evidence_ids(
        evidence["people"].values.tolist(), evidence["batches"].values.tolist()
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


class Model:
    """Own runtime preparation and build its native graph only when requested.

    Register response tables and prepare them together once. Existing
    ``PreparedData`` are reused.
    A different design or new respondents belong to another Model.
    Posterior arrays and computed results live only in ``idata``. Graph objects
    and evaluation caches are runtime conveniences and are never serialized.
    """

    def __init__(
        self,
        prepared: PreparedData
        | FCInput
        | ItemInput
        | tuple[FCInput | ItemInput, ...]
        | None = None,
        *,
        marginal_correlation: bool | None = None,
        _approximation=None,
    ):
        self._pending_inputs: dict[type[FCInput] | type[ItemInput], FCInput | ItemInput] = {}
        self._pending_population: tuple[PopulationSpec, pd.DataFrame | None] | None = None
        self._person_data: pd.DataFrame | None = None
        self._prepared = None
        self._built = None
        self._calibration_prior = _approximation
        if prepared is not None:
            self.prepare(prepared, marginal_correlation=marginal_correlation)
        elif marginal_correlation is not None or _approximation is not None:
            raise ValueError("Pass prepared inputs with constructor options, or use prepare()")
        else:
            self._idata = xr.DataTree()

    @property
    def prepared(self) -> PreparedData:
        if self._prepared is None:
            raise ValueError("Prepare the model's data first")
        return self._prepared

    def prepare(
        self,
        inputs: PreparedData | FCInput | ItemInput | tuple[FCInput | ItemInput, ...] | None = None,
        *,
        marginal_correlation: bool | None = None,
        **preparation_options: Any,
    ) -> Self:
        """Prepare the model's response design and population.

        Args:
            inputs: Prepared inputs or response declarations. None uses registered tables.
            marginal_correlation: Include marginal trait correlation among graph outputs.
            **preparation_options: Options for PreparedData.from_inputs.

        Returns:
            This model with its prepared data and initial result metadata.

        Raises:
            TypeError: Preparation options conflict with registered or prepared inputs.
            ValueError: The model is already prepared or its declarations are invalid.
        """
        if self._prepared is not None:
            raise ValueError(
                "This model is already prepared; create a new Model for different data"
            )
        if inputs is None:
            if not self._pending_inputs:
                raise ValueError("Add response tables or pass input declarations to prepare()")
            inputs = tuple(self._pending_inputs.values())
        elif self._pending_inputs:
            raise ValueError("Call prepare() without inputs after adding response tables")
        if self._pending_population is not None:
            population, registered_people = self._pending_population
            if "population" in preparation_options or (
                registered_people is not None and "person_data" in preparation_options
            ):
                raise TypeError(
                    "Supply each population option to set_population() or prepare() once"
                )
            preparation_options["population"] = population
            if registered_people is not None:
                preparation_options["person_data"] = registered_people
        person_data = preparation_options.get("person_data")
        if isinstance(inputs, PreparedData):
            if preparation_options:
                raise TypeError("Pass preparation options with input declarations")
            prepared = inputs
        else:
            prepared = PreparedData.from_inputs(inputs, **preparation_options)
        if marginal_correlation is not None:
            prepared = prepare_regressions(prepared, marginal_correlation=marginal_correlation)
        groups = dict(prepared.result_metadata)
        if (approximation := self._calibration_prior) is not None:
            groups["calibration_evidence"] = xr.Dataset(
                {
                    name: (_EVIDENCE_DIMS[name], np.asarray(sorted(ids), dtype=str))
                    for name, ids in (
                        ("people", approximation.evidence_people),
                        ("batches", approximation.evidence_batches),
                    )
                },
                attrs={"incoming_approximation_id": approximation.fit_id},
            )
        idata = xr.DataTree.from_dict(groups)
        if (calibration := prepared.calibration) is not None:
            if calibration.uncertainty is not None:
                idata.attrs["calibration_uncertainty"] = calibration.uncertainty
            if calibration.point_source is not None:
                idata.attrs["point_source"] = calibration.point_source
        person_snapshot = None if person_data is None else person_data.copy(deep=True)
        self._output_attrs = population_output_attrs(len(prepared.cohort.people))
        self._idata, self._prepared, self._person_data = idata, prepared, person_snapshot
        self._pending_inputs.clear()
        self._pending_population = None
        return self

    def _add_input(self, declaration: FCInput | ItemInput) -> Self:
        if self._prepared is not None:
            raise ValueError(
                "This model is already prepared; create a new Model for different data"
            )
        self._pending_inputs[type(declaration)] = declaration
        return self

    def add_fc(
        self,
        design: pd.DataFrame | str | Mapping,
        responses: pd.DataFrame,
        *,
        format: str,
        person_id_column: str | int | None = None,
        comparison_columns: tuple[ComparisonColumn, ...] = (),
        **input_options,
    ) -> Self:
        """Add or replace the forced-choice tables before preparation.

        ``format`` specifies the table layout. ``response_format`` is an
        FCInput option that specifies the questionnaire task.
        """
        table = ResponseTable(
            responses,
            format=format,
            person_id_column=person_id_column,
            comparison_columns=comparison_columns,
        )
        return self._add_input(FCInput(design, table, **input_options))

    def set_population(
        self,
        *,
        group: str | None = None,
        reference_group: str | int | None = None,
        person_data: pd.DataFrame | None = None,
        theta_residual_scale: Literal["unit", "group"] | None = None,
        theta_correlation: Literal["group", "shared"] = "group",
        regression_by_group: bool = False,
        priors: Mapping[str, TensorVariable] | None = None,
    ) -> Self:
        """Register a population and optional respondent table before preparation."""
        if self._prepared is not None:
            raise ValueError("Set the population before preparing the model")
        population = PopulationSpec(
            group=group,
            reference_group=reference_group,
            theta_residual_scale=theta_residual_scale,
            theta_correlation=theta_correlation,
            regression_by_group=regression_by_group,
            priors=priors,
        )
        self._pending_population = population, person_data
        return self

    def add_items(
        self,
        design: pd.DataFrame | str | Mapping,
        responses: pd.DataFrame,
        *,
        format: str,
        person_id_column: str | int | None = None,
        **input_options,
    ) -> Self:
        """Add or replace the individual-item tables before preparation."""
        table = ResponseTable(responses, format=format, person_id_column=person_id_column)
        return self._add_input(ItemInput(design, table, **input_options))

    @property
    def idata(self) -> xr.DataTree:
        return self._idata

    def _require_mutable(self):
        if (
            self._calibration_prior is not None
            or model_runtime(self).fixed_reference is not None
            or any(name in self.idata for name in ("posterior", "estimates"))
        ):
            raise ValueError("Complete model declarations before fitting or attaching samples")

    def attach_samples(self, idata: xr.DataTree, *, assume_same_batch: bool = False) -> None:
        """Attach samples, optionally affirming the untagged batch and incoming prior."""
        if not isinstance(assume_same_batch, bool):
            raise TypeError("assume_same_batch must be boolean")
        if "posterior" in self.idata:
            raise ValueError("This model already has samples; create a fresh Model")
        runtime = model_runtime(self)
        posterior = runtime.checked_samples(idata, assume_same_batch=assume_same_batch)
        # Saved predictions/checks may describe different response data. Attach
        # posterior draws and sampler statistics; evaluate analyses on this model.
        attrs = dict(self.idata.attrs)
        attrs.update(
            {
                key: value
                for key, value in idata.attrs.items()
                if key.startswith("sampling_") or key == "sampling"
            }
        )
        coordinates = scoring.CALIBRATION_COORDINATES
        if coordinates in idata.attrs:
            attrs[coordinates] = idata.attrs[coordinates]
        elif assume_same_batch:
            attrs[coordinates] = ModelGraph.calibration_coordinates(self.prepared)
        attrs.update(
            inference_method=idata.attrs.get("inference_method", "mcmc"),
            posterior_run_id=idata.attrs.get("posterior_run_id") or uuid4().hex,
        )
        runtime.publish_outputs(
            {
                name: idata[name].to_dataset()
                for name in ("sample_stats", "calibration_evidence")
                if name in idata and (name == "sample_stats" or name not in self.idata)
            },
            attrs=attrs,
            verified_posterior=posterior,
            posterior_batch_verified=(
                assume_same_batch or idata.attrs.get("scoring_batch_identity") is not None
            ),
        )

    def build(self) -> pm.Model:
        """Return the cached native model; a scoring graph requires its runtime prior."""
        runtime = model_runtime(self)
        runtime.prior_conditioning()
        return runtime.bindings.model

    def available_covariate_targets(
        self,
        level: Literal["person", "statement", "pair", "item", "measurement"] | None = None,
        *,
        kind: Literal["regression", "dif"] | None = None,
    ) -> pd.DataFrame:
        """List eligible covariate targets and their required predictor table.

        Filter by the level of the predicted parameter or by regression kind.
        Prepare the model before calling this method.
        """
        return regressions.available_covariate_targets(
            self.prepared.parameters.spec_state, level=level, kind=kind
        )

    def add_regressions(
        self,
        formulas: str | Mapping[str | tuple[str, str] | tuple[str, str, str], Regression],
        *,
        person_data: pd.DataFrame | None = None,
        statement_data: pd.DataFrame | None = None,
        item_data: pd.DataFrame | None = None,
        pair_data: pd.DataFrame | None = None,
        id_columns: Mapping[str, str | tuple[str, ...]] | None = None,
        options: Mapping[str, RegressionOptions] | None = None,
    ) -> None:
        """Replace selected role formulas atomically before estimation.

        Args:
            formulas: Formula text or target-to-Regression mappings.
            person_data: Respondent predictors for formula text.
            statement_data: Forced-choice statement predictors for formula text.
            item_data: Item predictors for formula text.
            pair_data: Comparison predictors for formula text.
            id_columns: Identifying columns by predictor table.
            options: Shared options for the declared regressions.

        Raises:
            TypeError: Declarations, tables or options have invalid types.
            ValueError: The model is ineligible for updates or a regression cannot be prepared.
        """
        declarations, qualified_priors = regression_declarations(
            formulas,
            person_data=person_data,
            statement_data=statement_data,
            item_data=item_data,
            pair_data=pair_data,
            id_columns=id_columns,
            options=options,
        )
        self._update_parameters(
            prepare_regressions, declarations, qualified_priors=qualified_priors
        )

    def add_dif_terms(
        self,
        targets: str | Sequence[str] | Mapping[str, Mapping],
        *,
        person_data: pd.DataFrame | None = None,
        reference_levels: Mapping[str, str | int | bool] | None = None,
        formula: str | None = None,
        groups: str | Sequence[str | tuple[str, ...]] = (),
        id: str = "person_id",
        pooling: Literal["unit", "shared"] = "unit",
        prior: Literal["laplace", "hierarchical", "pairwise_l1", "truncated_l1", "spike_and_slab"]
        | TensorVariable = "laplace",
        prior_options: Mapping | None = None,
    ) -> None:
        """Add respondent-level deviations to selected free measurement parameters.

        Args:
            targets: Parameter selectors or mappings to target-specific configurations.
            person_data: One row per respondent, keyed by id. Defaults to registered data.
            reference_levels: Categorical predictor reference values.
            formula: Right-hand-side formula for respondent predictors.
            groups: Group columns or tuples of columns for crossed contrasts.
            id: Respondent ID column.
            pooling: Use separate pools by unit or share eligible effects.
            prior: Named DIF prior or native PyMC prior template.
            prior_options: Settings for the named prior.

        Raises:
            TypeError: A target, predictor or prior option has an invalid type.
            ValueError: Data or targets are invalid, or the model is ineligible for updates.
        """
        if person_data is None:
            person_data = self._person_data
        if person_data is None:
            raise ValueError("Supply person_data or register it before preparation")
        declarations, dif_options = dif_declarations(
            targets,
            person_data,
            formula=formula,
            groups=groups,
            id_column=id,
            pooling=pooling,
            prior=prior,
            prior_options=prior_options,
            reference_levels=reference_levels,
        )
        self._update_parameters(
            prepare_regressions,
            declarations,
            person_effects=True,
            dif_options=dif_options,
        )

    def dif_summary(
        self,
        contrasts: DIFContrasts | None = None,
        *,
        at: DIFProfile | None = None,
        prob: float = 0.95,
        significant_only: bool = False,
        bayes_factor: bool = False,
        prior_draws: int = 4000,
        random_seed: int | None = None,
    ) -> pd.DataFrame:
        """Summarize posterior profile contrasts on the measurement scale.

        Request ``bayes_factor=True`` for per-parameter evidence against zero
        for eligible TIRT terms. See the DIF reference for contrast and profile
        options.
        """
        return dif.summarize_dif(
            self,
            contrasts=contrasts,
            at=at,
            prob=prob,
            significant_only=significant_only,
            bayes_factor=bayes_factor,
            prior_draws=prior_draws,
            random_seed=random_seed,
        )

    def set_priors(self, priors: Mapping[str, TensorVariable]) -> None:
        """Replace selected ordinary priors or baseline regressions.

        Unrelated roles and respondent-level DIF terms retain their declarations.
        Complete updates before fitting or fixing.
        """
        self._update_parameters(prepare_priors, priors)

    def _update_parameters(self, prepare, declarations, **options):
        """Prepare a candidate with one prior cache, then publish after validation."""
        self._require_mutable()
        with PriorPreparation():
            candidate = prepare(self.prepared, declarations, **options)
        self._publish(candidate)

    def _publish(self, candidate):
        """Invalidate derived results only after a specification update succeeds."""
        self._idata = replace_output_groups(
            self.idata,
            candidate.result_metadata,
            remove=(
                *self.prepared.result_metadata,
                "prior",
                "prior_predictive",
                "observed_data",
                *POSTERIOR_DEPENDENT_GROUPS,
            ),
        )
        self._prepared = candidate
        self._built = None

    # Bound methods expose the existing workflows without duplicating their logic.
    data_coverage = summary.data_coverage
    response_data = summary.response_data
    coef = summary.coef
    summary = description.model_summary
    trait_summary = traits.trait_summary
    parameter_point = parameter_point
    prior_predictive = prediction.prior_predictive
    posterior_predictive = prediction.posterior_predictive
    log_likelihood = prediction.log_likelihood
    chi_ppp = checks.chi_ppp
    residuals = checks.residuals
    information_reliability = reliability.information_reliability
    information = information.information
    reliability = reliability.reliability
    generation_schedule = generation.generation_schedule
    simulate = simulation.simulate
    posterior_approximation = scoring.posterior_approximation
    score_model = scoring.score_model
    score = scoring.score

    def fit(
        self,
        *,
        draws: int = 1000,
        tune: int = 1000,
        chains: int | None = None,
        target_accept: float = 0.8,
        nuts_sampler: Literal["pymc", "nutpie", "numpyro", "blackjax"] | None = "blackjax",
        random_seed: RandomState = None,
        var_names: Sequence[str] | None = None,
        retain_calibration: bool = False,
        overwrite: bool = False,
        **sample_kwargs: Any,
    ) -> xr.DataTree:
        """Call native PyMC sampling and replace results only after success.

        Args:
            draws: Retained draws per chain.
            tune: Tuning iterations per chain.
            chains: Chain count. None delegates selection to PyMC.
            target_accept: Target acceptance probability for NUTS.
            nuts_sampler: Native sampler name or None for automatic selection.
            random_seed: Seed, seed sequence or NumPy random state accepted by PyMC.
            var_names: Native outputs to retain. An explicit sequence replaces the default
                selection. Required calibration outputs are appended when applicable.
            retain_calibration: Keep shared native draws for posterior scoring.
            overwrite: Allow the fit to replace an existing posterior.
            **sample_kwargs: Additional options forwarded to PyMC sampling.

        Returns:
            Published result tree with the retained posterior and sampler outputs.

        Raises:
            TypeError: An output name selection is a bare string.
            ValueError: Output options, sampling variables or model state prevent fitting.
        """
        if sample_kwargs.get("return_inferencedata") is False:
            raise ValueError("Model.fit requires native InferenceData output")
        runtime = model_runtime(self)
        bindings = runtime.fit_bindings(overwrite)
        selected = runtime.sampling_names(var_names)
        if retain_calibration and runtime.calibration_prior is None:
            native, dependencies = bindings.calibration_source()
            shared = set().union(*dependencies.values())
            selected.extend(
                rv.name for rv in native.free_RVs if rv in shared and rv.name not in selected
            )
        if nuts_sampler in {"blackjax", "numpyro"}:
            # Use the caller's native option name; PyMC validates conflicting options.
            option = (
                "nuts_sampler_kwargs"
                if sample_kwargs.get("nuts_sampler_kwargs") is not None
                else "nuts"
            )
            nuts = dict(sample_kwargs.get(option) or {})
            if "chain_method" not in nuts:
                nuts["chain_method"] = (
                    "vectorized" if jax.default_backend() == "gpu" else "parallel"
                )
            sample_kwargs[option] = nuts
            if nuts_sampler == "blackjax" and nuts["chain_method"] == "vectorized":
                sample_kwargs.setdefault("progressbar", False)
        sample_kwargs.update(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            nuts_sampler=nuts_sampler,
            random_seed=random_seed,
        )
        sample_kwargs.setdefault("compute_convergence_checks", False)
        idata_kwargs = bindings.idata_kwargs(sample_kwargs.pop("idata_kwargs", None))
        response_logp = ()
        log_likelihood = idata_kwargs.get("log_likelihood")
        if isinstance(log_likelihood, str):
            raise TypeError("log_likelihood must be a boolean or a sequence of response names")
        if log_likelihood:
            # PyMC's converter requires all free RVs, including omitted raw values.
            # Evaluate the ordinary factors from the retained final nodes instead.
            ordinary = {
                batch.response_name: batch
                for batch in self.prepared.batches
                if batch.likelihood_kind != "rank"
            }
            requested = ordinary if log_likelihood is True else tuple(log_likelihood)
            if unknown := set(requested) - ordinary.keys():
                raise ValueError(f"No ordinary response likelihood for {sorted(unknown)}")
            response_logp = tuple(ordinary[name] for name in requested)
            idata_kwargs["log_likelihood"] = False
        with bindings.model:
            sampled = pm.sample(var_names=selected, idata_kwargs=idata_kwargs, **sample_kwargs)
        if response_logp:
            sampled["log_likelihood"] = xr.DataTree(
                prediction.response_log_densities(
                    bindings,
                    sampled["posterior"].to_dataset(),
                    response_logp,
                    progressbar=sample_kwargs.get("progressbar", True),
                )
            )
        sampling_attrs = {}
        for key in (
            "draws",
            "tune",
            "chains",
            "cores",
            "nuts_sampler",
            "target_accept",
            "random_seed",
            "compute_convergence_checks",
        ):
            value = sample_kwargs.get(key)
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (str, int, float)):
                sampling_attrs[f"sampling_{key}"] = int(value) if isinstance(value, bool) else value
        return runtime.publish_samples(sampled, sampling_attrs=sampling_attrs)


class ModelRuntime:
    """Package-internal access to one Model's graph, calibration and result lifecycle."""

    def __init__(self, model: Model):
        self._model = model

    @property
    def calibration_prior(self) -> PosteriorApproximation | None:
        return self._model._calibration_prior

    @property
    def bindings(self) -> ModelGraph:
        """Return the lazy graph for analysis regardless of prior availability."""
        if self._model._built is None:
            self._model._built = ModelGraph.build(
                self._model.prepared, approximation=self.calibration_prior
            )
        return self._model._built

    @property
    def posterior_calibrated(self) -> bool:
        return (
            self._model.prepared.calibration is not None
            and self._model.prepared.calibration.uncertainty == scoring.POSTERIOR_CALIBRATION
        ) or "calibration_evidence" in self._model.idata

    @property
    def fixed_reference(self) -> xr.Dataset | None:
        """Use the prepared point or an externally supplied reference for analysis."""
        if (fixed := self._model.prepared.fixed_parameters) is not None:
            return fixed
        if (group := self._model.idata.get("fixed_parameters")) is not None:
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
            return scoring.POSTERIOR_CALIBRATION
        if self.posterior_calibrated:
            raise ValueError(
                "This scoring round requires its original incoming approximation. "
                "Reconstruct it with score_model(..., approximation=...)."
            )
        return (
            "fixed_parameters"
            if self._model.prepared.fixed_parameters is not None
            else "full prior"
        )

    def fit_bindings(self, overwrite: bool) -> ModelGraph:
        if self._model.prepared.observations.purpose != "observed":
            raise ValueError("Generate real responses before fitting a generation schedule")
        if "posterior" in self._model.idata and not overwrite:
            raise ValueError("A posterior already exists; pass overwrite=True to replace it")
        self.prior_conditioning()
        return self.bindings

    def checked_samples(self, idata: xr.DataTree, *, assume_same_batch: bool = False) -> xr.Dataset:
        """Return an aligned posterior after checking the frozen sample contract."""
        if idata is self._model.idata:
            return posterior_samples(idata)
        prepared = self._model.prepared
        fixed = prepared.result_metadata.get("fixed_parameters")
        posterior = validate_attached_samples(prepared, idata, fixed=fixed)
        if "fixed_parameters" in idata and (
            fixed is None or not fixed.equals(idata["fixed_parameters"].dataset)
        ):
            raise ValueError("Samples use a different fixed calibration snapshot")
        identity = idata.attrs.get("scoring_batch_identity")
        if identity is not None and (
            not isinstance(identity, str) or identity != prepared.scoring_batch_identity
        ):
            raise ValueError("Samples belong to a different prepared response batch")
        evidence = idata.get("calibration_evidence")
        if (approximation := self.calibration_prior) is not None:
            incoming = None if evidence is None else evidence.attrs.get("incoming_approximation_id")
            if incoming is not None and (
                not isinstance(incoming, str) or incoming != approximation.fit_id
            ):
                raise ValueError("Scoring samples used a different incoming approximation")
            if (identity is None or incoming is None) and not assume_same_batch:
                raise ValueError(
                    "Scoring samples lack a batch or incoming approximation identity; use "
                    "assume_same_batch=True only when both match"
                )
            if evidence is not None and _read_evidence(evidence) != (
                approximation.evidence_people,
                approximation.evidence_batches,
            ):
                raise ValueError("Scoring samples contain different incoming evidence")
        elif evidence is not None:
            _read_evidence(evidence)
        elif (
            self.posterior_calibrated
            or idata.attrs.get("calibration_uncertainty") == scoring.POSTERIOR_CALIBRATION
        ):
            raise ValueError("Recursive scoring samples require the calibration_evidence group")
        return posterior

    def publish_outputs(self, groups, **options) -> None:
        self._model._idata = prepare_outputs(
            self._model.prepared,
            self._model.idata,
            groups,
            variable_attrs=self._model._output_attrs,
            **options,
        )

    def publish_samples(self, sampled, *, sampling_attrs) -> xr.DataTree:
        self._model._idata = finalize_samples(
            self._model.prepared,
            self._model.idata,
            sampled,
            sampling_attrs={
                **sampling_attrs,
                scoring.CALIBRATION_COORDINATES: ModelGraph.calibration_coordinates(
                    self._model.prepared
                ),
            },
            variable_attrs=self._model._output_attrs,
        )
        return self._model.idata

    def _committed_evidence(self) -> tuple[frozenset[str], frozenset[str]]:
        people, batches = frozenset(), frozenset()
        if (approximation := self.calibration_prior) is not None:
            people, batches = approximation.evidence_people, approximation.evidence_batches
        elif (evidence := self._model.idata.get("calibration_evidence")) is not None:
            people, batches = _read_evidence(evidence)
        elif self.posterior_calibrated:
            raise ValueError("Restore calibration_evidence before continuing recursive scoring")
        if "posterior" in self._model.idata and (
            observed := self._model.prepared.observed_person_keys
        ):
            batch = self._model.prepared.scoring_batch_identity
            if self._model.idata.attrs.get("scoring_batch_identity") != batch:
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
        coordinates = ModelGraph.calibration_coordinates(self._model.prepared)
        if coordinates != self._model.idata.attrs.get(scoring.CALIBRATION_COORDINATES):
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
        people, batches = _checked_evidence_ids(people, batches)
        committed_people, committed_batches = self._committed_evidence()
        if not (committed_people <= people and committed_batches <= batches):
            raise ValueError("Approximation omits evidence already committed by the reference")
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
            for layout in self._model.prepared.parameters.layouts.values()
            if len(layout.free_flat) and layout.point_parameter
        }
        if (fixed := self._model.prepared.fixed_parameters) is not None:
            required -= fixed.data_vars.keys()
        if missing := required - set(selected):
            raise ValueError(f"Missing required final storage nodes: {sorted(missing)}")
        return selected


def model_runtime(model: Model) -> ModelRuntime:
    """Get the internal lifecycle interface for a Model."""
    return ModelRuntime(model)
