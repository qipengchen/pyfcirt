"""Public model declarations and native PyMC sampling."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self

import jax
import numpy as np
import pymc as pm
import xarray as xr

from pyfcirt import simulation
from pyfcirt.analysis import (
    checks,
    coefficients,
    description,
    dif,
    information,
    observed,
    prediction,
    reliability,
    traits,
)
from pyfcirt.analysis.inputs import parameter_point
from pyfcirt.covariates.specification import dif_declarations, regression_declarations
from pyfcirt.data import generation, regressions
from pyfcirt.data.inputs import (
    ComparisonColumn,
    FCInput,
    ItemInput,
    ResponseTable,
)
from pyfcirt.data.prepare import PreparedData, prepare_priors, prepare_regressions
from pyfcirt.models.specification import PopulationSpec
from pyfcirt.runtime import ModelRuntime, RuntimeOwner
from pyfcirt.scoring import scoring

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import ArrayLike
    from pymc.util import RandomState
    from pytensor.tensor.variable import TensorVariable

    from pyfcirt.covariates.specification import Regression, RegressionOptions
    from pyfcirt.models.specification import MeasurementSpec


def score_model(
    reference: Model,
    new_responses,
    *,
    format: str | None = None,
    person_data: pd.DataFrame | None = None,
    administration=None,
    parameters: xr.Dataset | None = None,
    calibration="point",
    approximation=None,
) -> Model:
    """Construct an independent scoring graph without running an estimator.

    Point mode uses explicit parameters, an existing fixed snapshot, or final
    posterior means, in that order. Posterior mode supplies calibration priors
    estimated from the reference posterior by default.
    """
    prepared, incoming = scoring.prepare_scoring_model(
        reference,
        new_responses,
        format=format,
        person_data=person_data,
        administration=administration,
        parameters=parameters,
        calibration=calibration,
        approximation=approximation,
    )
    return Model(prepared, _approximation=incoming)


def score(
    model: Model,
    new_responses,
    *,
    format: str | None = None,
    person_data=None,
    administration=None,
    parameters: xr.Dataset | None = None,
    calibration="point",
    approximation=None,
    var_names=None,
    **sample_kwargs,
) -> Model:
    """Fit new abilities with native sampling and the selected calibration law.

    Both modes call Model.fit. Posterior mode uses the feedback target: the new
    responses can update shared calibration quantities. It is not an equal-weight
    average of separately normalized conditional scoring posteriors.
    """
    scored = score_model(
        model,
        new_responses,
        format=format,
        person_data=person_data,
        administration=administration,
        parameters=parameters,
        calibration=calibration,
        approximation=approximation,
    )
    scored.fit(var_names=var_names, **sample_kwargs)
    return scored


def simulate(
    model: Model | MeasurementSpec | str | None = None,
    *,
    source: Literal["prior", "posterior", "fixed"] = "prior",
    parameters: xr.Dataset | Mapping[str, ArrayLike] | None = None,
    draw: tuple[Hashable, Hashable] | None = None,
    administration: xr.Dataset | None = None,
    random_seed: int | None = None,
    n_persons: int | None = None,
    n_traits: int | None = None,
    n_blocks: int | None = None,
    block_size: int | None = None,
    response_format: Literal["rank", "pick", "mole"] | None = None,
) -> Model:
    """Generate one real response draw and return an independent, unfitted Model.

    Without a prepared model, generate a balanced forced-choice design and
    simulate from its priors. Posterior generation selects one actual joint
    sample. Fixed generation accepts a labelled parameter point or a mapping
    of canonical parameter names to arrays. Existing people retain that point's
    theta and individual effects. An explicit generation_schedule declares a
    fresh population draw: only global parameters are fixed, and the same
    population graph draws new theta and required person effects.

    Without a schedule, existing administration and recorded nonresponse rows remain.
    TIRT/GTUM produce explicit comparisons, with no joint ranking interpretation.
    Truth is stored under parameters/generation, never as a posterior or as the
    fixed conditions of the returned model. No posterior MCMC is performed.
    """
    prepared, truth = simulation.generate_simulation(
        model,
        source=source,
        parameters=parameters,
        draw=draw,
        administration=administration,
        random_seed=random_seed,
        n_persons=n_persons,
        n_traits=n_traits,
        n_blocks=n_blocks,
        block_size=block_size,
        response_format=response_format,
    )
    result = Model(prepared)
    result._runtime.publish_outputs({"parameters/generation": truth})
    return result


class Model(RuntimeOwner):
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
        self._runtime = ModelRuntime(_approximation)
        if prepared is not None:
            self.prepare(prepared, marginal_correlation=marginal_correlation)
        elif marginal_correlation is not None or _approximation is not None:
            raise ValueError("Pass prepared inputs with constructor options, or use prepare()")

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
        if self._runtime.is_prepared:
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
        self._runtime.install_prepared(prepared, person_data)
        self._pending_inputs.clear()
        self._pending_population = None
        return self

    def _add_input(self, declaration: FCInput | ItemInput) -> Self:
        if self._runtime.is_prepared:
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
        """Register a population and snapshot the respondent table before preparation."""
        if self._runtime.is_prepared:
            raise ValueError("Set the population before preparing the model")
        population = PopulationSpec(
            group=group,
            reference_group=reference_group,
            theta_residual_scale=theta_residual_scale,
            theta_correlation=theta_correlation,
            regression_by_group=regression_by_group,
            priors=priors,
        )
        self._pending_population = (
            population,
            None if person_data is None else person_data.copy(deep=True),
        )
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

    def attach_samples(self, idata: xr.DataTree, *, assume_same_batch: bool = False) -> None:
        """Attach samples, optionally affirming the untagged batch and incoming prior."""
        self._runtime.attach_samples(idata, assume_same_batch=assume_same_batch)

    def build(self) -> pm.Model:
        """Return the cached native model; a scoring graph requires its runtime prior."""
        runtime = self._runtime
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
        self._runtime.update_parameters(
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
            person_data = self._runtime.person_data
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
        self._runtime.update_parameters(
            prepare_regressions,
            declarations,
            person_effects=True,
            dif_options=dif_options,
        )

    def set_priors(self, priors: Mapping[str, TensorVariable]) -> None:
        """Replace selected ordinary priors or baseline regressions.

        Unrelated roles and respondent-level DIF terms retain their declarations.
        Complete updates before fitting or fixing.
        """
        self._runtime.update_parameters(prepare_priors, priors)

    # Bound methods expose the existing workflows without duplicating their logic.
    data_coverage = observed.data_coverage
    response_data = observed.response_data
    coef = coefficients.coef
    dif_summary = dif.summarize_dif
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
    simulate = simulate
    posterior_approximation = scoring.posterior_approximation
    score_model = score_model
    score = score

    def fit(
        self,
        *,
        draws: int = 1000,
        tune: int = 1000,
        chains: int | None = None,
        target_accept: float | None = None,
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
            target_accept: NUTS target. Defaults to 0.8 unless supplied in native options.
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
        if "model" in sample_kwargs or "model" in (sample_kwargs.get("idata_kwargs") or {}):
            raise TypeError("Model.fit owns the native model argument")
        if not isinstance(retain_calibration, bool):
            raise TypeError("retain_calibration must be boolean")
        native_output = sample_kwargs.get("return_inferencedata", True)
        if not isinstance(native_output, bool):
            raise TypeError("return_inferencedata must be boolean")
        if not native_output:
            raise ValueError("Model.fit requires native InferenceData output")
        runtime = self._runtime
        bindings = runtime.fit_bindings(overwrite)
        candidate = bindings.prepared
        selected = runtime.sampling_names(var_names)
        if retain_calibration and runtime.calibration_prior is None:
            native, dependencies = bindings.calibration_source()
            shared = set().union(*dependencies.values())
            selected.extend(
                rv.name for rv in native.free_RVs if rv in shared and rv.name not in selected
            )
        # PyMC mutates the nested mapping when it normalizes direct NUTS options.
        legacy = sample_kwargs.get("nuts_sampler_kwargs") is not None
        if legacy and "nuts" in sample_kwargs:
            raise ValueError("Cannot pass both nuts_sampler_kwargs and nuts")
        option = "nuts_sampler_kwargs" if legacy else "nuts"
        nuts = dict(sample_kwargs.get(option) or {})
        if "target_accept" in nuts:
            if target_accept is not None:
                raise ValueError("target_accept was defined twice")
            target_accept = nuts["target_accept"]
        else:
            target_accept = 0.8 if target_accept is None else target_accept
            sample_kwargs["target_accept"] = target_accept
        if nuts_sampler in {"blackjax", "numpyro"}:
            if "chain_method" not in nuts:
                nuts["chain_method"] = (
                    "vectorized" if jax.default_backend() == "gpu" else "parallel"
                )
            if nuts_sampler == "blackjax" and nuts["chain_method"] == "vectorized":
                sample_kwargs.setdefault("progressbar", False)
        if nuts or option in sample_kwargs:
            sample_kwargs[option] = nuts
        sample_kwargs.update(
            draws=draws,
            tune=tune,
            chains=chains,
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
                for batch in candidate.batches
                if batch.likelihood_kind != "rank"
            }
            requested = ordinary if log_likelihood is True else tuple(log_likelihood)
            if unknown := set(requested) - ordinary.keys():
                raise ValueError(f"No ordinary response likelihood for {sorted(unknown)}")
            response_logp = tuple(ordinary[name] for name in requested)
            if response_logp:
                names = [batch.log_likelihood_name for batch in response_logp]
                view = bindings.evaluation(var_names=names)
                view.conditioned_names([view.model[name] for name in names], selected)
            idata_kwargs["log_likelihood"] = False
        with bindings.model:
            sampled = pm.sample(
                model=bindings.model, var_names=selected, idata_kwargs=idata_kwargs, **sample_kwargs
            )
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
            value = target_accept if key == "target_accept" else sample_kwargs.get(key)
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (str, int, float)):
                sampling_attrs[f"sampling_{key}"] = int(value) if isinstance(value, bool) else value
        return runtime.publish_samples(sampled, candidate=candidate, sampling_attrs=sampling_attrs)
