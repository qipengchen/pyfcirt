# Architecture

Preparation binds model declarations to concrete parameters and observations.
Native PyMC construction, inference and analysis use those bindings. The public
[parameter and coordinate contract](reference/parameter_contract.md) describes
the labelled data and results.

## Declarations and preparation

[`PreparedData.from_inputs()`](reference/generated/pyfcirt.PreparedData.from_inputs.md)
assembles four components. The same preparation path serves `Model.prepare()`.

1. **Design.** `data/inputs.py` declares channel inputs and parses design strings.
   `data/design.py` resolves membership, features and keyed overrides into a
   `MeasurementDesign` with typed units, scales and entity axes.
2. **Cohort.** `data/responses.py` validates responses, administration and
   comparison direction against those units. `data/design.py` fits the
   population groups and aligns each person to a group. The `Cohort` holds
   person labels, typed identity keys and group positions.
3. **Parameters.** `models/specification.py` declares roles, domains, defaults
   and identification policy. `data/constraints.py` resolves these rules into
   a concrete `Structure`. `data/targets.py` selects free roles and maintains
   the active declarations, pool identities and ordinary overrides in `SpecState`.
   `data/regressions.py` aligns entities, binds pools and anchors, checks
   training rank and replays the fitted predictors. `covariates/design.py`
   fits the Formulae encoder and applies the frozen transformations.
   `covariates/priors.py` resolves the coefficient and residual laws, including
   DIF strength, joint events and eligibility for evidence calculations.
   In `data/parameters.py`, `compile_parameters()` produces a
   `ParameterPlan` with the canonical layouts, native blocks, measurement
   gathers, usage relationships, population bindings and fitted regressions.
4. **Observations.** `data/encoding.py` encodes normalized rows once. The
   `ObservationPlan` holds the administration, source rows, likelihood events
   and their relationships. Each bound batch combines its encoded support
   with the current parameter bindings and applicable DIF effects.

`data/prepare.py` assembles these components and validates optional calibration
values through `data/validation.py`. A prior or regression edit compiles a
candidate against the existing design and observations. Unchanged formulas
keep their fitted encoders. After validation, `model.py` replaces the prepared
state, invalidates the graph and removes results derived from the old settings.

Scoring and generation align a new cohort to the frozen population groups and
apply the training encoders. Ordinary respondent replay reuses parameter entries
even when the number of people changes. A resized person-by-block effect needs
new bindings. `data/generation.py` builds schedules and returns generated
answers to the same observation encoder.

`data/projection.py` derives identities, graph coordinates and labelled views.
The observation plan caches its answer and support projections so that
parameter edits share the underlying read-only arrays. `result_metadata`
combines the design and support with the current parameter entries, usage
and any fixed calibration values for publication.

## Native construction and estimation

`models/assembly.py` builds one `ModelGraph` from the prepared inputs.
`models/graph.py` creates final parameter nodes, gathers measurement parameters
and registers responses. `covariates/model.py` builds the prepared expressions
once per regression and binds them to their targets. `models/population.py`
owns trait and population laws. Each measurement family owns its response law.
The categorical and Beta response builder binds the same kernel arguments for
native inference and Fisher information.

`models/priors.py` validates unnamed native templates, binds independent draws
and uses PyMC's native transforms. Its prior-inspection cache lasts one
preparation call. `register_prior_op(op_type, bind=...)` opts a custom native
operator into template validation. Supply a binding callback when the
operator needs custom graph registration.

`ModelGraph.sampling_outputs` records the names eligible for default retention,
including final parameters and registered reporting variables.
`sampling_names()` selects the registered outputs that still depend on free
variables in the active graph. `Model.fit()` orchestrates native sampling.
Specialized samplers in `inference/` share the result publication path.

The graph owns its evaluation clone and caches a deterministic point program
for compatible inputs. Prediction and log likelihood reuse the forward view.
Augmented ranking fits retain their fitting law. Forward evaluation provides
generation and marginal ranking-event probabilities for analysis.

## Results and reuse

`analysis/output.py` validates posterior draws and final parameter points,
selects labelled draws and publishes complete results with prepared identities.
`analysis/description.py` renders the prepared model and prior description
without constructing a graph. `analysis/summary.py` maps canonical entries to
their uses for coefficient tables and delegates posterior statistics to ArviZ.
`analysis/traits.py` summarizes marginal population moments.

The R interface uses `analysis/output.py` for posterior selection and
coordinate labels through `select_posterior_draws()` and `draw_labels()`.
The R wrapper converts the selected samples to a `posterior::draws_array`,
preserving the original parameter and sample labels.

`scoring/scoring.py` prepares independent new-respondent models using fixed
calibration points or runtime priors fitted by `scoring/approximation.py`.
Assembly applies the calibration intervention with PyMC and ordinary fitting
publishes the result. Simulation uses the same prepared schedules and response
laws to generate a new response batch.

Save the labelled results with xarray. To attach samples, recreate the matching
prepared model. The graph, fitted formula encoders and posterior approximations
stay in memory.
