# Architecture

Preparation binds model declarations to concrete parameters and observations.
Native PyMC construction, inference and analysis use those bindings. The public
[parameter and coordinate contract](reference/parameter_contract.md) describes
the labelled data and results.

## Declarations and preparation

- `models/specification.py` defines measurement and population parameter roles,
  defaults, domains and identification policy. `data/design.py` parses input
  declarations. `data/constraints.py` resolves policy for the concrete design.
- `data/prepare.py` holds the resolved base layout in `_FrozenDesign`, along
  with reusable fixed-value arrays and measurement gathers. It publishes one
  complete `PreparedInputs` candidate for fitting, scoring or generation.
- `data/regressions.py` tracks ordinary prior overrides, baseline regressions
  and respondent-level DIF in `ParameterDeclarations`. It assigns ownership
  by binding and prior role and aligns predictor rows to coefficient pools.
  `covariates/design.py` owns Formulae encoding and training transforms.
- `compile_parameters()` resolves the effective declarations against the frozen
  layout and builds the complete parameter plan. `data/coordinates.py` finalizes
  canonical entries, native blocks, gathers and uses. The resulting
  `CompiledParameters` carries that catalogue, the population layout, prepared
  regressions and resolved DIF anchors. A prior or regression update compiles
  a new plan using the frozen design and existing response batches.
  `model.py` publishes the validated candidate and invalidates the previous
  graph and derived results.
- `data/encoding.py` binds normalized responses to the compiled measurement
  gathers. Each typed `PreparedBatch` supplies the likelihood kind, observation
  indices, category support and source-row relationships. Scoring and generation
  align new people to frozen group labels and apply fitted predictor encodings.
  Preparation reuses the calibration catalogue when the measurement axes
  remain unchanged and rebinds the person-dependent inputs.

`constant_data` provides a labelled projection of the prepared layout and
response arrays. `result_metadata` projects design, response support, parameter
entries, usage and applicable fixed values into the result tree. Both
projections flow from preparation to consumers. The graph takes its runtime
bindings directly from the compiled layouts and batches.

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
