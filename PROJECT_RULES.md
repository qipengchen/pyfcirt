# PyFCIRT project rules

Read together with the common engineering instructions in `AGENTS.md` or
`AGENTS.override.md`. These requirements specialize the package project.

## Scope and contracts

- Apply these rules to package code, tests and development work in this repository.
- Update both full and concise API contracts before changing public behavior.
  Keep engineering policy in the instruction files and statistical/data details
  in their authoritative contracts; do not duplicate their complete definitions.
- The parameter/coordinate contract is `docs/reference/parameter_contract.md`.
  The API index is `docs/api.md`; follow its links to the owning interface pages.

## Current module map and ownership

Paths below are relative to the repository root; implementation modules live in
`pyfcirt/`. This is the current source map and its responsibility contract, not a
claim that every legacy overlap has been eliminated. Check actual callers before
changing a boundary. Update this map in the same change when responsibilities move.

### Public interface and analysis lifetime

- `pyfcirt/__init__.py` exposes the public interface; it is not a second execution
  path. Subpackage initialization files provide package documentation/exports.
- `pyfcirt/model.py` owns pending Model declarations, the public configuration
  interface, native fit orchestration and construction of independent Models.
  Its `score_model`, `score` and `simulate` functions also serve as Model methods.
  They consume complete scoring or simulation candidates, fit the scoring result
  when requested and publish generation truth through the result's runtime.
- `pyfcirt/runtime.py` owns each model's prepared state, respondent snapshot,
  lazy graph lifetime, calibration mode and verified incoming history, sample
  attachment and atomic configuration/result replacement. Consumers use `model_runtime(model)`
  for lazy graph access, prior and fit guards, checked samples, calibration
  references and evidence, and atomic result publication. Posterior analysis
  can access the graph of a restored scoring round independently of prior
  execution, which requires the original runtime approximation.
- `pyfcirt/config.py` owns process device/precision configuration through native APIs.
- `pyfcirt/simulation.py` uses the existing measurement distributions and prepared
  schedules to return prepared responses, validated truth and reproducible seed metadata.
- `pyfcirt/plotting.py` displays existing responses/checks/posteriors, reusing
  native plotting facilities. It closes its own figures when rendering fails.

### Data preparation

- `pyfcirt/data/inputs.py` declares channels, response tables and scales and
  parses design strings, including model options and direction declarations.
- `pyfcirt/data/design.py` validates design membership, resolves keyed unit
  overrides, aligns statement features and builds `MeasurementDesign`. It owns
  group fitting and alignment, `Cohort` and unit selection on live and saved designs.
- `pyfcirt/data/responses.py` validates response formats, statuses, values,
  administration and comparison direction for training, scoring and generation.
  It normalizes new channels against the frozen design.
- `pyfcirt/data/constraints.py` applies the model declarations to concrete
  entities. It resolves pair order, components, anchors, local blocks, slots and
  prior shapes in `Structure` and resizes person-dependent blocks.
- `pyfcirt/data/targets.py` owns the target catalogue, selectors, exclusions,
  active declaration state and fitted binding contracts. It applies ordinary
  overrides, compacts surviving pools and resizes person-dependent priors.
- `pyfcirt/data/regressions.py` aligns entities, resolves pools and anchors,
  checks training rank and binds fitted encoders and laws to concrete targets.
  It replays frozen predictors and rebinds respondent rows.
- `pyfcirt/data/parameters.py` compiles `Structure` and `SpecState` into one
  `ParameterPlan` with canonical layouts, native blocks, measurement gathers,
  usage relationships, population bindings and prepared regressions. The plan
  retains its declaration state. Cohort rebinding reuses unchanged catalogues.
- `pyfcirt/data/encoding.py` indexes administration and response rows, encodes
  likelihood events, support and observation origins in `ObservationPlan`,
  binds batches to the current plan and decodes generated responses.
- `pyfcirt/data/projection.py` derives calibration and batch identities and
  projects prepared arrays into graph coordinates, labelled datasets, auxiliary
  coordinates and persisted result metadata.
- `pyfcirt/data/validation.py` aligns external final parameter axes and checks
  structural values, support, linked bounds and fixed calibration snapshots.
- `pyfcirt/data/prepare.py` assembles `PreparedData` from design, cohort,
  parameters and observations, with optional calibration. It prepares complete
  update candidates, binds covariance interventions and coordinates respondent
  replay for scoring and generation.
- `pyfcirt/data/generation.py` builds simulation designs and schedules, labels
  simulation inputs and passes generated answers back through preparation.
- `pyfcirt/data/examples.py` loads bundled declarations, data and study provenance.
- `pyfcirt/data/__init__.py` exports the public preparation interface.

Construction consumes the parameter plan and bound batches. Analysis and
publication use prepared identities and labelled projections. Prior and
regression edits reuse the original observations. Respondent replay applies
frozen encodings and recompiles only when person-dependent block sizes change.
`runtime.py` installs a validated candidate and replaces the model's graph and
results atomically.

### Model declarations, native construction and response laws

- `pyfcirt/models/specification.py` owns separate measurement and population declarations,
  their shared immutable prior contract, and role defaults for ordinary and regression laws.
  It declares parameter meaning, admissible roles, statistical constraints and reporting policy.
- `pyfcirt/models/priors.py` owns native template validation, subsetting and direct
  PyMC binding, including stable native coordinate descriptions and default transforms.
  Prior descriptions support equality and display. Data code selects concrete targets and validates
  external final values from the prepared entries.
- `pyfcirt/models/graph.py` owns canonical final parameter construction, keyed loading,
  likelihood gathers and native observation registration. Its categorical and Beta response
  builder binds the same model kernel arguments for inference and information.
  Response bindings retain the supplied batch, whose concrete type is specified at assembly.
- `pyfcirt/models/assembly.py` composes one native ModelGraph from prepared bindings.
  It owns native calibration interventions, retained and reported graph outputs, the evaluation
  clone and its output registration lifecycle, response-expression rebinding,
  bounded deterministic point compilation and native-coordinate identity.
  It consumes prepared data.
- `pyfcirt/models/population.py` owns ability nodes and population mean/covariance laws,
  including native covariance construction and centered-trait gathers.
- `pyfcirt/models/categorical.py` owns shared stable categorical log densities, response
  sizing, static response tensor conversion and aggregation of complete patterns into declared events.
- `pyfcirt/models/dist.py` exports the public native measurement distributions.
  Each family owns its underlying distribution implementation.
- `pyfcirt/models/likert.py` owns DichotomousIRT, GPCM and GGUM response distributions.
- `pyfcirt/models/sequential.py` owns TwoPLRank/GGUMRank distributions and their shared
  successive-choice calculation; endorsement differences remain model-specific.
- `pyfcirt/models/mgppm.py` owns the MGPPM response distribution.
- `pyfcirt/models/thurstonian/tirt.py`, `pyfcirt/models/thurstonian/gtum.py` and `pyfcirt/models/thurstonian/rank.py` own TIRT, GTUM and TIRTRank
  response laws, respectively. The ranking law owns order-region geometry and
  separates augmented fitting from generation and lazy marginal event probabilities.
- `pyfcirt/models/thurstonian/normal.py` owns shared comparison response construction,
  interval probabilities and Gaussian region integration.
  Gaussian region integration uses the native JAX inverse log-CDF.

### Covariates

- `pyfcirt/covariates/specification.py` owns Regression declarations/options and formula
  syntax, including the frozen DIF declarations passed to preparation, independently
  of concrete measurement target indices.
- `pyfcirt/covariates/design.py` fits and replays Formulae encoders, including
  training scales, references, typed categories, column identity and pairwise bases.
- `pyfcirt/covariates/priors.py` resolves fitted coefficient and residual laws
  from role defaults and overrides. It owns prior slicing, joint events, DIF
  strengths and prior eligibility for evidence calculations.
- `pyfcirt/covariates/pairwise.py` owns the normalized pairwise group prior and its RNG.
- `pyfcirt/covariates/spike_slab.py` owns the point-zero prior declaration and its native
  indicator and slab nodes.
- `pyfcirt/covariates/effects.py` binds DIF coefficients and applies indexed means,
  coefficient scaling and respondent offsets for native graphs and analysis.
- `pyfcirt/covariates/model.py` creates each prepared regression's mean/scale expressions
  once, then routes them to target nodes. It does not refit feature encoders.

### Results and analysis

- `pyfcirt/analysis/samples.py` owns inference-method resolution, posterior validation,
  labelled sample selection, provenance matching, final parameter sources and
  structural fixed entries. `SampleSource` carries the prepared layouts, draws,
  fixed reference and inference method for one operation.
- `pyfcirt/analysis/publication.py` validates attached samples and result groups,
  pools likelihood batches, invalidates obsolete groups and constructs complete
  replacement trees with authoritative calibration metadata.
  ModelRuntime publishes the validated tree.
- `pyfcirt/analysis/inputs.py` resolves analysis inputs using `runtime.py`.
  It supplies prepared data, calibration references and current or
  external samples, and extracts labelled final parameter points.
- `pyfcirt/analysis/labels.py` projects prepared measurement, response and entity
  identities into display labels and measurement overview tables.
- `pyfcirt/analysis/output.py` selects posterior entries for the R interface
  and exports coordinate labels without losing integer precision.
- `pyfcirt/analysis/prediction.py` evaluates retained expressions for prediction
  and marginal response log likelihood. It checks cache eligibility and builds
  the complete prediction before requesting storage of the selected groups.
- `pyfcirt/analysis/__init__.py` documents the analysis package.
- `pyfcirt/analysis/observed.py` summarizes pre-fit administration coverage and
  projects observed responses and category counts for reporting and plotting.
- `pyfcirt/analysis/summary.py` owns shared native ArviZ options, sample and
  variable selection, statistic columns and display formatting in `SummarySpec`.
- `pyfcirt/analysis/coefficients.py` selects canonical measurement and regression
  entries, summarizes each once and associates them with their usage and context.
- `pyfcirt/analysis/description.py` renders text descriptions of the prepared model and priors.
- `pyfcirt/analysis/dif.py` owns the signature and computation of `summarize_dif`,
  bound directly as `Model.dif_summary`. It contrasts respondent profiles using
  the fitted regression encoders and posterior measurement parameters.
- `pyfcirt/analysis/traits.py` summarizes final population/trait moments with current-person
  and group context; it does not re-estimate model parameters.
- `pyfcirt/analysis/checks.py` computes Pearson PPP and residual discrepancies from the
  existing probabilities and replicas, respecting observation/group indices.
- `pyfcirt/analysis/comparison.py` provides WAIC and the declared DIC using existing
  response log likelihood; it does not reinterpret likelihood observation units.
- `pyfcirt/analysis/information.py` computes Fisher information from distribution kernels
  and aggregates using prepared observation relations.
- `pyfcirt/analysis/reliability.py` computes empirical and information-based reliability
  from existing ability uncertainty/information. It checks bound effects and
  aligns the common answered form before population integration.

Native xarray handles persistence. Saved metadata is an identity/constraint
projection, not a serialized live graph, prior operator or Formulae encoder.

### Scoring, shared support and specialized inference

- `pyfcirt/scoring/scoring.py` coordinates posterior approximation and selects
  point or posterior calibration. It supplies native RV means for the fixed
  complement, passes runtime-verified respondent exclusions to preparation
  and returns prepared scoring data with the optional incoming approximation.
- `pyfcirt/common/validation.py` owns shared identifier, frame and random seed validation
  and precision-aware comparison of fixed values.
- `pyfcirt/scoring/approximation.py` validates empirical support, fits densities in
  PyMC's unconstrained coordinates, owns the fixed calibration snapshot and checks
  fitted coordinate compatibility before applying priors to native graphs.
- `pyfcirt/inference/conditional_mode.py` owns regional proposals and native independence-MH.
- `pyfcirt/inference/task.py` owns continuous native BlackJAX task state, warmup and chains.
  Its complete frozen task snapshot supplies the target, outputs, initialization,
  observations and conversion metadata.
- `pyfcirt/inference/runner.py` runs those tasks and converts native outputs; publication
  policy remains with the common result owner.
- `pyfcirt/inference/gtum.py` supplies the specialized experimental GTUM applicability and
  proposal geometry. It calls the shared runner and publishes samples through
  the same runtime as ordinary Model.fit/native PyMC.

### Supporting project areas

- `pyfcirt/_example_data/` contains bundled data/provenance resources, not an
  alternative preparation or statistical implementation.
- `tests/` mirrors the owning Python domains in `common/`, `data/`, `covariates/`,
  `models/` (including `thurstonian/`), `analysis/`, `inference/` and `scoring/`.
  Root tests exercise the public interface and runtime. `tests/integration/`
  covers persistence, installation, notebooks and opt-in sampling smoke tests.
  `tests/factories/` supplies fresh inputs and draws, `tests/assertions.py`
  owns shared checks and `tests/reference/` holds independent numerical oracles.
  Collected modules do not import each other. Ordinary tests exclude calibration
  and scoring MCMC.
- `docs/` owns public API/data contracts, mathematical explanations and executed
  user examples. `scripts/` owns explicit developer/validation workflows.
- `r/pyfcirt/` owns the R interface and conversion to R analysis objects. Python
  remains responsible for preparation, model semantics, inference and persistence.
- .github/workflows/ owns CI automation; it does not define model semantics.

Do not add a generic utility, registry or parallel schema when an owner above
already provides the operation. Different mathematical tasks may legitimately
share arrays while retaining separate numerical implementations.

## Statistical and implementation requirements

- Use PyMC for distributions, priors, transforms and estimation; ArviZ for
  established posterior statistics; xarray for labelled selection/alignment and
  storage. Do not reimplement these in package-specific dispatch layers.
- Use JAX for statistical numerical kernels and derivatives. Host-side NumPy,
  pandas and xarray are appropriate for input/index preparation, I/O and display.
  Avoid unnecessary device transfers and parallel NumPy/JAX versions of a law.
- Kernels receive arrays, explicit configuration and any random key, and return
  values/state/diagnostics. No file access, logging, hidden random state or
  mutation of a captured model inside a numerical kernel. Bind static choices
  once at construction rather than reinterpreting them per evaluation.
- Vectorize independent observations with array operations or `vmap`. Use JAX
  control flow for recurrences and data-dependent branches. Static short loops
  are acceptable when clearer; do not allocate a huge broadcast just to remove
  a loop. Split independent random operations with explicit keys.
- Keep canonical parameter kinds and prepared integer references throughout
  construction and output. Use auxiliary coordinates and usage relations for
  identity. Do not parse namespace strings, joined labels or printed tables.
- Select requested entries/draws before materializing large posterior arrays.
  Compute shared-entry statistics once, then associate them with units. Attach
  output identities from the prepared plan, not a second map rebuilt by analysis.
- Validate external boundaries; trust validated internal handoffs. Fail clearly
  for unsupported contracts. Do not guess IDs, reorder external samples, repair
  missing metadata, silently clip probabilities or add speculative fallbacks.
- Preserve normalization, sign/scale conventions, support and observation units.
  Augmented fitting densities and marginal response probabilities are different
  targets. Keep expensive ranking-region integration outside calibration NUTS.
- Use descriptive names, modern type annotations on public interfaces and
  concise English docstrings/comments. Explain non-obvious mathematics, axes,
  numerical constants and tradeoffs; avoid comments that restate an assignment.

## Validation and environment

- Extend existing focused tests where possible. Check densities and needed
  gradients, fixed/shared values, typed coordinates, category direction, state
  isolation and affected downstream workflows. Supplied arrays are not fits.
- Ordinary tests must not run calibration/scoring MCMC. A full suite, actual
  MCMC or recovery experiment requires an explicit user request.
- Separate construction, compilation/first-call and hot-call timing; compare
  matched inputs/configurations and check memory/storage when relevant.
- Never invent numerical outputs, convergence, equivalence or coverage. Keep raw
  records, fits and machine configuration outside version control.

Use Python 3.12+ and an existing suitable environment. Follow the repository's
Ruff settings and 100-column style. For example:

```sh
python -m pytest tests/data/test_encoding.py -m "not slow and not reference and not recovery"
python -m ruff check pyfcirt/data/encoding.py tests/data/test_encoding.py
python -m ruff format --check pyfcirt/data/encoding.py tests/data/test_encoding.py
```

## Pull requests and review

- Reuse the agreed branch/worktree. Never reset, stash or discard unrelated work
  to prepare delivery. Do not commit secrets, credentials, private data, generated
  fits, local overrides or execution logs.
- A side chat completes its scoped work, updates contracts, runs affected checks,
  commits the task's changes, pushes the branch and creates/updates a draft cloud
  PR. Then hand off the exact revision and stop editing until ownership returns.
- Write PR titles, descriptions and comments in English. Use `Purpose` for the
  section that explains why the change is needed. Describe what changed and useful
  before/after behavior using verified examples. Do not emphasize agent identity,
  narrate tools or add a separate limitations section. Report validation gaps
  honestly in the handoff and relevant review notes.
- Parameter-contract PRs must show an actual posterior `idata` tree, variable
  dimensions, representative auxiliary coordinates, fixed/shared metadata and
  pooled likelihood observation origins. State the input and actual run that
  produced it; do not present a planned structure as executed output.
- The main chat reviews the exact PR revision locally, verifies/fixes findings,
  runs relevant checks and repeats review. Cloud review is additional when
  requested. Describe the review mechanism/model only when actually known.
- Task-scoped commits, branch pushes, draft PR updates and verified review
  comments are authorized by this workflow. Never merge/push changes directly to
  `main` or enable auto-merge without explicit user approval of that revision.
- Before an authorized merge, squash the PR's commits into one coherent commit.
  Do not rewrite unrelated branches or discard uncommitted work. Committing or
  updating a PR is not authorization to merge it.

Review findings must identify a concrete trigger, consequence, severity and
file/line. Check numerical targets, data/graph/result/scoring boundaries and actual
deletion of duplicate rules. Leave mechanical formatting to Ruff.
