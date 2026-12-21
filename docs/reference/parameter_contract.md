# Parameter and coordinate contract

A prepared design assigns identities to parameters and responses before the
model is built. Saved results keep those identities so that xarray and ArviZ
can select samples by their dimensions, and PyFCIRT can associate them with
blocks, items, traits and response categories.

## Prepared data

[`PreparedData.from_inputs()`](generated/pyfcirt.PreparedData.from_inputs.md)
validates one declaration per channel. A model also exposes this object as
`model.prepared`. Its four components have distinct responsibilities.

- `prepared.design` holds the ordered units, entity labels, membership, scales,
  pairs and population groups.
- `prepared.cohort` holds the current people in response order
  and their integer group positions.
- `prepared.parameters.layouts[kind]` gives the final dimensions, shape, fixed values
  and labelled `entry_data` for that kind. Iterate over
  `prepared.parameters.layouts.values()` to inspect every layout. The plan also holds
  the measurement gathers, population layout, regressions and `uses`.
- `prepared.observations` holds administration records, source rows, encoded batches
  and an index linking likelihood factors to their source rows. The person
  and unit of each response follow its administration. These read-only
  arrays are shared across prior and regression edits. `prepared.batches`
  binds the encoded events to the active parameter plan.

Use `prepared.coords[dim]` for primary axis labels and `prepared.output_coords`
for auxiliary identities. `prepared.design_dataset` and `prepared.observed_data`
provide labelled views. The optional calibration supplies
`prepared.fixed_parameters`. The result groups below come from
`prepared.result_metadata` and the model's result publication step.

## Parameter arrays

Within `model.idata.posterior`, values use the same names in forced-choice
and item models whenever they have the same interpretation:

| Variable | Dimensions after `chain`, `draw` | Interpretation |
| --- | --- | --- |
| `loading` | `loading_id` | One entry per estimated, shared or fixed loading. Effective utility slopes also apply the declared keying where the model uses it. |
| `threshold` | `threshold_id` | One entry per pair and threshold position for categorical TIRT and GTUM. |
| `location` | `location_id` | One entry per active ideal point. |
| `regression_coefficient` | `regression_coefficient_id` | Entries link to the target, formula term and any applicable trait or group. |
| `theta` | `person`, `trait` | Person trait values. |
| `population_mean` | `population_group`, `trait` | Population trait means. |
| `trait_correlation` | `trait`, `trait_aux`; also `population_group` if group-specific | Residual trait correlation. Grouped models can opt into one shared matrix with `theta_correlation="shared"`. |

Categorical TIRT and GTUM declare the plural key `thresholds` on local axes
`("pair", "threshold")`. The `threshold` kind stores the zero-based
`threshold_position` in `parameter_data/threshold` and projects it onto the
posterior `threshold_id` axis as `threshold_threshold_position`. GGUM and GGUMRank
declare the singular key `threshold` with kinds `category_threshold` and
`statement_threshold`, respectively.

Only quantities applicable to the model are present. Entirely fixed quantities
can be absent from the posterior; consult `parameter_data/<kind>`. Sampled
vectors may include a mixture of fixed and estimated entries.

An entry ID is the label on a kind's axis, for example `loading_id`. An
auxiliary coordinate such as `loading_item_index` holds integer **positions**
into the saved `item` catalogue. `-1` denotes an inapplicable relationship
and is never a valid selection position. Other coordinates include applicable
trait, statement, pair, threshold position, parameter set and regression/term
positions. A relationship inapplicable to every entry is omitted. Xarray
auxiliary coordinates can be filtered with `where(..., drop=True)`.

Use [coef()](generated/pyfcirt.coef.md) to select complete blocks, items or
parameters. It applies the `parameter_uses` relationship so that a shared
statement or the common 1PL loading has one posterior entry and can be displayed
wherever it is used. Fixed entries display the declared value with blank
uncertainty and diagnostics.

## Result groups and relationships

| Group | What it identifies |
| --- | --- |
| `design` | Typed entity IDs and the unit, block membership, pair and `obs` catalogues. A unit is a block or an item. A pair belongs to a block and has two ordered statement positions. |
| `categories` | Complete declared scalar supports, including unused categories, in unit/position order. Integer and text representations retain their native meaning. |
| `response_support/<batch>` | Batch-local category patterns or comparison signatures and the associated native observation dimension. Unknown ranking positions use `-1`. |
| `parameter_data/<kind>` | Entry identities, fixed values and their sources, domains, joint constraints and reporting metadata. `NaN` in a fixed-value field means no fixed constant. |
| `parameter_uses` | One-to-many uses linking entries to units and within-unit positions. |
| `fixed_parameters` | The fixed calibration point for scoring or simulation, when present. |
| `calibration_evidence` | For recursive scoring, incoming evidence IDs in `people(evidence_person)` and `batches(evidence_batch)`. |

Primary IDs use their declared integer or string type. A prepared relationship
position refers to the corresponding catalogue in its original order. Different
catalogues can use different ID types. Parameter-set and regression IDs
are assigned at preparation. Surviving IDs remain stable when another
regression pool is removed, so the axis can have gaps. Keep the xarray labels when selecting
posterior draws or supplying final parameter points. Auxiliary projection uses
the same identities as preparation. It rejects an existing conflicting
coordinate.

Treat prepared arrays and borrowed metadata as read-only. To edit a dataset
for a separate analysis, first take an independent `dataset.copy(deep=True)`.

### Observation units

`log_likelihood.response(chain, draw, obs)` has one entry per likelihood
factor, ordered by prepared `obs` ID. It refers back to respondents, units and
pairs through observation coordinates such as `obs_person_index`,
`obs_unit_index` and `obs_pair_index`. The source-row relationship preserves
the direction in which comparison answers were supplied. One recorded ranking
can contribute several factors in TIRT or GTUM. Joint ranking models use one
factor for its event. TIRTRank's stored response log likelihood integrates
its fitting auxiliaries out over the observed preference region.

The possible answers to the original task and the outcome support of a
likelihood factor are separate. For a triplet the six complete ranks and
the two outcomes of each TIRT binary comparison give different counts.
`data_coverage(details=True)` reports both. Prediction keeps the categories of
each native batch together. Use [predictive_view()](generated/pyfcirt.predictive_view.md)
for matching observed and replicated values. For a block with multiple response
supports, read the native batch arrays using `response_support` instead.

For direct native ranking distributions, a constant `orders` catalogue must
contain each permutation of the zero-based statement positions exactly once.
Each pattern belongs to one event. Padded events may contain no patterns.

### Constraint and prior binding

Preparation resolves statistical declarations against the actual entities.
Ranking declarations snapshot `reference_statements` as an immutable tuple
of integer or string IDs. Supply a collection even for a single reference.
Inactive item–trait cells have no loading entry. Shared entries have one
construction rule and can have several uses. Fixed entry values, ordered groups
and dependent bounds are explicit. For example, a 4PL upper asymptote links to
the corresponding lower asymptote. The native distribution uses that lower
bound along with its own support. For a Beta upper prior the conditional
density divides the prior density by the survival probability at the lower
asymptote. The interval transform still maps to the original upper value.
External parameter values are checked against
the same fixed and joint constraints. Fixed-value validation allows absolute
roundoff of eight machine epsilons at the supplied floating-point precision
with zero relative tolerance. Integer values must match exactly, including
comparisons between integer and floating-point arrays.

Different prior laws use the prepared entries assigned to each measurement
role. Use a model-qualified selector such as
`fc.TIRT.loading_magnitude` to select one family. Use `fc.thresholds` for
categorical TIRT and GTUM threshold prior overrides and regression targets.
Existing joint priors and ordered threshold distributions retain their joint law.
A regression target uses
its fitted predictor rows, coefficient pool and prepared target entries.
Noncentered Normal slopes require finite positive scales in every entry.
Built-in signed location intervals retain the same endpoint dtypes across
PyTensor casting policies. Native coordinate identities retain dtype information.
Known predictor encodings carry over to new respondents. Measurement parameters
normally remain shared across population groups; group-specific trait
distributions retain their own labelled axes.

Changing a specification creates a new prepared candidate. This resolves
prior and regression bindings before the graph changes. Fixed identification
values and unaffected parameter relationships carry through. Sampled results
require the specification under which they were obtained.

## Example: find the input IDs behind a coefficient

The example loads an item design with three respondents and prepares it
without sampling. The integer values in the loading identity coordinate select
the corresponding item labels.

```python
import pyfcirt as fc

bundle = fc.load_example("simulated_mirt", model="DichotomousIRT", n_persons=3)
prepared = fc.PreparedData.from_inputs(bundle.data)
item_positions = prepared.output_coords.loading_item_index.values[:3]
print(prepared.design.items[item_positions].tolist())
```

```text
['I1', 'I2', 'I3']
```

## Save and reuse

Save the result tree using xarray. Recreate the model from its original data
and model declarations, then use [attach_samples()](generated/pyfcirt.Model.attach_samples.md).
The result contains metadata and samples, while native priors, fitted formula
encoders and a live PyMC graph remain in memory. Attachment checks the supplied
sample axes, parameter identities, constraints and observation batch.
Canonical posterior variables are data variables with dimensions
`(chain, draw, *prepared_axes)` in that order. Both sample axes require
nonempty, unique, explicit labels without missing values. Partial native output selection is valid.

For recursive scoring, preserve `calibration_evidence` along with the
posterior. It records the respondents and batches covered by the incoming
approximation. Scoring checks new respondents against the verified history.
The two nonempty collections contain distinct lowercase 64-digit hexadecimal
identities. The group attribute `incoming_approximation_id` identifies the
original fit with 32 lowercase hexadecimal digits. The prepared scoring
calibration retains the incoming ID and history independently of the current
response batch. Attachment and external summaries reject conflicts with
that history, repeated respondents and contradictory calibration modes.
A saved tree alone cannot establish the historical truth of its contents.
Reusable native calibration draws also carry a coordinate identity for the
shared parameterization and native bounds. When attaching untagged draws with
`assume_same_batch=True`, verify that their native calibration coordinates match
before using them in a new approximation.
The live approximation also records the coefficient bindings and native
transforms of learned DIF strengths. Transfer checks those records and
requires coverage of the destination graph's active calibration dependencies.
The fitted prior owns a snapshot of its fixed complement. Reading
`fixed_parameters` returns a detached copy. Replacing the snapshot creates
a new `fit_id` and therefore a distinct incoming approximation.
Reconstructing the round for fitting or prior prediction also requires its
original runtime approximation.

See [Saving and reusing results](results.md) for the full workflow and
[data preparation](data.md) for the originating records.

## Respondent-level measurement regressions

A measurement parameter keeps its existing canonical entry and fixed-value
policy. The ordinary prior or measurement-level regression supplies its
baseline. Respondent-level terms supply deviations on the target's link scale.
The prepared binding identifies the measurement entry, the coefficient pool
for that entry, and the aligned respondent design row for each observation.
Fixed entries keep the declared value and have no respondent effect. The
measurement family continues to own parameter constraints and response laws.

The preparation layer resolves targets through the existing measurement
relations and fits the respondent formula through Formulae. DIF specification
passes preparation a frozen declaration per target and RHS, including any
pairwise settings and reference overrides. A frozen encoder
and coefficient identities survive a change in respondent cohort. Measurement-
and respondent-level declarations update their respective components
atomically. The graph gathers their values for the requested observations.
It saves canonical baselines and coefficient draws without materializing a
respondent-by-measurement posterior array.

Categorical offsets are zero at the encoded reference. PairwiseL1 uses one
joint contrast event per pool in a sum-to-zero group basis. Its design
subtracts the reference row of that basis from every group row. The
reference-centered matrix is part of the frozen design identity. The
prepared categorical design supplies the respondent and group counts when
the truncated L1 loading-strength default is resolved. Existing fitted
encodings retain their resolved prior when applied to new respondents.
One pool may serve multiple free parameters when sharing is explicit.
Its trait index is the common trait of its surviving targets, or `-1` when
there is no single trait. Unit uses retain all affected memberships. An
ordered threshold vector receives a common shift. Positive scales and signed
half-axis locations receive multiplicative effects via the log link.

The fitted-unit coefficients are obtained from the saved coefficient draws
and any retained hierarchical scales using their prepared pool indices.
The prepared regression exposes the residual scale block directly to construction
and analysis. A fixed scale has a block with fixed entries. An absent block
means the regression has no separate residual scale.
Explicit coefficient priors and joint contrast priors use fitted units
directly. The analysis uses the frozen encoder to compare two profiles at
the same baseline draw, then reports the difference on the parameter scale.
The fitted law records the native templates, coefficient parameterization,
scale mask and joint events separately from the encoder. For DIF, preparation
also records the coefficient families, any spike inclusion probability and
whether the strength prior permits finite density at zero for a binary contrast.
Analysis checks the requested contrast against this information.
A DIF regression may carry a single frozen strength declaration for its
free coefficient pools. Construction binds the scalar strength once and
publishes the resulting coefficients in the existing layout. Analysis and
scoring use those coefficients on the declared regression scale.

Data preparation resolves DIF anchor IDs against the selected parameter entries
before allocating coefficient pools. Anchored entries keep their ordinary
measurement bindings and receive no respondent offset for that term.
Anchor records belong to the affected binding and formula, even when a
binding has no coefficient pools. The fitted encoder carries the categorical level order and encoding used for
scoring and contrasts. See [differential item functioning](dif.md) for the public methods.
