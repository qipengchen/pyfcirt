# Measurement models

Declare a response law by its canonical name or a configuration object. [Native distribution classes](distributions.md) use the same laws in caller-owned PyMC graphs.

For models that expose `reference_statements`, provide a tuple, set or frozenset
of statement IDs. The model declaration stores sets and frozensets as tuples in
a stable order for calibration reuse.

## Choose a response law

Three choices describe an FC model: how it represents a block, the response
process it assumes, and the response format used in the questionnaire. Dominance
models describe monotonic endorsement or utility; ideal-point (unfolding) models
allow endorsement or utility to peak near a statement's location.

| Model name | Block decomposition | Response process | Test / response format | Likelihood unit |
| --- | --- | --- | --- | --- |
| [TIRT](../models/tirt.md) | Pairwise | Dominance | RANK, PICK, MOLE; binary, graded or continuous pair ratings | Statement pair |
| [TIRTRank](../models/tirt_rank.md) | Pairwise | Dominance | RANK, PICK, MOLE | Joint block response |
| [2PLM-RANK](../models/two_pl_rank.md) (`TwoPLRank`) | Sequential | Dominance | RANK, PICK, MOLE | Joint block response |
| [GGUM-RANK](../models/ggum_rank.md) (`GGUMRank`) | Sequential | Ideal point | RANK, PICK, MOLE | Joint block response |
| [GTUM](../models/gtum.md) | Pairwise | Ideal point | RANK, PICK, MOLE; binary, graded or continuous pair ratings | Statement pair |
| [MGPPM](../models/mgppm.md) | Ranking pattern | Dominance | RANK, PICK, MOLE; graded ratings for two-statement blocks | Joint block response |
| [Dichotomous IRT](../models/single_items.md#dichotomous-irt) (1PL–4PL) | — | Dominance | Binary item responses | Individual item |
| [GPCM](../models/single_items.md#gpcm) | — | Dominance | Ordered item categories | Individual item |
| [GGUM](../models/single_items.md#ggum) | — | Ideal point | Ordered item categories | Individual item |

The sequential-selection, pairwise-comparison and ranking-pattern distinction
follows [Furr and Fu (2025)](https://doi.org/10.1017/psy.2025.10054).
Block decomposition applies to FC blocks; individual-item models have no such
decomposition. TIRTRank evaluates the Gaussian comparison relations jointly. TIRT and GTUM use
a composite likelihood when ranking-derived comparisons are multiplied; their
pair factors are not a joint ranking probability. Continuous pair ratings use
their Beta links. These are the formats supported by the package; model-specific
notes give the likelihoods and assumptions.


## Forced-choice: dominance

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.TIRT
   ~pyfcirt.TIRTRank
   ~pyfcirt.TwoPLRank
   ~pyfcirt.MGPPM
```

## Forced-choice: ideal point

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.GGUMRank
   ~pyfcirt.GTUM
```

## Binary and ordinal responses

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.DichotomousIRT
   ~pyfcirt.GPCM
   ~pyfcirt.GGUM
```

## Identification

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.IdentificationWarning
```

See [Models](../models/index.md) for the mathematical notes by measurement family.
