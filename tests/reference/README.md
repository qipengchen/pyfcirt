# Frozen numerical references

These files contain generated numerical results, not third-party implementation
source. Ordinary tests read them without installing R or running MCMC.

- `mfcblockinfo_information.json`: expected probit comparison information from
  actual unmodified MFCblockInfo functions at a pinned source commit. Covers
  two-, three- and four-statement designs and several ability points.
- `mfcblockinfo_joint_information.json`: actual joint Gaussian full-ranking
  probabilities and expected block information from the same reference. Its
  numerical Hessians require different tolerances from analytic pair information;
  the original values, including numerical roundoff, are retained.
- `forcechoice_mggum_information.json`: actual ForceChoice MGGUM probabilities,
  with Fisher information independently derived by numerical differentiation.
  This is not an exported ForceChoice information function. Two derivative step
  settings check numerical stability. The reference's small distance perturbation
  is documented rather than added to the production model.
- `forcechoice_single_item.json`: actual ForceChoice single-item likelihoods.
  [The Likert tests](../models/test_likert.py) compare the fixed-parameter
  likelihoods with the independent single-item equations.
- `mirt_information.json`: actual `mirt::iteminfo` full matrices and response
  probabilities for fixed 1--4PL, MGPCM and an equivalent binary 2PL ranking
  contrast. The fixed-slope 1PL uses a 2PL item with slope one, not a separately
  fitted Rasch model.
- `rank2pl_author_information.json`: actual author `iteminfo_n` outputs from
  the supplied Rank-2PL workspace, including a numerical-derivative dyad and
  a symbolic-derivative triplet. Five-trait matrices retain inactive directions.
- `mgppm_author_information.json`: actual author triplet/tetrad probabilities
  and symbolic first derivatives, combined into expected Fisher matrices.
- `forcechoice_rank_information.json`: actual ForceChoice FCMIRT/FCGGUM
  probabilities with independently differentiated Fisher matrices, covering
  sizes 2--4 and RANK/PICK/MOLE. This is not the Fu/Joo information implementation.
  The FCGGUM helper's distance perturbation and its public fitting constraints
  are separate from the native GGUM-RANK parameterization.

Each fixture records its inputs, external source identity, parameter conventions,
runtime and output provenance. A reference update must preserve that distinction
and explain any change in numerical tolerances. Never regenerate expected arrays
using the production function being tested. Comparing matrices requires the same
response unit, category law, parameter scale and nuisance conditioning.

- `gtum_stan_likelihood.json`: actual CmdStan 2.40.0 fixed-parameter outputs
  from the original author GTUM binary/graded functions and complete exported
  declarations. All 378 function-category points and 126 whole-declaration points
  retain their inputs, source/tool/CSV hashes and category mappings. This is a
  new reference execution, rather than historical Stan output or a posterior
  comparison. It follows the [GTUM article](https://doi.org/10.1177/10944281231210481).
  Native tests compare every probability, all graded log values and binary log
  values with reference probabilities in `[1e-6, 1-1e-6]`. The original binary
  source uses subtractive complements that can lose tail-log precision. A stable
  scalar logistic-interval equation independently checks all 504 log values in
  [tests/models/thurstonian/test_gtum.py](../models/thurstonian/test_gtum.py).
  Ordinary tests read the frozen outputs without Stan.

External conditional and joint Gaussian ranking information checks live in
[tests/analysis/test_information_references.py](../analysis/test_information_references.py).
[tests/analysis/test_information.py](../analysis/test_information.py) covers
analytic results, derivatives, reversed scales and missingness. Gaussian
integration and ranking geometry have separate checks in
[test_normal.py](../models/thurstonian/test_normal.py) and
[test_rank.py](../models/thurstonian/test_rank.py).

- `betareg_information.json`: original pinned betareg expected mean-coefficient
  information from unmodified R fitfun/hessfun expressions evaluated at fixed
  coefficients. Covers logit/probit links and three fixed precision values;
  retains per-response and summed matrices. Precision is conditioned on, not
  eliminated through a nuisance-parameter inverse. No optimization or MCMC.

## Independent equations and archives

The scalar MGPPM reference in `mgppm.py` enumerates compatible one-based orders.
The [enumeration and gradient checks](../models/test_event_probabilities.py)
cover the linear, GGUM and partial-event equations formerly in `composition.py`.
`sequential.py` also computes the successive-choice products independently.

`rankings.py` retains `normal_ranking_event` from revision `a09ff20` as an archived
derivation. It obtains iid Gaussian event probabilities by symmetry and mean
derivatives by quadrature of normal order statistics. The active regional
integration checks use different methods. Only `order_arrays` from that module
is used by the current suite.

`legacy_shared_mixed.json`, `lkj_pymc632.json`, `r2jags_source.json` and
`r2jags_dic.R` preserve historical mixed-model outputs, LKJ cases and R2jags
source and post-processing provenance. They have no active ordinary test consumer.
