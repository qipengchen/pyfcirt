# GGUM-RANK

These supplementary notes explain GGUM-RANK's unfolding odds, threshold
convention and comparison projections. Start with the
[GGUM-RANK example](../tutorials/ggum_rank_workflow.ipynb) for the parameter meanings,
default priors, format support and a simulated ranking analysis.

Location sides are substantive assumptions, independent of dominance keying.
Declare them with `side + ~`, `side - ~` or `side 0 ~` in a
[design string](../reference/generated/pyfcirt.ResponseTable.md), or in the
statement table. They cannot be inferred from observed response codes.

## Response probabilities

For statement $i$ with loading magnitude $a_i$, location $\delta_i$ and
threshold $\tau_i$, define

$$
x_{pi}=a_i\bigl(\theta_{p,t(i)}-\delta_i\bigr),
\qquad
\ell_{pi}=\log\bigl(e^{x_{pi}}+e^{2x_{pi}}\bigr)
-a_i\tau_i-\log\bigl(1+e^{3x_{pi}}\bigr).
$$

These are log endorsement odds from the binary unfolding response model.
The complete-ranking probability uses the same successive-choice normalization
as [2PLM-RANK](two_pl_rank.md#response-probabilities), substituting these odds.
Blocks of two or more statements support RANK, PICK and MOLE. PICK and MOLE
probabilities sum over compatible complete orders.

## Priors and identification

The default `loading_magnitude` prior is $\operatorname{LogNormal}(0,0.25)$
and the default `threshold` prior is $\mathcal N(0,2^2)$. The
`location_positive` and `location_negative` roles use Normal priors with means
$2$ and $-2$ and standard deviation $1$, truncated to their respective sides of
zero. The `location_free` role uses $\mathcal N(0,1)$.

Repeated statements share their parameters across blocks. Preparation fixes one
statement threshold to zero per connected set of statements. Use
`reference_statements` to select that statement by ID. An empty value uses the
first statement in each component.

## Reference

Lee, P., Joo, S.-H., Stark, S., & Chernyshenko, O. S. (2019). GGUM-RANK statement
and person parameter estimation with multidimensional forced choice triplets.
*Applied Psychological Measurement, 43*(3), 226–240.
[doi:10.1177/0146621618768294](https://doi.org/10.1177/0146621618768294).
Equations 1–2 describe pair and triplet choice probabilities.
