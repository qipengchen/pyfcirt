# 2PLM-RANK

These supplementary notes explain the successive-choice response law and
shared-statement constraints. The [2PLM-RANK example](../tutorials/two_pl_rank_workflow.ipynb)
fits the model to observed HEXACO triplets and shows the fitted statement
endorsement curves.

## Response probabilities

For respondent $p$ and statement $i$, define log endorsement odds

$$
\ell_{pi}=\lambda_i\theta_{p,t(i)}-\beta_i,
\qquad \lambda_i=q_i a_i.
$$

Here $a_i$ is the loading magnitude and $q_i$ is the design keying sign.
Increasing the intercept $\beta_i$ lowers statement utility by the same amount.
For a complete preference order $r$ of a block with $K$ statements,

$$
P(r)=\prod_{h=1}^{K-1}
\frac{\exp(\ell_{p,r_h})}
{\sum_{s=h}^{K}\exp(\ell_{p,r_s})}.
$$

Blocks of two or more statements support RANK, PICK and MOLE. PICK and MOLE
probabilities sum over compatible complete orders. For two
statements this reduces to the logistic probability of the utility difference.
For larger blocks the sequential law differs from MGPPM's score-weighted
ranking-pattern softmax.

## Priors and identification

The default `loading_magnitude` prior is $\operatorname{LogNormal}(0,0.5)$.
Free intercepts use the `ranking_intercept` prior role with
$\mathcal N(0,2^2)$. The parameter `kind` is `statement_intercept`.

A reused statement shares its loading and intercept across blocks. Preparation
fixes one intercept to zero per connected set of statements. Use
`reference_statements` to select that statement by ID. By default, preparation
uses the first statement in the component. A single-trait component also
requires a `fix_loading` design anchor.

## Reference

Zheng, C., Liu, J., Li, Y., Xu, P., Zhang, B., Wei, R., Zhang, W., Liu, B., & Huang, J. (2024). A 2PLM-RANK multidimensional forced-choice model and its fast estimation algorithm. *Behavior Research Methods, 56*(6), 6363–6388. <https://doi.org/10.3758/s13428-023-02315-x>

The response law follows its successive-choice construction.
