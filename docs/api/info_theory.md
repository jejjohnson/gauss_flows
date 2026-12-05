# Information Theory

A Gaussianization flow is also an **information-theoretic estimator**. Because the flow gives a
tractable density, differential entropy follows from the Monte-Carlo identity

$$
H(X) \;=\; -\,\mathbb{E}_{x\sim p_X}\big[\log p_X(x)\big]
\;\approx\; -\frac{1}{N}\sum_{i=1}^{N}\log p_X(x_i),\qquad x_i \sim p_X,
$$

and total correlation, mutual information, KL, and negentropy reduce to combinations of
entropies. This module offers three families that share the measures but differ in how the
density is obtained.

## Flow-based (Monte-Carlo) estimators

Estimate a measure from a trained flow by sampling and scoring. Each takes the flow, a sample
count `n_samples`, and a `key`; the estimate's variance shrinks as $O(1/\sqrt{N})$.

::: gauss_flows_models.info_theory.entropy

::: gauss_flows_models.info_theory.total_correlation

::: gauss_flows_models.info_theory.mutual_information

::: gauss_flows_models.info_theory.kl_divergence

::: gauss_flows_models.info_theory.negentropy

## Analytical Gaussian closed forms

Exact values for (multivariate) Gaussians — useful as ground truth in tests and as a baseline.
For a covariance $\Sigma$ the differential entropy is
$H = \tfrac12\log\!\big((2\pi e)^D\,|\Sigma|\big)$, and total correlation / mutual information
follow from the log-determinant gap between the joint and its marginals.

The four Gaussian forms are computed with [gaussx](https://github.com/jejjohnson/gaussx): `gaussian_entropy` and `gaussian_kl_divergence` call `gaussx_infer.gaussian_entropy` and `gaussx_infer.gaussian_kl`, and `gaussian_total_correlation` and `gaussian_mutual_information` are differences of `gaussx_infer.gaussian_entropy` values. Every covariance argument accepts either a dense array of shape $(D, D)$, which is wrapped as a positive-semidefinite `lineax.MatrixLinearOperator`, or a lineax operator, so a diagonal, low-rank-plus-diagonal, Kronecker or banded covariance keeps its structure through the log-determinant and the solves. The marginal variances of total correlation are read with `gaussx_linalg.diag`. The diagonal blocks of mutual information keep the structure of a diagonal, tagged or low-rank-plus-diagonal covariance, and any other operator is densified to cut the blocks out.

::: gauss_flows_models.info_theory.gaussian_entropy

::: gauss_flows_models.info_theory.gaussian_total_correlation

::: gauss_flows_models.info_theory.gaussian_mutual_information

::: gauss_flows_models.info_theory.gaussian_kl_divergence

## RBIG-way reductions

The original RBIG estimators read a measure off the **total-correlation reduction** achieved by
each Gaussianization layer, accumulated across the stack rather than scored from the final
density. `information_reduction` is the per-pair building block; the others sum it along a
fitted flow.

::: gauss_flows_models.info_theory.information_reduction

::: gauss_flows_models.info_theory.total_correlation_reduction

::: gauss_flows_models.info_theory.entropy_reduction

::: gauss_flows_models.info_theory.kl_divergence_reduction
