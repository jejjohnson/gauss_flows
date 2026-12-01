# Base Distributions

A normalizing flow needs a tractable **base distribution** $p_Z$ to push forward through its
bijections. The default is a standard normal (`flowjax.distributions.Normal`), but a richer
or structured base can shorten the flow it has to learn. These distributions expose
`log_prob` and `sample` and plug into any FlowJax
[`Transformed`](https://danielward27.github.io/flowjax/) or the package's `SurVAEFlow`
container as the `base_dist` argument.

## Euclidean bases

`GaussianPCA` is a low-rank-plus-diagonal Gaussian, $\Sigma = W W^\top + \sigma^2 I$, whose
`log_prob` uses the Woodbury identity to avoid forming the full $D\times D$ covariance.
`GaussianMixture` is a 1-D mixture used as a marginal target. The conditional variants emit
mean/scale from a context vector for amortised inference and class-conditional flows.

::: gauss_flows_models.distributions.GaussianPCA

::: gauss_flows_models.distributions.GaussianMixture

::: gauss_flows_models.distributions.ConditionalDiagGaussian

::: gauss_flows_models.distributions.ClassCondDiagGaussian

## State-space bases

`LinearGaussianSSM` is the distribution of a whole series $y_{1:T}$ under a linear-Gaussian state-space model, $s_t = A_t s_{t-1} + q_t$ and $y_t = H_t s_t + v_t$ with $q_t \sim \mathcal{N}(0, Q_t)$ and $v_t \sim \mathcal{N}(0, R_t)$. Its event shape is $(T, M)$ and its `log_prob` is the marginal likelihood $\log p(y_{1:T})$ computed by `gaussx.kalman_filter`, in $O(T N^3)$ for a state of size $N$. Each matrix is shared by all steps or stacked over time. With `masked=True` it takes a boolean $(T, M)$ observation mask as its condition and scores only the observed entries, which is the masked base [`normalizing_kalman_filter`](flows.md#normalizing-kalman-filter) expects. `LinearGaussianSSM.from_sde` builds the Gaussian process of a gaussx `SDEKernel` (such as `gaussx.MaternSDE`) at irregular times, so its density equals $\mathcal{N}(y; 0, K + \sigma_v^2 I)$ with $K$ the kernel matrix at those times.

::: gauss_flows_models.distributions.LinearGaussianSSM

## Manifold (sphere) distributions

Distributions on the unit sphere $\mathbb{S}^{d}\subset\mathbb{R}^{d+1}$ for directional data
and global flows. The von Mises–Fisher density $p(x)\propto\exp(\kappa\,\mu^\top x)$
concentrates around a mean direction $\mu$ with concentration $\kappa$; `UniformOnSphere` is
its $\kappa\to 0$ limit. The exp/log maps and tangent basis below move between the manifold
and its tangent plane for building flows in local coordinates.

::: gauss_flows_models.distributions.VonMisesFisher

::: gauss_flows_models.distributions.UniformOnSphere

::: gauss_flows_maps.sphere.expmap_sphere

::: gauss_flows_maps.sphere.logmap_sphere

::: gauss_flows_maps.sphere.tangent_basis
