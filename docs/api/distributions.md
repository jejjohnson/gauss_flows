# Base Distributions

A normalizing flow needs a tractable **base distribution** $p_Z$ to push forward through its
bijections. The default is a standard normal (`flowjax.distributions.Normal`), but a richer
or structured base can shorten the flow it has to learn. These distributions expose
`log_prob` and `sample` and plug into any FlowJax
[`Transformed`](https://danielward27.github.io/flowjax/) or the package's `SurVAEFlow`
container as the `base_dist` argument.

## Euclidean bases

`LowRankGaussian` is $\mathcal{N}(\gvect{\mu}, \mat{W} \mat{W}^\top + \gmat{\Psi})$ with a loading $\mat{W} \in \mathbb{R}^{D \times K}$ and a noise covariance $\gmat{\Psi} = \mathrm{diag}(\gvect{\psi})$: isotropic noise ($\gvect{\psi} = \sigma^2 \vect{1}$, `noise="isotropic"`) is probabilistic PCA, and a free diagonal (`noise="diagonal"`) is factor analysis. Its covariance is a `gaussx_linalg.LowRankUpdate`, so gaussx evaluates the density by the Woodbury identity and the matrix-determinant lemma with the $K \times K$ capacitance $\mat{M} = \mat{I} + \mat{W}^\top \gmat{\Psi}^{-1} \mat{W}$,

$$
\gmat{\Sigma}^{-1} = \gmat{\Psi}^{-1} - \gmat{\Psi}^{-1} \mat{W} \mat{M}^{-1} \mat{W}^\top \gmat{\Psi}^{-1}, \text{ and } \log \det \gmat{\Sigma} = \sum_{i=1}^{D} \log \psi_i + \log \det \mat{M},
$$

at $O(DK^2 + K^3)$ cost, without forming the $D \times D$ covariance. It replaces `GaussianPCA` (`GaussianPCA(key, event_shape, latent_dim, log_sigma_init=…)` is now `LowRankGaussian(key, event_shape, rank, log_noise_scale_init=…)`). `AbstractOperatorGaussian` is its base: a subclass builds the covariance operator $\gmat{\Sigma}$, and the base takes the log-density from `gaussx_infer.gaussian_log_prob` and the draws from `gaussx_infer.sample_mvn`, both dispatched on the structure of $\gmat{\Sigma}$.

`GaussianMixture` is a 1-D mixture used as a marginal target. Its component scales or Cholesky factors (`scale_tril`) and its weights are `paramax.Parameterize` leaves of `gauss_flows_maps.reparam` (an `exp`-diagonal `CholeskyFactor` or `Reparametrised("exp")`, and a `Simplex`), and `GaussianMixture.from_fitted` starts one from fitted means, scales and weights. The conditional variants emit
mean/scale from a context vector for amortised inference and class-conditional flows.

`ConditionalDiagGaussian` draws $\vect{x} = \gvect{\beta}(\vect{c}) + \gvect{\gamma}(\vect{c}) \odot \gvect{\epsilon}$ with $\gvect{\epsilon} \sim \mathcal{N}(\vect{0}, \mat{I})$, where $(\gvect{\gamma}, \gvect{\beta})$ come from the shared [`AffineModulation`](conditioning.md) of the context. Its readout starts at zero, so the distribution is $\mathcal{N}(\vect{0}, \mat{I})$ for every context at initialisation.

::: gauss_flows_models.distributions.LowRankGaussian

::: gauss_flows_models.distributions.AbstractOperatorGaussian

::: gauss_flows_models.distributions.GaussianMixture

::: gauss_flows_models.distributions.ConditionalDiagGaussian

::: gauss_flows_models.distributions.ClassCondDiagGaussian

## State-space bases

`LinearGaussianSSM` is the distribution of a whole series $y_{1:T}$ under a linear-Gaussian state-space model, $s_t = A_t s_{t-1} + q_t$ and $y_t = H_t s_t + v_t$ with $q_t \sim \mathcal{N}(0, Q_t)$ and $v_t \sim \mathcal{N}(0, R_t)$. Its event shape is $(T, M)$ and its `log_prob` is the marginal likelihood $\log p(y_{1:T})$ computed by `gaussx_infer.kalman_filter`, in $O(T N^3)$ for a state of size $N$. Each matrix is shared by all steps or stacked over time. With `masked=True` it takes a boolean $(T, M)$ observation mask as its condition and scores only the observed entries, which is the masked base [`normalizing_kalman_filter`](flows.md#normalizing-kalman-filter) expects. `LinearGaussianSSM.from_sde` builds the Gaussian process of a gaussx `SDEKernel` (such as `gaussx_infer.MaternSDE`) at irregular times, so its density equals $\mathcal{N}(y; 0, K + \sigma_v^2 I)$ with $K$ the kernel matrix at those times.

::: gauss_flows_models.distributions.LinearGaussianSSM

## Gaussian Markov random fields

`GMRFBase` wraps one of gaussx's Gaussian Markov random fields (`GaussianMRF`, `IntrinsicGMRF`, `BYM2GMRF` or `ConstrainedGMRF`), $x \sim \mathcal{N}(\mu, \Lambda^{-1})$ with a sparse or structured precision $\Lambda$, so that a flow over a gridded field starts from a Matérn or AR(1) field and its bijections only learn what the Gaussian field cannot express. `log_prob` and `sample` are the field's, so they use whatever structure the precision has; the field's array leaves ($\mu$ and the arrays inside $\Lambda$, such as $\kappa$ and $\tau$) are trainable like any other flow parameter. An intrinsic field is improper and is a valid base only on its constrained subspace, so `GMRFBase` raises `ValueError` for an `IntrinsicGMRF` or `BYM2GMRF` with `constraint="none"`. `GaussianFieldLike` is the `Protocol` that says what the wrapper uses: an `event_shape`, `log_prob` and `sample`.

A Matérn field on a regular grid solves $(\kappa^2 - \Delta)^{\alpha/2}\, \tau\, x = \mathcal{W}$ (Lindgren, Rue and Lindström, 2011), and gaussx's `spde_precision_grid` builds its precision; an AR(1) chain comes from `ar1_precision`. Here the field is a Matérn field on a 64 × 64 grid ($\alpha = 2$, $\kappa = 0.2$ per cell, $\tau = 1$), the base of a flow over the flattened grid:

```python
import gaussx_infer
import gaussx_linalg
import jax.numpy as jnp
import jax.random as jr
from flowjax.bijections import Affine
from flowjax.distributions import Transformed
from gauss_flows_models.distributions import GMRFBase

# Λ: Matérn SPDE precision on the grid, as an operator on the 4096 cells
precision = gaussx_linalg.spde_precision_grid((64, 64), kappa=0.2, tau=1.0, alpha=2)

# x ~ 𝒩(0, Λ⁻¹), the base of a flow over the grid; event shape (4096,)
base = GMRFBase(gaussx_infer.GaussianMRF(jnp.zeros(64 * 64), precision))

# a flow whose bijections learn what the Gaussian field cannot express
flow = Transformed(base, Affine(jnp.zeros(64 * 64), jnp.ones(64 * 64)))
samples = flow.sample(jr.key(0), (4,))  # (4, 4096)
log_prob = flow.log_prob(samples)  # (4,)
```

::: gauss_flows_models.distributions.GMRFBase

::: gauss_flows_models.distributions.GaussianFieldLike

## Structured Gaussian bases

`StructuredGaussian` is $\mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$ for any lineax or gaussx covariance operator, so a flow over a gridded field or a long series can start from a base that already carries its correlation, and the bijections only learn what a Gaussian cannot express. Like `LowRankGaussian`, it is an `AbstractOperatorGaussian`: `gaussx_infer.sample_mvn` draws $\vect{x} = \gvect{\mu} + \mat{L} \vect{z}$ with $\mat{L} \mat{L}^\top = \gmat{\Sigma}$ chosen by structure, and `gaussx_infer.gaussian_log_prob` chooses the solve and the log-determinant by structure. The operator's array leaves (a Toeplitz column, Kronecker factors, …) are trainable; keeping $\gmat{\Sigma}$ positive definite while they train is the caller's choice of parameterisation.

| Covariance | Typical base | Exact draw | Log-density |
| --- | --- | --- | --- |
| `gaussx_linalg.Toeplitz` | stationary series on a regular grid | $O(D \log D)$, by FFT | dense, $O(D^3)$ |
| `gaussx_linalg.Kronecker` | separable space × time | per-factor eigendecompositions | structured |
| `gaussx_linalg.KroneckerSum` | separable 2-D field | per-factor eigendecompositions | structured |
| `gaussx_linalg.BlockTriDiag` | Markov chain | $O(B d^3)$; dense inside a flow | $O(B d^3)$ |
| `gaussx_linalg.LowRankUpdate` | `LowRankGaussian` | base's cost + $O(DK)$ | $O(DK^2)$ |

The "dense" entries are gaussx v0.8.4's: it has no structured solve or log-determinant for a Toeplitz operator, and its block-tridiagonal draw falls back to the dense square root of $\gmat{\Sigma}$ in a way that `jax.vmap` evaluates for every draw, which is how a FlowJax `Transformed` samples its base. The class docstring has the details.

::: gauss_flows_models.distributions.StructuredGaussian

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
