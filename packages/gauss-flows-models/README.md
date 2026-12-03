<div align="center">

<img alt="gauss-flows-models" src="../../docs/assets/icon-models.svg" width="120">

# gauss-flows-models

**Normalizing-flow models for JAX: Gaussianization flows and RBIG, SurVAE flows, FFJORD, structured Gaussian bases, filters in Gaussianized coordinates and information measures, on gauss-flows-maps, flowjax, gaussx and diffrax.**

[![Tests](https://github.com/jejjohnson/gauss_flows/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/gauss_flows/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/gauss_flows/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/typecheck.yml)
[![Docs](https://github.com/jejjohnson/gauss_flows/actions/workflows/pages.yml/badge.svg)](https://jejjohnson.github.io/gauss_flows/)
[![codecov](https://codecov.io/gh/jejjohnson/gauss_flows/branch/main/graph/badge.svg)](https://codecov.io/gh/jejjohnson/gauss_flows)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../../LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

📖 [Documentation](https://jejjohnson.github.io/gauss_flows/) ·
🌀 [Flows API](https://jejjohnson.github.io/gauss_flows/reference/flows/) ·
📏 [Information theory API](https://jejjohnson.github.io/gauss_flows/reference/info_theory/) ·
🗂️ [Capability index](https://jejjohnson.github.io/gauss_flows/reference/capabilities/) ·
🧭 [Design](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_layout.md)

</div>

---

A sample of a few correlated, non-Gaussian variables (retrieval errors, an ensemble of model states, a set of climate indices) rarely comes with its density. Without the density there is no likelihood to score a new scene, no entropy to say how spread the sample is, and no total correlation to say how much its variables share. gauss-flows-models fits that density as a normalizing flow, a base density seen through a chain of layers, whose log-likelihood has one term per layer,

```math
\log p_\theta(\mathbf{x}) \ge \mathbb{E}[\log p(\mathbf{z}_L) + \sum_{\ell=1}^{L} \mathcal{V}_\ell]
```

where $`\mathbf{x} = \mathbf{z}_0 \in \mathbb{R}^{D}`$ is one sample, layer $`\ell`$ takes $`\mathbf{z}_{\ell-1}`$ to $`\mathbf{z}_\ell`$, $`\theta`$ holds the layers' parameters, $`\mathcal{V}_\ell`$ is the term layer $`\ell`$ contributes (its log-determinant for a bijection, a likelihood contribution for a surjection or a stochastic layer), the expectation $`\mathbb{E}`$ is over the draws of the stochastic layers, and $`p(\mathbf{z}_L)`$ is the base density, a standard Gaussian unless a structured one is given. The bound is an equality when every layer is exact, as in every flow built from bijections alone, where the sum is $`\log \lvert \det \mathbf{J}_{T_\theta}(\mathbf{x}) \rvert`$ for the whole map $`T_\theta`$ and its Jacobian $`\mathbf{J}_{T_\theta}(\mathbf{x}) \in \mathbb{R}^{D \times D}`$. The flow is then the object that every other question is asked of.

```python
# Shapes: N samples; D dims
# (x_train and the keys as in the quickstart)

# today (gauss-flows-models)
# T = G_L ∘ R_L ∘ ⋯ ∘ G_1 ∘ R_1, fitted one block at a time in closed form
warm = fit_rbig(x_train, n_layers=4)
# today (gauss-flows-models)
# θ̂ = argmax_θ Σ_n log p_θ(x_n), started from the closed-form fit
tuned, losses = fit_gaussianization_flow(fit_key, warm, x_train)
# today (gauss-flows-models)
# H(p_θ̂) ≈ −(1/S) Σ_s log p_θ̂(x_s), x_s ~ p_θ̂
flow_entropy = entropy(tuned, n_samples=5000, key=mc_key)
```

None of it is a new framework. The layers are [`gauss-flows-maps`](../gauss-flows-maps/README.md)' bijections and surjections, and every flow and base is a [`flowjax`](https://github.com/danielward27/flowjax) distribution, so `log_prob` and `sample` work on all of them, and `fit_gaussianization_flow` trains any of them, `SurVAEFlow` included. The Gaussian bases take their log-densities and draws from [`gaussx`](https://github.com/jejjohnson/gaussx) on [`lineax`](https://github.com/patrick-kidger/lineax) operators, so a low-rank or Kronecker covariance is not densified for it; the filters run gaussx's Kalman filters and ensemble analysis, and `FFJORD` integrates its ODE with [`diffrax`](https://github.com/patrick-kidger/diffrax) and takes the divergence as a gaussx trace.

gauss-flows-models is one package of the gauss_flows workspace; the [workspace README](../../README.md) introduces it with the other.

<p align="center"><img src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_models_overview/gauss_flows_models_overview.png" alt="gauss-flows-models in one picture: you supply samples, the layers, a base and optionally a time series; a chain of layers over a base is a density, fitted by likelihood or block by block, over a base that may be structured, and read for what it says; five public modules hold the flows, the fits, the bases, the filters and the information measures; out come the density, samples, filtered states, information measures and a NumPyro distribution through pyrox-flows; gauss-flows-maps, flowjax and equinox, gaussx and lineax, and diffrax underneath" width="100%"></p>

## 🌟 Highlights

- 🌀 **Flows in one call**: `gaussianization_flow` (mixture-CDF marginals and rotations), `coupling_gaussianization_flow` (spline couplings and permutations) and `iterative_rbig`, each a flowjax `Transformed` built with `Scan`, so the depth costs one compiled layer.
- 🧱 **Flows that change dimension**: `SurVAEFlow` chains bijections with surjections and stochastic layers and reports whether its `log_prob` is exact or a lower bound; `ClassCondFlow` adds a per-class base.
- 🎯 **Two ways to fit**: `fit_rbig` fits block by block in closed form (a PCA rotation, then a Gaussian mixture per coordinate by EM), `fit_rbig_coupling` does the same for a coupling flow, and `fit_gaussianization_flow` trains any flow by maximum likelihood with early stopping, from either start.
- 🌊 **Continuous flows**: `FFJORD` on a diffrax ODE solve with a choice of solver and adjoint, its divergence exact or by Hutchinson's estimator, and the vector fields `DiffeqMLP` and `DiffeqConcat`.
- 🧮 **Structured Gaussian bases**: `LowRankGaussian` (probabilistic PCA or factor analysis), `StructuredGaussian` for any gaussx covariance operator, `GMRFBase` over a gaussx Gaussian Markov random field and `LinearGaussianSSM` over a whole time series, beside `GaussianMixture`, conditional diagonals and the sphere's `VonMisesFisher` and `UniformOnSphere`.
- 🛰️ **Filters in Gaussianized coordinates**: `normalizing_kalman_filter` (de Bézenac et al., 2020), `TransformFilter`, and `ConjugateTransformFilter` with `rbig_conjugate_filter`, which runs the ensemble Kalman analysis where the ensemble is Gaussian (Chipilski, 2025).
- 📏 **Information measures**: `entropy`, `total_correlation`, `mutual_information`, `kl_divergence` and `negentropy` by Monte Carlo from a fitted flow, and their Gaussian closed forms (`gaussian_entropy` and the rest) on gaussx operators.

## 📐 One density, five questions

| Question | Equation | Module | Start from |
|---|---|---|---|
| Which map? | $`T_\theta`$ built from layers, or the solution of an ODE | `flows` | `gaussianization_flow`, `SurVAEFlow`, `FFJORD` |
| Which parameters? | $`\hat{\theta} = \mathrm{argmax}_\theta \sum_n \log p_\theta(\mathbf{x}_n)`$, or one block at a time in closed form | `inference` | `fit_gaussianization_flow`, `fit_rbig` |
| Which base? | $`p(\mathbf{z}) = \mathcal{N}(\mathbf{z} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma})`$ with $`\boldsymbol{\Sigma}`$ an operator | `distributions` | `LowRankGaussian`, `StructuredGaussian`, `GMRFBase` |
| How does it evolve? | a Kalman filter on $`\mathbf{z}_t = T(\mathbf{x}_t)`$ | `filters` | `normalizing_kalman_filter`, `TransformFilter` |
| What does it say? | $`H(\mathbf{x}) = -\mathbb{E}[\log p_\theta(\mathbf{x})]`$, $`\mathrm{TC}`$, $`I`$, $`\mathrm{KL}`$ | `info_theory` | `entropy`, `total_correlation`, `mutual_information` |

The measures rest on how entropy changes under a map. For $`\mathbf{z} = T(\mathbf{x})`$,

```math
H(\mathbf{x}) = H(\mathbf{z}) - \mathbb{E}_{\mathbf{x}}[\log \lvert \det \mathbf{J}_T(\mathbf{x}) \rvert]
```

so a flow that sends $`\mathbf{x}`$ to a known base knows the entropy of $`\mathbf{x}`$ too. The total correlation, how much the $`D`$ coordinates share, is the gap between the marginal entropies and the joint one,

```math
\mathrm{TC}(\mathbf{x}) = \sum_{d=1}^{D} H(x_d) - H(\mathbf{x})
```

which is zero exactly when the coordinates are independent. RBIG removes it block by block, which is why its fit and the measure come from the same algorithm (Laparra et al., 2011).

## 📥 Install

gauss-flows-models is not on PyPI; the stack pins it by git tag. It brings in `gauss-flows-maps`, JAX, Equinox, flowjax, paramax, diffrax, lineax and gaussx, and needs Python 3.12 or 3.13. It has no extras. It depends on `gauss-flows-maps` by name, so install both from the same tag:

```bash
pip install "gauss-flows-maps @ git+https://github.com/jejjohnson/gauss_flows.git@gauss-flows-maps-v0.3.0#subdirectory=packages/gauss-flows-maps" "gauss-flows-models @ git+https://github.com/jejjohnson/gauss_flows.git@gauss-flows-models-v0.3.0#subdirectory=packages/gauss-flows-models"
```

A uv project names both in `[tool.uv.sources]`, because uv resolves the `gauss-flows-maps` requirement by name:

```toml
[tool.uv.sources]
gauss-flows-maps = { git = "https://github.com/jejjohnson/gauss_flows.git", tag = "gauss-flows-maps-v0.3.0", subdirectory = "packages/gauss-flows-maps" }
gauss-flows-models = { git = "https://github.com/jejjohnson/gauss_flows.git", tag = "gauss-flows-models-v0.3.0", subdirectory = "packages/gauss-flows-models" }
```

## 🔥 Quickstart: closed form first, then maximum likelihood

The data are three independent sources $`\mathbf{s} \in \mathbb{R}^{3}`$, each $`s_d \sim \mathrm{Laplace}(0, 1)`$, mixed by a fixed $`\mathbf{W} \in \mathbb{R}^{3 \times 3}`$ into $`\mathbf{x} = \mathbf{W} \mathbf{s}`$, whose entropy is $`H(\mathbf{x}) = 3 (1 + \log 2) + \log \lvert \det \mathbf{W} \rvert`$ exactly. RBIG fits four blocks to 5,000 samples with no gradients: in block $`\ell`$ the rotation $`R_\ell`$ comes from a PCA of the current samples and the marginal step $`G_\ell`$ from a Gaussian mixture fitted to each coordinate by EM. Maximum likelihood then refines that flow. We score both by the cross-entropy $`-\frac{1}{N} \sum_n \log p(\mathbf{x}_n)`$ on 1,000 held-out samples, which lies above $`H(\mathbf{x})`$ by the KL divergence from the data to the fit.

```python
import einx
import jax.numpy as jnp
import jax.random as jr
from gauss_flows_models.inference import fit_gaussianization_flow, fit_rbig


# Shapes: N = 6,000 samples (5,000 to fit, 1,000 held out); D = 3 dims
data_key, fit_key = jr.split(jr.key(0))

# x_n = W s_n, with s_nd ~ Laplace(0, 1)
# → (N, D)
sources = jr.laplace(data_key, (6000, 3))
mixing = jnp.array([[1.0, 0.6, 0.2], [0.0, 1.0, 0.5], [0.3, 0.0, 1.0]])
samples = einx.dot("sample source, dim source -> sample dim", sources, mixing)
x_train, x_test = samples[:5000], samples[5000:]

# H(x) = D (1 + log 2) + log |det W|
# → ()
exact_entropy = 3 * (1 + jnp.log(2.0)) + jnp.linalg.slogdet(mixing)[1]

# today (gauss-flows-models)
# T = G_4 ∘ R_4 ∘ ⋯ ∘ G_1 ∘ R_1, each R_ℓ by PCA and each G_ℓ by EM, no gradients
warm = fit_rbig(x_train, n_layers=4, n_components=8)
# today (gauss-flows-models)
# θ̂ = argmax_θ Σ_n log p_θ(x_n), started from the RBIG fit
tuned, losses = fit_gaussianization_flow(
    fit_key, warm, x_train, learning_rate=5e-3, show_progress=False
)

# −(1/N_test) Σ_n log p(x_n) on the held-out samples, for each fit
# (N_test, D) → ()
warm_cross_entropy = -warm.log_prob(x_test).mean()
tuned_cross_entropy = -tuned.log_prob(x_test).mean()

print(f"{exact_entropy:.3f} {warm_cross_entropy:.3f} {tuned_cross_entropy:.3f}")
```

This prints `5.109 5.298 5.221`: the exact entropy in nats, the closed-form RBIG fit 0.19 nats above it, and the refined fit 0.11 nats above it. Most of the remaining gap is the sharp peak of each Laplace source, which eight smooth Gaussian components per coordinate describe only roughly. Swap the samples for an ensemble of model states and the same two calls give its density.

The [quickstart](https://jejjohnson.github.io/gauss_flows/quickstart/) and the [information-theory tutorial](https://jejjohnson.github.io/gauss_flows/information-theory/) go on to entropy, total correlation and mutual information.

## 🔬 What else is in the box

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_models_roles/gauss_flows_models_roles-dark.svg">
    <img alt="gauss-flows-models on the GeoStack role ladder: the fit and the information measures as algorithms; the flows, their factories, the bases and the warped filters as models; no strategy of its own, as FFJORD picks diffrax's; the Gaussian closed forms as primitives; FFJORD and its vector fields as structures, over gauss-flows-maps's; the RBIG fits as setup, on flowjax and gaussx" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_models_roles/gauss_flows_models_roles-light.svg" width="100%">
  </picture>
</p>

| Module | Symbols | Notes |
|---|---|---|
| `gauss_flows_models.flows` | `gaussianization_flow`, `coupling_gaussianization_flow`, `iterative_rbig`, `SurVAEFlow`, `ClassCondFlow`, `FFJORD`, `DiffeqMLP`, `DiffeqConcat` | Factories that return flowjax `Transformed` distributions, the SurVAE container, and the continuous flow with its vector fields |
| `gauss_flows_models.inference` | `negative_log_likelihood`, `fit_gaussianization_flow`, `fit_rbig`, `fit_rbig_coupling` | The maximum-likelihood loss and a loop with early stopping around it, and the closed-form RBIG fits that also serve as warm starts |
| `gauss_flows_models.distributions` | `AbstractOperatorGaussian`, `LowRankGaussian`, `StructuredGaussian`, `GMRFBase`, `GaussianFieldLike`, `LinearGaussianSSM`, `GaussianMixture`, `ConditionalDiagGaussian`, `ClassCondDiagGaussian`, `VonMisesFisher`, `UniformOnSphere` | Bases for a flow; the Gaussians on gaussx operators share `AbstractOperatorGaussian`, and `GMRFBase` takes any field that has what `GaussianFieldLike` lists |
| `gauss_flows_models.filters` | `normalizing_kalman_filter`, `TransformFilter`, `ConjugateTransformFilter`, `rbig_conjugate_filter` | Kalman and ensemble filters run on Gaussianized states or observations |
| `gauss_flows_models.info_theory` | `entropy`, `total_correlation`, `mutual_information`, `kl_divergence`, `negentropy`; `gaussian_entropy`, `gaussian_total_correlation`, `gaussian_mutual_information`, `gaussian_kl_divergence`; `entropy_reduction`, `total_correlation_reduction`, `kl_divergence_reduction`, `information_reduction` | Monte Carlo estimates from a fitted flow, closed forms for Gaussians on gaussx, and the RBIG-way estimates from samples |

## 📖 Documentation

- **[Flows](https://jejjohnson.github.io/gauss_flows/reference/flows/)**, **[training](https://jejjohnson.github.io/gauss_flows/reference/inference/)**, **[base distributions](https://jejjohnson.github.io/gauss_flows/reference/distributions/)** and **[information theory](https://jejjohnson.github.io/gauss_flows/reference/info_theory/)**: the API reference of each module, generated from the docstrings.
- **[Capability index](https://jejjohnson.github.io/gauss_flows/reference/capabilities/)**: every public name of both packages on one page.
- **[Tutorials](https://jejjohnson.github.io/gauss_flows/)**: executed notebooks, among them [the Gaussianization flow on two moons](https://jejjohnson.github.io/gauss_flows/gaussianization-flow-2d/), [the RBIG warm start](https://jejjohnson.github.io/gauss_flows/rbig-warmstart/), [FFJORD](https://jejjohnson.github.io/gauss_flows/ffjord-2d/) and [the information measures](https://jejjohnson.github.io/gauss_flows/information-theory/).
- **Design pages** in the GeoStack docs: [the workspace layout](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_layout.md) and [Gaussians](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_gaussians.md).

## 🧩 Ecosystem

gauss-flows-models sits in tier 0 of the GeoML layer of the [GeoStack](https://github.com/jejjohnson/geostack). It owns flows and what is read off them, and composes the rest in:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_models_ecosystem/gauss_flows_models_ecosystem-dark.svg">
    <img alt="No package imports gauss-flows-models yet: pyrox-flows, pyrox-gp and pyrox-ssm still import the package from before the split, and the functions they use now live in its flows, info_theory and filters modules; gauss-flows-models builds on gauss-flows-maps, flowjax, equinox, paramax, gaussx, lineax and diffrax" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_models_ecosystem/gauss_flows_models_ecosystem-light.svg" width="100%">
  </picture>
</p>

| Concern | Owner |
|---|---|
| Bijections, surjections, conditioners and constrained parameters | [`gauss-flows-maps`](../gauss-flows-maps/README.md) |
| Distributions, `Transformed` and `Scan` | [`flowjax`](https://github.com/danielward27/flowjax) |
| Gaussian log-densities and draws, structured covariances, Kalman filters, ensemble analysis and traces | [`gaussx`](https://github.com/jejjohnson/gaussx), on [`lineax`](https://github.com/patrick-kidger/lineax) |
| ODE solves and their adjoints | [`diffrax`](https://github.com/patrick-kidger/diffrax) |
| A flow as a NumPyro distribution, base or guide | [`pyrox-flows`](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-flows) |

Dependencies point one way: gauss-flows-models imports gauss-flows-maps and gaussx, never the reverse. Its users in the stack are pyrox-flows and the `flows` extras of pyrox-gp and pyrox-ssm, which still pin the single `gauss-flows` package from before the split; their move to gauss-flows-models is [pyrox#598](https://github.com/jejjohnson/pyrox/issues/598).

## 🌳 Repository layout

```
src/gauss_flows_models/
├── __init__.py        ← the version and the list of public modules
├── flows.py           ← public modules, each re-exporting from _src/
├── inference.py
├── distributions.py
├── filters.py
├── info_theory.py
└── _src/              ← flows/, continuous/, distributions/, inference/, init/, nn/, info_theory.py
tests/                 ← flows, filters, bases and measures, against closed forms where one exists
```

## ⚙️ Development

The package is developed inside the workspace, from the repository root:

```bash
uv run poe install                                                # every dependency group + the pre-commit hooks
uv run pytest --no-cov packages/gauss-flows-models/tests          # this package's tests
uv run poe check                                                  # lint, format check, typecheck, all tests with the coverage floor
```

[`AGENTS.md`](../../AGENTS.md) holds the rules for contributors and coding agents: the module map, the distribution and flow contracts, and the tests that enforce them.

## 🎓 References

- Chipilski (2025). Exact Nonlinear State Estimation. *Journal of the Atmospheric Sciences* 82(4), 809–827.
- Grathwohl, Chen, Bettencourt, Sutskever and Duvenaud (2019). [FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models](https://arxiv.org/abs/1810.01367). *ICLR*.
- Laparra, Camps-Valls and Malo (2011). [Iterative Gaussianization: from ICA to Random Rotations](https://arxiv.org/abs/1602.00229). *IEEE Transactions on Neural Networks*.
- Meng, Song, Song and Ermon (2020). [Gaussianization Flows](https://arxiv.org/abs/2003.01941). *AISTATS*.
- Nielsen, Jaini, Hoogeboom, Winther and Welling (2020). [SurVAE Flows: Surjections to Bridge the Gap between VAEs and Flows](https://arxiv.org/abs/2007.02731). *NeurIPS*.
- de Bézenac et al. (2020). Normalizing Kalman Filters for Multivariate Time Series Analysis. *NeurIPS*.

## 📄 License

MIT. See [LICENSE](../../LICENSE).
