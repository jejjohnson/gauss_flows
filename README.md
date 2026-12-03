<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img alt="gauss_flows" src="docs/assets/logo-light.svg" width="380">
</picture>

**Normalizing flows and Gaussianization for JAX: invertible and conditioned maps in one package, and the flows, filters and information measures built from them in the other, on flowjax, paramax, optimistix, functax and gaussx.**

[![Tests](https://github.com/jejjohnson/gauss_flows/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/gauss_flows/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/gauss_flows/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/typecheck.yml)
[![Docs](https://github.com/jejjohnson/gauss_flows/actions/workflows/pages.yml/badge.svg)](https://jejjohnson.github.io/gauss_flows/)
[![codecov](https://codecov.io/gh/jejjohnson/gauss_flows/branch/main/graph/badge.svg)](https://codecov.io/gh/jejjohnson/gauss_flows)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://pre-commit.com/)

📖 [Documentation](https://jejjohnson.github.io/gauss_flows/) ·
🚀 [Quickstart](https://jejjohnson.github.io/gauss_flows/quickstart/) ·
📚 [API reference](https://jejjohnson.github.io/gauss_flows/reference/) ·
🗂️ [Capability index](https://jejjohnson.github.io/gauss_flows/reference/capabilities/) ·
🧭 [Design](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_layout.md)

</div>

---

Many questions in the geosciences need the density of a few correlated variables that are not Gaussian: the entropy of a retrieval error, the information two climate indices share, how unusual one scene is. Such a density is rarely known in closed form, but samples of it usually are. A normalizing flow writes the density as a simple base density seen through a chain of layers, so the layers can be learned from samples, and its log-likelihood is a sum with one term per layer,

```math
\log p_\theta(\mathbf{x}) \ge \mathbb{E}[\log p(\mathbf{z}_L) + \sum_{\ell=1}^{L} \mathcal{V}_\ell]
```

where $`\mathbf{x} = \mathbf{z}_0 \in \mathbb{R}^{D}`$ is one sample, layer $`\ell`$ takes $`\mathbf{z}_{\ell-1}`$ to $`\mathbf{z}_\ell \in \mathbb{R}^{D_\ell}`$, $`p`$ is the base density of the last one, $`\mathbf{z}_L`$ (a standard Gaussian unless a structured one is given), $`\theta`$ holds the layers' parameters, and $`\mathcal{V}_\ell`$ is the term layer $`\ell`$ contributes. A bijection $`T_\ell`$ contributes $`\log \lvert \det \mathbf{J}_{T_\ell}(\mathbf{z}_{\ell-1}) \rvert`$, with $`\mathbf{J}_{T_\ell}`$ its Jacobian, exactly. A surjection that drops dimensions contributes $`\log q(\mathbf{z}_{\ell-1} \mid \mathbf{z}_\ell)`$, exact when $`q`$ restores what was dropped, and an injection that adds $`\boldsymbol{\varepsilon} \sim q`$ contributes $`-\log q(\boldsymbol{\varepsilon} \mid \mathbf{z}_{\ell-1})`$. An injection draws $`\boldsymbol{\varepsilon}`$ at random, as does a stochastic layer such as a VAE, so the bound holds for the expectation $`\mathbb{E}`$ over those draws and not for each draw (Nielsen et al., 2020). When every layer is a bijection the bound is an equality and the sum is the log-determinant of the whole map. A Gaussianization flow is such a chain: blocks that Gaussianize each coordinate and then rotate, the pattern of RBIG (Laparra et al., 2011).

```python
# Shapes: N samples; D dims; C condition entries; S Monte Carlo draws
# (the keys, x_train, layer, x and condition as in the quickstarts)

# today (gauss-flows-maps)
# z = T(x; c) and log |det J_T(x; c)|, one layer at a time
# (D,), (C,) → (D,), ()
z, log_det = layer.transform_and_log_det(x, condition)
# today (gauss-flows-models)
# T = R_L ∘ G_L ∘ ⋯ ∘ R_1 ∘ G_1, with the base 𝒩(0, I)
flow = gaussianization_flow(flow_key, n_dims=3, n_layers=4)
# today (gauss-flows-models)
# θ̂ = argmax_θ Σ_n log p_θ(x_n)
flow, losses = fit_gaussianization_flow(fit_key, flow, x_train)
# today (gauss-flows-models)
# H(p_θ̂) ≈ −(1/S) Σ_s log p_θ̂(x_s), x_s ~ p_θ̂
flow_entropy = entropy(flow, n_samples=5000, key=mc_key)
```

None of it is a new framework. Every layer is a [`flowjax`](https://github.com/danielward27/flowjax) bijection and every flow a flowjax distribution, so flowjax's own layers and `Transformed` mix in freely, and `fit_gaussianization_flow` trains any of them on gauss_flows's own loss. Constrained parameters (positive scales, simplex weights) are [`paramax`](https://github.com/danielward27/paramax) leaves, inverses without a closed form are [`optimistix`](https://github.com/patrick-kidger/optimistix) root finds with an implicit adjoint, and `HistogramCDF` is a monotone interpolant from [`functax`](https://github.com/jejjohnson/functax). The Gaussian maths of the flows (log-densities, structured covariances, Kalman filters, traces) comes from [`gaussx`](https://github.com/jejjohnson/gaussx), and the ODE solves of `FFJORD` from [`diffrax`](https://github.com/patrick-kidger/diffrax).

<p align="center"><img src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_workspace_overview/gauss_flows_workspace_overview.png" alt="gauss_flows in one picture: you supply samples, an optional condition, a base and the constraints on the parameters; the log-likelihood is a term per layer, exact for a bijection, exact or a bound for a surjection or an injection, with each constrained parameter a map of a free one; gauss-flows-maps has a module for each kind of layer and gauss-flows-models one for flows, fits, bases, filters and measures; out come the density, samples, Gaussianized coordinates, information measures and layers for other libraries; flowjax and equinox, paramax, optimistix and lineax, functax, and gaussx and diffrax underneath" width="100%"></p>

## 🌟 Highlights

- 🔁 **Bijections with an exact log-determinant**: affine, GIN, rational-quadratic spline, circular spline, deep-sigmoid and mixture-CDF couplings; mixture, histogram and spline marginal CDFs; Householder, orthogonal, LU and 1×1-convolution rotations; ActNorm, batch normalisation and GDN; planar and Sylvester layers.
- ✂️ **Surjections and stochastic layers**: absolute value, sort, max-pool, `Augment` and `Slice`, a `VAE` layer and a random permutation, each flagging whether its contribution to the log-likelihood is exact or a lower bound, which `SurVAEFlow` reads when it chains them.
- 🎚️ **Conditioners that start as the identity**: `Conditioner`, `AffineModulation` (FiLM) and `HyperLinear` begin with a zero readout, so a conditioned layer equals its unconditioned layer for every condition until training moves it.
- 🔒 **Constrained parameters as paramax leaves**: `Reparametrised` (exp, softplus and bounded sigmoid), `Composed`, `CholeskyFactor` and `Simplex`, with stable log-derivatives, and `monotone_inverse` for the inverse of any elementwise increasing map.
- 🌀 **Gaussianization and RBIG**: `gaussianization_flow`, `coupling_gaussianization_flow` and `iterative_rbig` build flows in one call, `fit_rbig` fits one block at a time in closed form, and `fit_gaussianization_flow` trains any of them by maximum likelihood.
- 🧮 **Bases and filters on gaussx**: `LowRankGaussian`, `StructuredGaussian`, `GMRFBase` and `LinearGaussianSSM` as flow bases, and Kalman and ensemble filters run in Gaussianized coordinates (`normalizing_kalman_filter`, `TransformFilter`, `ConjugateTransformFilter`).
- 📏 **Information measures**: entropy, total correlation, mutual information, KL divergence and negentropy from a fitted flow, with closed forms for Gaussians.

## 📐 One log-likelihood, two packages

The workspace is cut along the equation above. `gauss-flows-maps` holds everything that is one layer $`T(\mathbf{x}; \mathbf{c})`$ with its term $`\mathcal{V}`$ and has no density of its own, so a library that only needs an invertible or conditioned map imports it without the flows. `gauss-flows-models` holds everything that has a density: the base, the flow, its fit and what is read off it.

| Piece of the equation | Written as | Package and module | Start from |
|---|---|---|---|
| one layer of $`T`$ and its $`\log \lvert \det \mathbf{J}_T \rvert`$ | a bijection | `gauss_flows_maps.bijections` | `AffineCoupling`, `MixtureGaussianCDF`, `HouseholderRotation` |
| a layer that drops or adds dimensions | a surjection or an injection, exact or a bound | `gauss_flows_maps.surjections` | `Slice`, `Augment`, `SimpleAbsSurjection` |
| $`T(\mathbf{x}; \mathbf{c})`$ under a condition $`\mathbf{c}`$ | a conditioner | `gauss_flows_maps.conditioning` | `Conditioner`, `AffineModulation`, `HyperLinear` |
| the constrained parameters inside $`T`$ | $`\theta = g(\mathbf{u})`$ with $`\mathbf{u}`$ unconstrained | `gauss_flows_maps.reparam` | `Reparametrised`, `CholeskyFactor`, `Simplex` |
| $`T^{-1}`$ of an elementwise increasing layer | a bracketed root find | `gauss_flows_maps.monotone` | `monotone_inverse` |
| the base $`p(\mathbf{z})`$ | a distribution | `gauss_flows_models.distributions` | `LowRankGaussian`, `GaussianMixture`, `VonMisesFisher` |
| the flow $`p_\theta(\mathbf{x})`$ and its fit | a flowjax distribution | `gauss_flows_models.flows`, `.inference` | `gaussianization_flow`, `SurVAEFlow`, `fit_rbig` |
| what is read off $`p_\theta`$ | a measure or a filter | `gauss_flows_models.info_theory`, `.filters` | `entropy`, `total_correlation`, `normalizing_kalman_filter` |

A Gaussianization flow writes the map as $`L`$ blocks,

```math
T = R_L \circ G_L \circ \ldots \circ R_1 \circ G_1
```

where each $`G_\ell`$ Gaussianizes every coordinate on its own, $`G_\ell(\mathbf{x})_d = \Phi^{-1}(F_{\ell d}(x_d))`$ with $`F_{\ell d}`$ a Gaussian-mixture CDF and $`\Phi`$ the standard normal CDF, and each $`R_\ell \in \mathbb{R}^{D \times D}`$ is a rotation, whose log-determinant is zero. The log-determinant of $`T`$ is then a sum of one-dimensional terms, which is what makes the flow cheap to evaluate (Meng et al., 2020).

## 📥 Install

Neither package is on PyPI; the stack pins them by git tag. They need Python 3.12 or 3.13. `gauss-flows-maps` brings in JAX, Equinox, flowjax, paramax, optimistix, lineax, einx and functax:

```bash
pip install "gauss-flows-maps @ git+https://github.com/jejjohnson/gauss_flows.git@gauss-flows-maps-v0.3.0#subdirectory=packages/gauss-flows-maps"
```

`gauss-flows-models` adds diffrax and gaussx and depends on `gauss-flows-maps` by name, so outside the workspace install both from the same tag:

```bash
pip install "gauss-flows-maps @ git+https://github.com/jejjohnson/gauss_flows.git@gauss-flows-maps-v0.3.0#subdirectory=packages/gauss-flows-maps" "gauss-flows-models @ git+https://github.com/jejjohnson/gauss_flows.git@gauss-flows-models-v0.3.0#subdirectory=packages/gauss-flows-models"
```

Neither package has extras. A uv project that depends on `gauss-flows-models` names both packages in `[tool.uv.sources]`, because uv resolves the `gauss-flows-maps` requirement of `gauss-flows-models` by name:

```toml
[tool.uv.sources]
gauss-flows-maps = { git = "https://github.com/jejjohnson/gauss_flows.git", tag = "gauss-flows-maps-v0.3.0", subdirectory = "packages/gauss-flows-maps" }
gauss-flows-models = { git = "https://github.com/jejjohnson/gauss_flows.git", tag = "gauss-flows-models-v0.3.0", subdirectory = "packages/gauss-flows-models" }
```

## 🎲 Quickstart: the entropy of mixed Laplace sources

Three independent sources $`\mathbf{s} \in \mathbb{R}^{3}`$, each $`s_d \sim \mathrm{Laplace}(0, 1)`$, are mixed by a fixed matrix $`\mathbf{W} \in \mathbb{R}^{3 \times 3}`$ into $`\mathbf{x} = \mathbf{W} \mathbf{s}`$. The entropy of $`\mathbf{x}`$ is known exactly: each source has entropy $`1 + \log 2`$ and the linear map adds $`\log \lvert \det \mathbf{W} \rvert`$, so $`H(\mathbf{x}) = 3 (1 + \log 2) + \log \lvert \det \mathbf{W} \rvert`$. We fit a Gaussianization flow $`p_\theta`$ to 5,000 samples and estimate the entropy two ways: the cross-entropy $`-\frac{1}{N} \sum_n \log p_{\hat{\theta}}(\mathbf{x}_n)`$ on 1,000 held-out samples, whose expectation is $`H(\mathbf{x}) + \mathrm{KL}(p \Vert p_{\hat{\theta}})`$ and so lies above the truth, and the flow's own entropy by Monte Carlo.

```python
import einx
import jax.numpy as jnp
import jax.random as jr
from gauss_flows_models.flows import gaussianization_flow
from gauss_flows_models.inference import fit_gaussianization_flow
from gauss_flows_models.info_theory import entropy


# Shapes: N = 6,000 samples (5,000 to fit, 1,000 held out); D = 3 dims; S = 5,000 draws
data_key, flow_key, fit_key, mc_key = jr.split(jr.key(0), 4)

# s_n with s_nd ~ Laplace(0, 1)
# → (N, D)
sources = jr.laplace(data_key, (6000, 3))
# W, the fixed mixing matrix
# → (D, D)
mixing = jnp.array([[1.0, 0.6, 0.2], [0.0, 1.0, 0.5], [0.3, 0.0, 1.0]])
# x_n = W s_n
# (N, D) → (N, D)
samples = einx.dot("sample source, dim source -> sample dim", sources, mixing)
x_train, x_test = samples[:5000], samples[5000:]

# H(x) = D (1 + log 2) + log |det W|
# → ()
exact_entropy = 3 * (1 + jnp.log(2.0)) + jnp.linalg.slogdet(mixing)[1]

# today (gauss-flows-models)
# T = R_4 ∘ G_4 ∘ ⋯ ∘ R_1 ∘ G_1, with the base 𝒩(0, I)
flow = gaussianization_flow(flow_key, n_dims=3, n_layers=4, n_components=8)
# today (gauss-flows-models)
# θ̂ = argmax_θ Σ_n log p_θ(x_n), Adam with early stopping
flow, losses = fit_gaussianization_flow(
    fit_key, flow, x_train, learning_rate=5e-3, show_progress=False
)

# −(1/N_test) Σ_n log p_θ̂(x_n) on the held-out samples
# (N_test, D) → ()
cross_entropy = -flow.log_prob(x_test).mean()
# today (gauss-flows-models)
# H(p_θ̂) ≈ −(1/S) Σ_s log p_θ̂(x_s), x_s ~ p_θ̂
flow_entropy = entropy(flow, n_samples=5000, key=mc_key)

print(f"{exact_entropy:.3f} {cross_entropy:.3f} {flow_entropy:.3f}")
```

This prints `5.109 5.200 5.124`: the exact entropy in nats, the held-out cross-entropy, 0.09 nats above it, and the flow's own entropy, 0.02 nats above it. The gap is the price of describing the sharp peak of each Laplace source with eight smooth Gaussian components per coordinate. Nothing here depends on the data being a linear mixture, so the same three calls estimate the entropy of retrieval errors or of an ensemble of model states.

The [quickstart](https://jejjohnson.github.io/gauss_flows/quickstart/) takes this further: the single-event calling convention, the same flow assembled by hand from `gauss-flows-maps` layers, and the closed-form RBIG fit as a warm start.

## 🔬 The packages

| Package | Import | Holds |
|---|---|---|
| [`gauss-flows-maps`](packages/gauss-flows-maps/README.md) | `gauss_flows_maps` | bijections, surjections and stochastic layers, conditioners, reparametrisations, monotone inverses and maps on the sphere; Core tier 1, importing only functax among the stack's libraries |
| [`gauss-flows-models`](packages/gauss-flows-models/README.md) | `gauss_flows_models` | flows and their factories, RBIG, `FFJORD`, base distributions, filters, fitting and information measures; GeoML tier 0, on `gauss-flows-maps` and gaussx |

Every public name is reached through its module (`from gauss_flows_maps.bijections import AffineCoupling`); the `_src/` folder inside each package is private. Each package README has the module table.

## 📓 Tutorials

| # | Tutorial | What it shows |
|---|---|---|
| 1 | [Gaussianization flow on two moons](https://jejjohnson.github.io/gauss_flows/gaussianization-flow-2d/) | `gaussianization_flow` trained by maximum likelihood on a 2-D density |
| 2 | [Coupling flow with a mixture-CDF transform](https://jejjohnson.github.io/gauss_flows/coupling-flow-2d/) | `MixtureGaussianCDFCoupling` layers on the same density |
| 3 | [Iterative Gaussianization warm start](https://jejjohnson.github.io/gauss_flows/rbig-warmstart/) | `fit_rbig` in closed form, then fine-tuning |
| 4 | [Zero-kernel coupling equals diagonal Gaussianization](https://jejjohnson.github.io/gauss_flows/coupling-equivalence/) | A coupling layer whose conditioner is zero is a marginal Gaussianization |
| 5 | [Circular spline coupling on a torus](https://jejjohnson.github.io/gauss_flows/torus-circular-flow/) | `CircularRQSplineCoupling` for a density of two angles |
| 6 | [FFJORD on two moons](https://jejjohnson.github.io/gauss_flows/ffjord-2d/) | The continuous flow `FFJORD` on diffrax |
| 7 | [Matrix-exponential neural flow](https://jejjohnson.github.io/gauss_flows/matrix-exponential-neural-flow/) | `MatrixExponential` layers |
| 8 | [A global flow on the sphere](https://jejjohnson.github.io/gauss_flows/global-flow-sphere/) | A density on $`S^2`$ with `VonMisesFisher` and the sphere maps |
| 9 | [Conditional flows three ways](https://jejjohnson.github.io/gauss_flows/conditional-flow-three-ways/) | A condition in the base, in the couplings, in both and in neither |
| 10 | [Latent ODEs for spirals](https://jejjohnson.github.io/gauss_flows/latent-ode-spirals/) | Irregularly sampled time series through a latent ODE |
| 11 | [Information-theory measures](https://jejjohnson.github.io/gauss_flows/information-theory/) | Entropy, total correlation and mutual information from fitted flows |

## 📖 Documentation

- **[Quickstart](https://jejjohnson.github.io/gauss_flows/quickstart/)**: the calling convention, a flow assembled from `gauss-flows-maps` layers, and the RBIG warm start.
- **[Tutorials](https://jejjohnson.github.io/gauss_flows/)**: the eleven executed notebooks above.
- **[API reference](https://jejjohnson.github.io/gauss_flows/reference/)**: every public name of both packages, by module, generated from the docstrings.
- **[Capability index](https://jejjohnson.github.io/gauss_flows/reference/capabilities/)**: every public name on one page with a one-line summary, followed by the public API of the libraries gauss_flows builds on.
- **[Design pages](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_layout.md)**: the workspace layout, and beside it the pages on [conditioning](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_conditioning.md), [Gaussians](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_gaussians.md), [monotone maps](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_monotone_maps.md) and [reparametrisation](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_reparametrisation.md), in the GeoStack docs.

## 🧩 Ecosystem

gauss_flows is part of the [GeoStack](https://github.com/jejjohnson/geostack): `gauss-flows-maps` sits in tier 1 of its Core layer and `gauss-flows-models` in tier 0 of GeoML. It owns normalizing flows and the maps they are made of, and composes the rest in:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_workspace_ecosystem/gauss_flows_workspace_ecosystem-dark.svg">
    <img alt="The two packages of the gauss_flows workspace and who uses them: geonnax and pyrox-nn import gauss-flows-maps, and gauss-flows-models imports it too; sesmax-core declares gauss-flows-maps without importing it, and pyrox-flows, pyrox-gp and pyrox-ssm still pin the package from before the split; gauss-flows-maps builds on functax and gauss-flows-models on gaussx" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_workspace_ecosystem/gauss_flows_workspace_ecosystem-light.svg" width="100%">
  </picture>
</p>

| Concern | Owner |
|---|---|
| Bijections and distributions the layers and flows extend | [`flowjax`](https://github.com/danielward27/flowjax) |
| Modules and pytrees | [`equinox`](https://github.com/patrick-kidger/equinox) |
| Constrained parameters stored as leaves | [`paramax`](https://github.com/danielward27/paramax) |
| Root finding with an implicit adjoint, and the linear solves under it | [`optimistix`](https://github.com/patrick-kidger/optimistix), [`lineax`](https://github.com/patrick-kidger/lineax) |
| Monotone interpolants under `HistogramCDF` | [`functax`](https://github.com/jejjohnson/functax) |
| Gaussian log-densities, structured covariances, Kalman and ensemble filters, traces | [`gaussx`](https://github.com/jejjohnson/gaussx) |
| ODE solves of `FFJORD` and the latent ODEs | [`diffrax`](https://github.com/patrick-kidger/diffrax) |
| A flow as a NumPyro distribution or guide | [`pyrox-flows`](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-flows) |

Dependencies point one way: `gauss-flows-models` imports `gauss-flows-maps`, never the reverse. [geonnax](https://github.com/jejjohnson/geonnax) imports the conditioners of `gauss-flows-maps`, [pyrox-nn](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-nn) its conditioners and reparametrisations, and [sesmax-core](https://github.com/jejjohnson/sesmax/tree/main/packages/sesmax-core) declares it for parameters stored with `Reparametrised`; argminax uses it only in tests. pyrox-gp, pyrox-ssm (through their `flows` extras) and pyrox-flows still pin the single `gauss-flows` package from before the split; their move to `gauss-flows-models` is [pyrox#598](https://github.com/jejjohnson/pyrox/issues/598).

## 🌳 Repository layout

```
packages/
├── gauss-flows-maps/     ← gauss_flows_maps: bijections, surjections, conditioning, reparam, monotone, sphere
└── gauss-flows-models/   ← gauss_flows_models: flows, distributions, filters, inference, info_theory
docs/                     ← MyST guides and notebooks, plus the Zensical API reference
tests/                    ← workspace-level tests; each package keeps its own tests/
scripts/                  ← docs build and capability index
```

## ⚙️ Development

```bash
git clone https://github.com/jejjohnson/gauss_flows.git
cd gauss_flows
uv run poe install     # every dependency group + the pre-commit hooks
uv run poe check       # lint, format check, typecheck, tests with the 80 % coverage floor
uv run poe docs        # the MyST prose and the Zensical API reference, assembled into public/
```

`uv run poe` lists every task. [`AGENTS.md`](AGENTS.md) holds the rules for contributors and coding agents: the module map, the conventions, the tests that enforce them and the house style. [`CONTRIBUTING.md`](CONTRIBUTING.md) has the workflow.

## 🎓 References

- Grathwohl, Chen, Bettencourt, Sutskever and Duvenaud (2019). [FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models](https://arxiv.org/abs/1810.01367). *ICLR*.
- Laparra, Camps-Valls and Malo (2011). [Iterative Gaussianization: from ICA to Random Rotations](https://arxiv.org/abs/1602.00229). *IEEE Transactions on Neural Networks*.
- Meng, Song, Song and Ermon (2020). [Gaussianization Flows](https://arxiv.org/abs/2003.01941). *AISTATS*.
- Nielsen, Jaini, Hoogeboom, Winther and Welling (2020). [SurVAE Flows: Surjections to Bridge the Gap between VAEs and Flows](https://arxiv.org/abs/2007.02731). *NeurIPS*.
- de Bézenac et al. (2020). Normalizing Kalman Filters for Multivariate Time Series Analysis. *NeurIPS*.

## 📄 License

MIT. See [LICENSE](LICENSE).
