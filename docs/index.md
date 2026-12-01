# gauss_flows

> JAX/FlowJax-based Gaussianization flows, SurVAE transforms, and information-theoretic utilities.

`gauss_flows` is a specialised extension of [FlowJax](https://danielward27.github.io/flowjax/) providing:

- **Gaussianization transforms** — alternating marginal CDF transforms and learned rotations (the RBIG pattern)
- **SurVAE hierarchy** — bijections, surjections, and stochastic transforms with exact or lower-bound likelihoods
- **Information theory** — first-class `entropy`, `mutual_information`, `total_correlation`, `kl_divergence`, `negentropy`
- **NumPyro integration** — through [pyrox-flows](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-flows), which wraps a flow as a NumPyro distribution or guide

## Package layout

The implementation follows the SurVAE Flows taxonomy (Nielsen et al. 2020).
Every transform is classified as a bijection, surjection, or stochastic
transform; each category is further split by technique:

```text
_src/
├── transforms/
│   ├── base.py                        # AbstractSurjection / AbstractStochastic / _IdentitySurjection
│   ├── bijections/
│   │   ├── coupling/                  # Affine / Spline / CircularSpline / DeepSigmoid
│   │   ├── elementwise/               # Histogram / InverseGauss / MixtureCDFs / (Circular)Spline
│   │   ├── linear/                    # Rotation / LU / Conv1x1 / ConvExp / Haar
│   │   ├── normalization/             # ActNorm(2D+1D) / BatchNorm
│   │   ├── reshape/                   # Squeeze
│   │   ├── periodic/                  # PeriodicShift / PeriodicWrap (+ shared _utils)
│   │   └── classic/                   # PlanarFlow / SylvesterFlow
│   ├── surjections/
│   │   ├── dimension/                 # Augment / Slice
│   │   ├── abs.py / sort.py / pool.py
│   └── stochastic/
│       └── vae.py / permutation.py
├── flows/
│   ├── survae.py                      # SurVAEFlow container
│   ├── gaussianization.py             # gaussianization_flow, coupling_gaussianization_flow
│   └── rbig.py                        # iterative_rbig
├── inference/
│   └── train.py                       # fit_gaussianization_flow
└── nn/                                # reserved placeholder for future NN building blocks
```

The public `gauss_flows.*` surface re-exports every leaf class; import
from `gauss_flows` directly rather than the `_src/` paths.

## Installation

Not yet on PyPI — install from source:

```bash
pip install git+https://github.com/jejjohnson/gauss_flows
```

Or for development, clone and `uv sync`:

```bash
git clone https://github.com/jejjohnson/gauss_flows && cd gauss_flows
uv sync --all-groups
```

## Quickstart

```python
import jax
from gauss_flows import gaussianization_flow, fit_gaussianization_flow, entropy

key = jax.random.key(0)
flow = gaussianization_flow(key, n_dims=4, n_layers=8, n_components=8)

# Sample / score
samples = flow.sample(key, (100,))
log_probs = flow.log_prob(samples)

# Information theory
H = entropy(flow, n_samples=10_000, key=key)
```

## What's inside

- **Bijections** — coupling, marginal CDFs, linear/rotation, normalisation, periodic, classic residual, and continuous (FFJORD) layers, e.g. [`AffineCoupling`](xref:api#gauss_flows_maps.bijections.AffineCoupling), [`MixtureGaussianCDF`](xref:api#gauss_flows_maps.bijections.MixtureGaussianCDF), [`HouseholderRotation`](xref:api#gauss_flows_maps.bijections.HouseholderRotation) and [`FFJORD`](xref:api#gauss_flows_models.flows.FFJORD).
- **Surjections & Stochastic** — dimension-changing surjections and VAE-style stochastic transforms with lower-bound likelihoods, e.g. [`Slice`](xref:api#gauss_flows_maps.surjections.Slice), [`SimpleAbsSurjection`](xref:api#gauss_flows_maps.surjections.SimpleAbsSurjection) and [`VAE`](xref:api#gauss_flows_maps.surjections.VAE).
- **Base Distributions** — Gaussian mixtures, low-rank PCA Gaussian, conditional diagonals, and sphere distributions, e.g. [`GaussianMixture`](xref:api#gauss_flows_models.distributions.GaussianMixture) and [`VonMisesFisher`](xref:api#gauss_flows_models.distributions.VonMisesFisher).
- **Flows & RBIG** — [`SurVAEFlow`](xref:api#gauss_flows_models.flows.SurVAEFlow), the [`gaussianization_flow`](xref:api#gauss_flows_models.flows.gaussianization_flow) / [`coupling_gaussianization_flow`](xref:api#gauss_flows_models.flows.coupling_gaussianization_flow) / [`iterative_rbig`](xref:api#gauss_flows_models.flows.iterative_rbig) factories, and the [`fit_rbig`](xref:api#gauss_flows_models.inference.fit_rbig) warm-start.
- **Training** — [`fit_gaussianization_flow`](xref:api#gauss_flows_models.inference.fit_gaussianization_flow); the NumPyro bridges live in pyrox-flows.
- **Information Theory** — [`entropy`](xref:api#gauss_flows_models.info_theory.entropy), [`total_correlation`](xref:api#gauss_flows_models.info_theory.total_correlation), [`mutual_information`](xref:api#gauss_flows_models.info_theory.mutual_information), [`kl_divergence`](xref:api#gauss_flows_models.info_theory.kl_divergence) and [`negentropy`](xref:api#gauss_flows_models.info_theory.negentropy) (Monte-Carlo, analytical, and RBIG-way).

## Links

- [API reference](xref:api#gauss_flows), with a capability index of every public name
- [Changelog](changelog.md)
- [GitHub](https://github.com/jejjohnson/gauss_flows)
