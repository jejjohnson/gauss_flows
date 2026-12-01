# gauss_flows

[![Tests](https://github.com/jejjohnson/gauss_flows/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/gauss_flows/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/gauss_flows/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/gauss_flows/actions/workflows/typecheck.yml)
[![codecov](https://codecov.io/gh/jejjohnson/gauss_flows/branch/main/graph/badge.svg)](https://codecov.io/gh/jejjohnson/gauss_flows)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Gaussianization flows in JAX** — density estimation, normalizing flows, and
information-theoretic measures, built on [FlowJax](https://github.com/danielward27/flowjax).
`gauss_flows` implements
Rotation-Based Iterative Gaussianization (RBIG) and related flows that map data to a standard
normal by alternating marginal CDF transforms with learned rotations, plus the
[SurVAE](https://arxiv.org/abs/2007.02731) hierarchy of bijections, surjections, and
stochastic transforms.

## Packages

gauss_flows is a uv workspace of two packages. Install the one you need:

| Package (import) | What it holds | Install when |
| --- | --- | --- |
| [`gauss-flows-maps`](packages/gauss-flows-maps) (`gauss_flows_maps`) | Bijections, surjections and stochastic transforms, conditioning, sphere maps | You need invertible or conditioned maps without the flows (a Core-layer library such as geonnax or argminax does) |
| [`gauss-flows-models`](packages/gauss-flows-models) (`gauss_flows_models`) | Flows and RBIG, filters, base distributions, training, information theory | You fit or use normalizing flows; it installs `gauss-flows-maps` too |

## Install

Not yet on PyPI. Install from source:

```bash
pip install "gauss-flows-models @ git+https://github.com/jejjohnson/gauss_flows#subdirectory=packages/gauss-flows-models" "gauss-flows-maps @ git+https://github.com/jejjohnson/gauss_flows#subdirectory=packages/gauss-flows-maps"
```

`gauss-flows-models` depends on [gaussx](https://github.com/jejjohnson/gaussx), pinned by git tag, so `pip` fetches it from GitHub along with the other dependencies.

For development, see [Contributing](#contributing).

## What's inside

| Module | Contents |
|--------|----------|
| `gauss_flows_maps.bijections` — coupling | `AffineCoupling`, `GINCoupling`, `RQSplineCoupling`, `CircularRQSplineCoupling`, `DeepSigmoidCoupling`, `MixtureGaussianCDFCoupling`, `ContinuousAffineCoupling` |
| `gauss_flows_maps.bijections` — marginal | `MixtureGaussianCDF`, `MixtureLogisticCDF`, `RQSplineMarginal`, `CircularRationalQuadraticSpline`, `HistogramCDF`, `InverseGaussCDF` |
| `gauss_flows_maps.bijections` — linear | `HouseholderRotation`, `OrthogonalRotation`, `FixedRotation`, `LULinearPermute`, `Invertible1x1Conv`, `OrthogonalConvExponential`, `MatrixExponential`, `HaarWavelet` |
| `gauss_flows_maps.bijections` — other | `ActNorm`/`BatchNorm`, `PeriodicShift`/`PeriodicWrap`, `Squeeze`, `PlanarFlow`/`SylvesterFlow`, time gates |
| `gauss_flows_maps.conditioning`, `.sphere` | `Conditioner`, the conditioners `ConcatConditioner`, `AffineModulation` and `HyperLinear`, time-and-control packing; sphere exponential and log maps |
| `gauss_flows_maps.monotone` | `monotone_inverse`, the bracketed inverse of an elementwise increasing function, and its `Chandrupatla` root finder |
| `gauss_flows_maps.reparam` | `Reparametrised` (exp, softplus, sigmoid), `Composed`, `CholeskyFactor`, `Simplex`, each with `parameter()` for a `paramax` leaf |
| `gauss_flows_maps.surjections` | `SimpleAbsSurjection`, `SimpleSortSurjection`, `SimpleMaxPoolSurjection2d`, `Augment`/`Slice`, `VAE`, `StochasticPermutation` |
| `gauss_flows_models.distributions` | `LowRankGaussian`, `StructuredGaussian`, `AbstractOperatorGaussian`, `GaussianMixture`, `ConditionalDiagGaussian`, `ClassCondDiagGaussian`, `VonMisesFisher`, `UniformOnSphere`, `GMRFBase` |
| `gauss_flows_models.flows` | `SurVAEFlow`, `ClassCondFlow`, `gaussianization_flow`, `coupling_gaussianization_flow`, `iterative_rbig`, `FFJORD` (continuous) |
| `gauss_flows_models.filters` | `normalizing_kalman_filter`, `TransformFilter`, `ConjugateTransformFilter`, `rbig_conjugate_filter` |
| `gauss_flows_models.inference` | `fit_gaussianization_flow`, `fit_rbig`, `fit_rbig_coupling` |
| `gauss_flows_models.info_theory` | `entropy`, `total_correlation`, `mutual_information`, `kl_divergence`, `negentropy` (+ analytical & RBIG-way variants) |

Every public name is reached through its module, as in the table; the `_src/` layout inside each package is private.

## Quick start

Build a Gaussianization flow, fit it to data, then read off a density and an entropy estimate:

```python
import jax.random as jr
from gauss_flows_models.flows import gaussianization_flow
from gauss_flows_models.inference import fit_gaussianization_flow
from gauss_flows_models.info_theory import entropy

key = jr.key(0)

# Build an 8-block Gaussianization flow over 10-D data.
flow = gaussianization_flow(key, n_dims=10, n_layers=8, n_components=8)

# Fit to samples by maximum likelihood.
data = jr.normal(key, (1000, 10))
trained_flow, losses = fit_gaussianization_flow(key, flow, data)

log_probs = trained_flow.log_prob(data)          # (1000,)
h = entropy(trained_flow, n_samples=10_000, key=jr.key(1))   # scalar, in nats
print(f"Entropy: {h:.3f} nats")
```

Transforms act on a **single event** (`x.shape == transform.shape`) and return a scalar
`log_det`; batch with `jax.vmap`:

```python
import jax, jax.numpy as jnp, jax.random as jr
from gauss_flows_maps.bijections import (
    HouseholderRotation,
    MixtureGaussianCDF,
    RQSplineCoupling,
)

marginal = MixtureGaussianCDF(n_components=8, shape=(10,))   # per-dim Gaussianization
rotation = HouseholderRotation(n_reflections=10, shape=(10,))  # decorrelating rotation
spline = RQSplineCoupling(jr.key(0), shape=(10,), n_bins=8)  # expressive coupling

x = jr.normal(jr.key(1), (10,))             # one event
y, log_det = marginal.transform_and_log_det(x)        # y: (10,), log_det: scalar
ys, log_dets = jax.vmap(marginal.transform_and_log_det)(jnp.ones((32, 10)))  # batch
```

For a closed-form **warm start** with no gradient training, fit RBIG directly from data:

```python
from gauss_flows_models.inference import fit_rbig

flow = fit_rbig(data, n_layers=8, n_components=8)   # per-block GMM CDFs + rotations
log_probs = flow.log_prob(data)
```

To use a flow inside a NumPyro model, as a distribution or a variational guide, use [pyrox-flows](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-flows).

## Contributing

Built with `uv`, `ruff`, `ty`, `pytest` and poe tasks; the docs are MyST prose plus a Zensical API reference.

```bash
uv run poe install      # install all dependency groups + pre-commit hooks
uv run poe test-fast    # the tier CI runs (`uv run poe test` adds slow + integration)
uv run poe format       # auto-format and fix lint
uv run poe lint         # ruff check
uv run poe typecheck    # ty check
uv run poe docs-serve   # build the docs and preview them locally
```

Before committing, these gates must pass: tests, `ruff check .`, `ruff format --check .`, and `uv run poe typecheck`. See [`AGENTS.md`](AGENTS.md) for the full workflow and coding conventions.

## References

- Meng, C., Song, Y., Song, J., & Ermon, S. (2020). *Gaussianization Flows*. arXiv:2003.01941
- Laparra, V., Camps-Valls, G., & Malo, J. (2011). *Iterative Gaussianization: From ICA to Random Rotations*. IEEE TNNLS.
- Nielsen, D., Jaini, P., Hoogeboom, E., Winther, O., & Welling, M. (2020). *SurVAE Flows: Surjections to Bridge the Gap between VAEs and Flows*. NeurIPS. arXiv:2007.02731
- Ward, D. (2023). *FlowJAX: Distributions and Normalizing Flows in JAX*.

## License

MIT — see [LICENSE](LICENSE).

Author: [J. Emmanuel Johnson](https://jejjohnson.netlify.com) ·
Repo: <https://github.com/jejjohnson/gauss_flows>
