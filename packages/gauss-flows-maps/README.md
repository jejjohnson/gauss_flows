<div align="center">

<img alt="gauss-flows-maps" src="../../docs/assets/icon-maps.svg" width="120">

# gauss-flows-maps

**Invertible and conditioned maps for JAX: bijections, surjections, conditioners, constrained parameters and monotone inverses, each carrying its log-determinant, on flowjax, paramax, optimistix and functax.**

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
📚 [Bijections API](https://jejjohnson.github.io/gauss_flows/reference/bijections/) ·
🎚️ [Conditioners API](https://jejjohnson.github.io/gauss_flows/reference/conditioning/) ·
🗂️ [Capability index](https://jejjohnson.github.io/gauss_flows/reference/capabilities/) ·
🧭 [Design](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_layout.md)

</div>

---

A normalizing flow, a conditioned neural field and a constrained parameter all need the same thing from a map: its output, a way back, and how it stretches volume. Getting the last one wrong is silent (the code runs and the density is off), and initialising a conditioned map badly makes the condition dominate before training has started. gauss-flows-maps writes every map so that it returns its output and its term of the log-likelihood together, and so that a density carried through it obeys

```math
\log p_{\mathrm{in}}(\mathbf{x}) \ge \mathbb{E}[\log p_{\mathrm{out}}(\mathbf{z}) + \mathcal{V}]
```

where $`\mathbf{x} \in \mathbb{R}^{D}`$ is one input event, $`\mathbf{c} \in \mathbb{R}^{C}`$ an optional condition, $`\mathbf{z} = T(\mathbf{x}; \mathbf{c})`$ the output of the map $`T`$, $`p_{\mathrm{in}}`$ and $`p_{\mathrm{out}}`$ the densities on either side of it, and $`\mathcal{V}`$ the map's term. A bijection contributes $`\mathcal{V} = \log \lvert \det \mathbf{J}_T(\mathbf{x}; \mathbf{c}) \rvert`$, with $`\mathbf{J}_T(\mathbf{x}; \mathbf{c}) \in \mathbb{R}^{D \times D}`$ its Jacobian in $`\mathbf{x}`$, and the bound is an equality. A surjection, which drops dimensions, contributes $`\log q(\mathbf{x} \mid \mathbf{z})`$ and is exact when $`q`$ restores what was dropped; an injection, which adds $`\boldsymbol{\varepsilon} \sim q`$, contributes $`-\log q(\boldsymbol{\varepsilon} \mid \mathbf{x})`$; it draws $`\boldsymbol{\varepsilon}`$ at random, so the bound holds for the expectation $`\mathbb{E}`$ over that draw and not for each one. Each says through its flags whether it is exact.

```python
# Shapes: D dims; C condition entries
# (layer, x and condition as in the quickstart)

# today (gauss-flows-maps)
# z = T(x; c) and log |det J_T(x; c)|
# (D,), (C,) → (D,), ()
z, log_det = layer.transform_and_log_det(x, condition)
# today (gauss-flows-maps)
# x = T⁻¹(z; c)
# (D,), (C,) → (D,)
x_back = layer.inverse(z, condition)
# today (gauss-flows-maps)
# σ = 0.005 + softplus(u), stored as the unconstrained u in a paramax leaf
scales = Reparametrised("softplus", lower=5e-3).parameter(0.5)
```

None of it is a new framework. Every bijection is a [`flowjax`](https://github.com/danielward27/flowjax) `AbstractBijection`, so it chains with flowjax's own layers and trains inside a flowjax distribution. Constrained parameters are [`paramax`](https://github.com/danielward27/paramax) leaves, which `paramax.unwrap` turns back into values. `monotone_inverse` is an [`optimistix`](https://github.com/patrick-kidger/optimistix) root find whose gradient comes from the implicit adjoint, with the diagonal Jacobian tagged for [`lineax`](https://github.com/patrick-kidger/lineax), and `HistogramCDF` is a monotone interpolant from [`functax`](https://github.com/jejjohnson/functax).

gauss-flows-maps is one package of the gauss_flows workspace; the [workspace README](../../README.md) introduces the other, [`gauss-flows-models`](../gauss-flows-models/README.md), which builds flows, filters and information measures from these maps.

<p align="center"><img src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_maps_overview/gauss_flows_maps_overview.png" alt="gauss-flows-maps in one picture: a map acts on one event, an optional condition, constrained values or an increasing function; every map returns its output with its term of the log-likelihood, exact for a bijection, exact or a bound for a surjection or an injection, and each constrained parameter is a map of a free one; six public modules hold the bijections, surjections, conditioners, reparametrisations, monotone inverses and sphere maps; out come the output and its term, the inverse, free leaves to optimise, inverses with gradients and layers for other libraries" width="100%"></p>

## 🌟 Highlights

- 🔁 **Couplings**: `AffineCoupling`, `GINCoupling` (volume-preserving), `RQSplineCoupling`, `CircularRQSplineCoupling` for angles, `DeepSigmoidCoupling`, `MixtureGaussianCDFCoupling` and the time-dependent `ContinuousAffineCoupling`.
- 📈 **Marginal CDFs**: `MixtureGaussianCDF`, `MixtureLogisticCDF`, `RQSplineMarginal`, `CircularRationalQuadraticSpline`, `HistogramCDF` on functax interpolants and `InverseGaussCDF`, the elementwise steps of a Gaussianization flow.
- 🔄 **Rotations, convolutions and normalisations**: Householder, orthogonal, fixed (PCA) and LU rotations, invertible and orthogonal 1×1 convolutions, the convolution exponential, `MatrixExponential`, `HaarWavelet`, `ActNorm`, `BatchNorm` and the GDN layers, plus `PlanarFlow` and `SylvesterFlow`.
- ✂️ **Surjections and stochastic layers**: `SimpleAbsSurjection`, `SimpleSortSurjection`, `SimpleMaxPoolSurjection2d`, `Augment`, `Slice`, `VAE` and `StochasticPermutation`, each with class flags that say whether its likelihood contribution is exact or a lower bound.
- 🎚️ **Conditioners that start as the identity**: `Conditioner` wraps any bijection, and `ConcatConditioner`, `AffineModulation` (FiLM) and `HyperLinear` condition an activation on a code; `zero_readout` starts their readouts so that the conditioned layer equals the unconditioned one for every condition.
- 🔒 **Constrained parameters**: `Reparametrised` (exp, softplus, and sigmoid between bounds), `Composed`, `CholeskyFactor` and `Simplex`, with stable log-derivatives, `parameter()` for a paramax leaf, and `Elementwise` to use any of them as a bijection.
- 🎯 **Monotone inverses**: `monotone_inverse` inverts any elementwise increasing function on a bracket with the `Chandrupatla` root finder, and differentiates the result by the implicit function theorem rather than through the iterations.

## 📐 One contract, six kinds of map

| Kind | What it computes | Module | Start from |
|---|---|---|---|
| Bijection | $`T(\mathbf{x}; \mathbf{c})`$ and its exact $`\log \lvert \det \mathbf{J}_T \rvert`$, both ways | `bijections` | `AffineCoupling`, `MixtureGaussianCDF`, `HouseholderRotation` |
| Surjection | $`\mathbf{z}`$ of another size and a likelihood contribution, exact or a bound | `surjections` | `Slice`, `Augment`, `SimpleAbsSurjection` |
| Conditioner | $`\mathbf{y} = \boldsymbol{\gamma}(\mathbf{c}) \odot \mathbf{h} + \boldsymbol{\beta}(\mathbf{c})`$ for an activation $`\mathbf{h}`$ | `conditioning` | `Conditioner`, `AffineModulation`, `HyperLinear` |
| Reparametrisation | $`\theta = g(\mathbf{u})`$ with $`\mathbf{u}`$ unconstrained, and $`\log g'(\mathbf{u})`$ | `reparam` | `Reparametrised`, `CholeskyFactor`, `Simplex` |
| Monotone inverse | $`f^{-1}(\tau)`$, the root of $`f(x) - \tau`$ on a bracket | `monotone` | `monotone_inverse`, `Chandrupatla` |
| Sphere map | exponential and log maps between $`S^{D-1}`$ and its tangent planes | `sphere` | `expmap_sphere`, `logmap_sphere` |

The conditioners share one rule for their start. `AffineModulation` reads its shift and raw scale from the code $`\mathbf{c}`$ through a readout with weight $`\mathbf{W}`$ and bias $`\mathbf{b}`$,

```math
[\boldsymbol{\beta}; \mathbf{r}] = \mathbf{W} \mathbf{c} + \mathbf{b}
```

and sets the scale to $`\boldsymbol{\gamma} = \sigma(\mathbf{r})`$, where $`\sigma`$ is a positive map from `reparam` (by default the sigmoid on $`(0, 2)`$). With $`\mathbf{W} = \mathbf{0}`$ and $`\mathbf{b} = (\mathbf{0}, \mathbf{r}_0)`$, where $`\sigma(\mathbf{r}_0) = \mathbf{1}`$, the layer returns $`\mathbf{h}`$ for every $`\mathbf{c}`$, yet the weight still receives a gradient at the first step (the adaLN-Zero rule of Peebles and Xie, 2023). `HyperLinear` starts its generated weights at the variance of an ordinary linear layer instead.

`monotone_inverse` solves $`f(x; \theta) = \tau`$ elementwise and never differentiates through its iterations. At the root $`x_\tau`$ the implicit function theorem gives

```math
\frac{\partial x_\tau}{\partial \theta} = -\frac{\partial_\theta f(x_\tau; \theta)}{f'(x_\tau; \theta)}
```

with $`f'`$ the derivative of $`f`$ in $`x`$, one Jacobian-vector product whatever the number of iterations.

## 📥 Install

gauss-flows-maps is not on PyPI; the stack pins it by git tag. It brings in JAX, Equinox, flowjax, paramax, optimistix, lineax, einx, einops and functax, and needs Python 3.12 or 3.13. It has no extras.

```bash
pip install "gauss-flows-maps @ git+https://github.com/jejjohnson/gauss_flows.git@gauss-flows-maps-v0.3.0#subdirectory=packages/gauss-flows-maps"
```

A uv project pins it the same way in `[tool.uv.sources]`:

```toml
[tool.uv.sources]
gauss-flows-maps = { git = "https://github.com/jejjohnson/gauss_flows.git", tag = "gauss-flows-maps-v0.3.0", subdirectory = "packages/gauss-flows-maps" }
```

## 🧪 Quickstart: a conditioned layer and its parameters

One block of a Gaussianization flow on $`D = 3`$ dimensions, under a condition $`\mathbf{c} \in \mathbb{R}^{2}`$. The marginal step $`G`$ sends each coordinate through its own Gaussian-mixture CDF $`F_d`$ with $`K = 4`$ components and then through $`\Phi^{-1}`$, the inverse of the standard normal CDF; the rotation $`R`$ is a product of three Householder reflections; and `Conditioner` modulates the result, $`T(\mathbf{x}; \mathbf{c}) = \boldsymbol{\gamma}(\mathbf{c}) \odot (R \circ G)(\mathbf{x}) + \boldsymbol{\beta}(\mathbf{c})`$. We check the layer's log-determinant against autodiff and its start against the same block with no condition.

Then we turn to its parameters. Each mixture component has a scale $`\sigma > 0`$, and the layer stores it as an unconstrained $`u \in \mathbb{R}`$ with $`\sigma = g(u) = 0.005 + \log(1 + e^{u})`$, held in a paramax leaf. Training updates $`u`$, so no step, however large, can make a scale negative and turn $`F_d`$ into something that is not a CDF. We set every scale to 0.5 through `Reparametrised`, take one plain gradient step on the loss $`-\log \lvert \det \mathbf{J}_T(\mathbf{x}; \mathbf{c}) \rvert`$, and read the scales back.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import paramax
from flowjax.bijections import Chain
from gauss_flows_maps.bijections import HouseholderRotation, MixtureGaussianCDF
from gauss_flows_maps.conditioning import Conditioner
from gauss_flows_maps.reparam import Reparametrised


# The check compares two log-determinants to rounding, so work in double precision.
jax.config.update("jax_enable_x64", True)

# Shapes: D = 3 dims; K = 4 mixture components; C = 2 condition entries
means_key, householder_key, modulation_key = jr.split(jr.key(0), 3)

# --- the layer ---

# today (gauss-flows-maps)
# G(x)_d = Φ⁻¹(F_d(x_d)), F_d a K-component Gaussian-mixture CDF, means ~ U(−2, 2)
marginal = MixtureGaussianCDF(n_components=4, shape=(3,))
marginal = eqx.tree_at(
    lambda m: m.means, marginal, jr.uniform(means_key, (3, 4), minval=-2, maxval=2)
)
# today (gauss-flows-maps)
# R = H_3 H_2 H_1, three Householder reflections, log |det R| = 0
rotation = HouseholderRotation(n_reflections=3, shape=(3,))
rotation = eqx.tree_at(
    lambda r: r.params, rotation, jr.normal(householder_key, rotation.params.shape)
)
# today (gauss-flows-maps)
# T(x; c) = γ(c) ⊙ (R ∘ G)(x) + β(c), with γ(c) = 1 and β(c) = 0 at the start
layer = Conditioner(modulation_key, inner=Chain([marginal, rotation]), cond_dim=2)

x = jnp.array([0.5, -1.2, 2.0])
condition = jnp.array([0.3, -0.7])
# today (gauss-flows-maps)
# z = T(x; c) and log |det J_T(x; c)|
# (D,), (C,) → (D,), ()
z, log_det = layer.transform_and_log_det(x, condition)
# J_T(x; c) by autodiff, the reference
# (D,) → (D, D)
jacobian = jax.jacobian(lambda u: layer.transform(u, condition))(x)
# (R ∘ G)(x), the same chain with no condition
# (D,) → (D,)
z_plain = Chain([marginal, rotation]).transform(x)

# --- its parameters ---

# today (gauss-flows-maps)
# σ = g(u) = 0.005 + softplus(u), every scale set to σ = 0.5 and stored as u = g⁻¹(0.5)
# → (D, K) paramax leaf
scale_map = Reparametrised("softplus", lower=5e-3)
scales = scale_map.parameter(jnp.full((3, 4), 0.5))
layer = eqx.tree_at(lambda t: t.inner.bijections[0].scales, layer, scales)


# user
# ℒ = −log |det J_T(x; c)|, a loss on the layer's parameters
def loss(model: Conditioner) -> jax.Array:
    return -model.transform_and_log_det(x, condition)[1]


# ∇ℒ for every array leaf, u among them
grads = eqx.filter_grad(loss)(layer)
# u ← u − ∇_u ℒ, one plain gradient step, and the same for every other leaf
stepped = eqx.apply_updates(layer, jax.tree.map(jnp.negative, grads))
# today (paramax)
# σ = g(u) after the step
# → (D, K)
new_scales = paramax.unwrap(stepped).inner.bijections[0].scales
# today (gauss-flows-maps)
# T⁻¹(T(x; c); c) with the stepped parameters, the mixture CDF inverted by bisection
# (D,) → (D,)
x_back = stepped.inverse(stepped.transform(x, condition), condition)

# log |det J_T|, two ways; the change made by the condition; the smallest scale;
# the round-trip error after the step
reference_log_det = jnp.linalg.slogdet(jacobian)[1]
change = jnp.abs(z - z_plain).max()
round_trip = jnp.abs(x_back - x).max()
print(
    f"{log_det:.6f} {reference_log_det:.6f} {change:.0e}",
    f"{new_scales.min():.3f} {round_trip:.0e}",
)
```

This prints `-0.267034 -0.267034 0e+00 0.285 9e-16`. The layer's own log-determinant and the autodiff one agree, and the condition changes nothing until training moves the readout. After the step the smallest scale is 0.285, still positive, and the layer still inverts to rounding. The same step taken on $`\sigma`$ directly, rather than on $`u`$, sends the smallest scale to −1.25. Every constrained parameter in the package is stored this way, so an optimiser only ever sees unconstrained leaves, and `paramax.unwrap` gives back the values.

The marginal step Gaussianizes in its forward direction, so a flow uses this block inverted, with the forward direction running from the Gaussian to the data, as [`gauss-flows-models`](../gauss-flows-models/README.md)' `gaussianization_flow` does. Any other bijection of the package can take the place of the chain, and `Elementwise(Reparametrised(...), shape)` turns the same maps into layers of their own.

The [quickstart](https://jejjohnson.github.io/gauss_flows/quickstart/) assembles these layers into a flow and fits it.

## 🔬 What else is in the box

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_maps_roles/gauss_flows_maps_roles-dark.svg">
    <img alt="gauss-flows-maps on the GeoStack role ladder: Chandrupatla, an optimistix root finder, as its one strategy; the methods every map carries, monotone_inverse, zero_readout and the time-and-control and sphere helpers as primitives; the bijections, surjections, conditioners and reparametrisations as structures, on flowjax and paramax; the data-driven constructors as setup" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_maps_roles/gauss_flows_maps_roles-light.svg" width="100%">
  </picture>
</p>

| Module | Symbols | Notes |
|---|---|---|
| `gauss_flows_maps.bijections` | couplings `AffineCoupling`, `GINCoupling`, `RQSplineCoupling`, `CircularRQSplineCoupling`, `DeepSigmoidCoupling`, `MixtureGaussianCDFCoupling`, `ContinuousAffineCoupling`; marginals `MixtureGaussianCDF`, `MixtureLogisticCDF`, `RQSplineMarginal`, `CircularRationalQuadraticSpline`, `HistogramCDF`, `InverseGaussCDF`, `Elementwise`; linear `HouseholderRotation`, `OrthogonalRotation`, `FixedRotation`, `LULinearPermute`, `Invertible1x1Conv`, `Orthogonal1x1Conv`, `OrthogonalConvExponential`, `MatrixExponential`, `HaarWavelet`, `Squeeze`; normalisation `ActNorm`, `ActNorm1D`, `BatchNorm`, `GeneralizedDivisiveNormalization`, `GeneralizedDivisiveNormalization1D`; periodic `PeriodicShift`, `PeriodicWrap`; classic `PlanarFlow`, `SylvesterFlow`; time gates `TimeFourier`, `TimeIdentity`, `TimeTanh` | flowjax bijections on a single event, each returning a scalar log-determinant; `PlanarFlow` and `SylvesterFlow` run only in the generative direction |
| `gauss_flows_maps.surjections` | `AbstractSurjection`, `AbstractStochastic`, `SimpleAbsSurjection`, `SimpleSortSurjection`, `SimpleMaxPoolSurjection2d`, `Augment`, `Slice`, `VAE`, `StochasticPermutation` | The SurVAE layers (Nielsen et al., 2020), with the flags `stochastic_forward`, `stochastic_inverse` and `lower_bound` |
| `gauss_flows_maps.conditioning` | `Conditioner`, `AbstractConditioner`, `ConcatConditioner`, `AffineModulation`, `HyperLinear`, `zero_readout`, `pack_time_control`, `unpack_time_control`, `time_control_cond_shape` | `Conditioner` modulates a bijection by a context; the conditioners map an activation and a code to an output, and the last three pack a time and a control into one flowjax condition |
| `gauss_flows_maps.reparam` | `AbstractReparametrisation`, `Reparametrised`, `Composed`, `CholeskyFactor`, `Simplex` | $`\theta = g(\mathbf{u})`$ with its inverse and log-derivative; `parameter(value)` returns a `paramax.Parameterize` leaf |
| `gauss_flows_maps.monotone` | `monotone_inverse`, `Chandrupatla` | Bracketed inverse of an elementwise increasing function (a mixture-CDF quantile, a flow transformer), differentiated by the implicit function theorem |
| `gauss_flows_maps.sphere` | `tangent_basis`, `expmap_sphere`, `logmap_sphere` | Maps between the sphere and its tangent planes, for flows on $`S^{D-1}`$ |

## 📖 Documentation

- **[Bijections](https://jejjohnson.github.io/gauss_flows/reference/bijections/)**, **[conditioners](https://jejjohnson.github.io/gauss_flows/reference/conditioning/)**, **[surjections](https://jejjohnson.github.io/gauss_flows/reference/surjections/)**, **[reparametrisations](https://jejjohnson.github.io/gauss_flows/reference/reparam/)** and **[monotone inverses](https://jejjohnson.github.io/gauss_flows/reference/monotone/)**: the API reference of each module, generated from the docstrings.
- **[Capability index](https://jejjohnson.github.io/gauss_flows/reference/capabilities/)**: every public name of both packages on one page.
- **[Tutorials](https://jejjohnson.github.io/gauss_flows/)**: executed notebooks, among them [the coupling equivalence](https://jejjohnson.github.io/gauss_flows/coupling-equivalence/), [the circular spline on a torus](https://jejjohnson.github.io/gauss_flows/torus-circular-flow/) and [conditional flows three ways](https://jejjohnson.github.io/gauss_flows/conditional-flow-three-ways/).
- **Design pages** in the GeoStack docs: [the workspace layout](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_layout.md), [conditioning](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_conditioning.md), [monotone maps](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_monotone_maps.md) and [reparametrisation](https://github.com/jejjohnson/geostack/blob/main/docs/design/gauss_flows_reparametrisation.md).

## 🧩 Ecosystem

gauss-flows-maps sits in tier 1 of the Core layer of the [GeoStack](https://github.com/jejjohnson/geostack), and among the stack's libraries it imports only functax, so libraries far down the stack can use its maps without the flows. It owns invertible and conditioned maps, and composes the rest in:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_maps_ecosystem/gauss_flows_maps_ecosystem-dark.svg">
    <img alt="Packages that use gauss-flows-maps: gauss-flows-models, geonnax and pyrox-nn import it, with the modules each uses; argminax uses it only in tests and sesmax-core declares it without importing it; gauss-flows-maps builds on flowjax, equinox, paramax, optimistix, lineax, einx and functax" src="https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/gauss_flows_maps_ecosystem/gauss_flows_maps_ecosystem-light.svg" width="100%">
  </picture>
</p>

| Concern | Owner |
|---|---|
| The bijection interface, `Chain` and the spline its spline couplings wrap | [`flowjax`](https://github.com/danielward27/flowjax) |
| Modules and pytrees | [`equinox`](https://github.com/patrick-kidger/equinox) |
| Constrained parameters stored as leaves | [`paramax`](https://github.com/danielward27/paramax) |
| Root finding with an implicit adjoint, and the linear solves under it | [`optimistix`](https://github.com/patrick-kidger/optimistix), [`lineax`](https://github.com/patrick-kidger/lineax) |
| Monotone interpolants and axes under `HistogramCDF` | [`functax`](https://github.com/jejjohnson/functax) |

Dependencies point one way. [`gauss-flows-models`](../gauss-flows-models/README.md) builds every flow from these maps. [geonnax](https://github.com/jejjohnson/geonnax) imports the conditioners for its conditioned neural fields, [pyrox-nn](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-nn) the conditioners and `Reparametrised`, and [sesmax-core](https://github.com/jejjohnson/sesmax/tree/main/packages/sesmax-core) declares it so that its models store bounded parameters with `Reparametrised`, as its docs and tests do. [argminax](https://github.com/jejjohnson/argminax) takes a reparametrisation by protocol and uses this package only in its tests.

## 🌳 Repository layout

```
src/gauss_flows_maps/
├── __init__.py        ← the version and the list of public modules
├── bijections.py      ← public modules, each re-exporting from _src/
├── surjections.py
├── conditioning.py
├── reparam.py
├── monotone.py
├── sphere.py
└── _src/              ← transforms/ (bijections, surjections, stochastic), reparam/, monotone/, conditioners, nn/
tests/                 ← one file per family: round trips, log-determinants against autodiff, jit and vmap
```

## ⚙️ Development

The package is developed inside the workspace, from the repository root:

```bash
uv run poe install                                                # every dependency group + the pre-commit hooks
uv run pytest --no-cov packages/gauss-flows-maps/tests            # this package's tests
uv run poe check                                                  # lint, format check, typecheck, all tests with the coverage floor
```

[`AGENTS.md`](../../AGENTS.md) holds the rules for contributors and coding agents: the module map, the bijection and surjection contracts, and the tests that enforce them.

## 🎓 References

- Chandrupatla (1997). A new hybrid quadratic/bisection algorithm for finding the zero of a nonlinear function without using derivatives. *Advances in Engineering Software* 28(3), 145–149.
- Durkan, Bekasov, Murray and Papamakarios (2019). [Neural Spline Flows](https://arxiv.org/abs/1906.04032). *NeurIPS*.
- Huang, Krueger, Lacoste and Courville (2018). [Neural Autoregressive Flows](https://arxiv.org/abs/1804.00779). *ICML*.
- Kingma and Dhariwal (2018). [Glow: Generative Flow with Invertible 1x1 Convolutions](https://arxiv.org/abs/1807.03039). *NeurIPS*.
- Nielsen, Jaini, Hoogeboom, Winther and Welling (2020). [SurVAE Flows: Surjections to Bridge the Gap between VAEs and Flows](https://arxiv.org/abs/2007.02731). *NeurIPS*.
- Peebles and Xie (2023). [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748). *ICCV*.
- Perez, Strub, de Vries, Dumoulin and Courville (2018). [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871). *AAAI*.
- Rezende, Papamakarios, Racanière, Albergo, Kanwar, Shanahan and Cranmer (2020). [Normalizing Flows on Tori and Spheres](https://arxiv.org/abs/2002.02428). *ICML*.

## 📄 License

MIT. See [LICENSE](../../LICENSE).
