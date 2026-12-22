---
paths:
  - "packages/*/src/**"
  - "scripts/**"
---

# Code

## Module map

`packages/gauss-flows-maps/src/gauss_flows_maps/`:

| `_src/` module | Owns | Public module |
|---|---|---|
| `transforms/base.py` | `AbstractSurjection` (the three class flags `stochastic_forward`, `stochastic_inverse`, `lower_bound`) and `AbstractStochastic` | `surjections` |
| `transforms/bijections/` | FlowJax `AbstractBijection` subclasses, one subpackage per technique: `coupling/` (`AffineCoupling`, `GINCoupling`, `RQSplineCoupling`, `CircularRQSplineCoupling`, `DeepSigmoidCoupling`, `MixtureGaussianCDFCoupling`, `ContinuousAffineCoupling`), `elementwise/` (`MixtureGaussianCDF`, `MixtureLogisticCDF`, `RQSplineMarginal`, `CircularRationalQuadraticSpline`, `HistogramCDF`, `InverseGaussCDF`), `linear/` (rotations, `LULinearPermute`, the 1×1 and exponential convolutions, `MatrixExponential`, `HaarWavelet`), `normalization/` (`ActNorm`, `ActNorm1D`, `BatchNorm`, the GDN layers), `periodic/`, `reshape/` (`Squeeze`), `classic/` (`PlanarFlow`, `SylvesterFlow`), and `conditioner.py` (`Conditioner`, public in `conditioning`) | `bijections` |
| `transforms/surjections/` | `SimpleAbsSurjection`, `SimpleSortSurjection`, `SimpleMaxPoolSurjection2d`, and `dimension/` (`Augment`, `Slice`) | `surjections` |
| `transforms/stochastic/` | `VAE`, `StochasticPermutation` | `surjections` |
| `transforms/_sphere_utils.py` | `tangent_basis`, `expmap_sphere`, `logmap_sphere` | `sphere` |
| `reparam/` | `AbstractReparametrisation`, `Reparametrised` (exp, softplus, sigmoid with bounds), `Composed`, `CholeskyFactor`, `Simplex`, and `parameter()`, which builds a `paramax.Parameterize` leaf | `reparam` |
| `nn/time_net.py` | Time gates for continuous couplings: `TimeFourier`, `TimeIdentity`, `TimeTanh` | `bijections` |
| `conditioning.py` | `pack_time_control`, `unpack_time_control`, `time_control_cond_shape` | `conditioning` |
| `monotone/` | `monotone_inverse` (the bracketed inverse of an elementwise increasing function, through `optimistix.root_find` with the implicit adjoint) and the `Chandrupatla` root finder | `monotone` |
| `conditioners.py` | The conditioners `(h, c) → y`: `AbstractConditioner`, `ConcatConditioner`, `AffineModulation`, `HyperLinear` (moved from geonnax), and `zero_readout` | `conditioning` |
| `utils.py`, `_protocols.py` | Private helpers (see "Reuse before you write") | none |

`packages/gauss-flows-models/src/gauss_flows_models/`:

| `_src/` module | Owns | Public module |
|---|---|---|
| `flows/` | The `SurVAEFlow` container and the factories `gaussianization_flow`, `coupling_gaussianization_flow`, `iterative_rbig`, `ClassCondFlow` | `flows` |
| `flows/kalman.py`, `flows/transform_filter.py`, `flows/conjugate_filter.py` | The filters `TransformFilter`, `ConjugateTransformFilter`, `normalizing_kalman_filter`, `rbig_conjugate_filter` | `filters` |
| `continuous/` | `FFJORD` | `flows` |
| `nn/diffeq_nets.py` | Vector fields for continuous flows: `DiffeqMLP`, `DiffeqConcat` | `flows` |
| `distributions/` | FlowJax `AbstractDistribution` bases: `GaussianMixture`, `LowRankGaussian` and `StructuredGaussian` (on `AbstractOperatorGaussian`, whose log-density and draws come from gaussx), `ConditionalDiagGaussian`, `ClassCondDiagGaussian`, `UniformOnSphere`, `VonMisesFisher`, `GMRFBase` (over a gaussx Gaussian Markov random field, typed by `GaussianFieldLike`) | `distributions` |
| `inference/`, `init/` | the loss `negative_log_likelihood`, the loop `fit_gaussianization_flow` and the RBIG warm starts `fit_rbig`, `fit_rbig_coupling` (the NumPyro bridges live in pyrox-flows) | `inference` |
| `info_theory.py` | The flow-based measures (`entropy`, `total_correlation`, `mutual_information`, `kl_divergence`, `negentropy`), their Gaussian closed forms (`gaussian_*`) and the RBIG-way reductions (`*_reduction`, `information_reduction`) | `info_theory` |

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your example and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **FlowJax** | `AbstractBijection` (every bijection), `AbstractDistribution` (every base distribution), `Transformed`, `Chain`, `Scan` | **Single event.** A method sees one event, `x.shape == self.shape`, and returns a scalar `log_det`; FlowJax enforces the shape at run time and vmaps over batches itself. `transform` is the sampling direction (base → data) and `inverse` the density direction (data → base). |
| **Equinox** | Every transform, distribution and flow is an `eqx.Module` | Modules are immutable pytrees: array leaves are the trainable parameters, `eqx.filter` / `eqx.filter_vmap` / `eqx.tree_at` handle them, and no `jax.jit` sits inside the library (the caller compiles once). |
| **paramax** | Constrained and frozen parameters (`paramax.Parameterize`, `paramax.NonTrainable`, `paramax.unwrap`) | Constrain a parameter through paramax, not by clipping in the forward pass. |
| **diffrax, gaussx** | `FFJORD`'s ODE solve, and its divergence as `gaussx_linalg.trace` of the vector field's Jacobian operator (`lineax.JacobianLinearOperator`) | The solver and the trace estimator are chosen in the constructor; never hand-roll an integrator or a trace estimator. |
| **optimistix** | Bisection inverses of the mixture-CDF and deep-sigmoid couplings | Root finds go through optimistix or `utils.bisection_inverse`, so gradients follow the implicit function theorem. |
| **functax** | The interpolants behind `HistogramCDF` | Interpolation and axes come from `functax.interp` and `functax.geometry`. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A loop over layers that accumulates `log_det`, a change-of-variables `log_prob` | FlowJax `Chain` / `Scan` inside `Transformed`; `SurVAEFlow` when the chain holds surjections or stochastic steps |
| A stack of identical layers | `eqx.filter_vmap` over the constructor, then FlowJax `Scan` |
| A training loop or a maximum-likelihood loss | `fit_gaussianization_flow`, or `negative_log_likelihood` inside your own loop; the docs train with pipekit-train (a docs dependency only) on the same loss |
| A data-driven initialisation of a Gaussianization flow | `fit_rbig`, `fit_rbig_coupling`, `iterative_rbig` |
| A bisection or Newton loop to invert a monotone map | `utils.bisection_inverse` (correct gradients), or `optimistix.root_find` with `optimistix.Bisection` |
| The divergence of a vector field | `gaussx_linalg.trace` of `lineax.JacobianLinearOperator(f, x, jac="fwd")`, exact or with `stochastic=True` (as `FFJORD._divergence` does) |
| A Gaussian entropy, total correlation, mutual information or KL in closed form | `gaussian_entropy`, `gaussian_total_correlation`, `gaussian_mutual_information`, `gaussian_kl_divergence` |
| A histogram marginal-entropy estimate | `info_theory._marginal_entropy_hist`, `_marginal_entropy_sum` |
| An empirical CDF with interpolation | `HistogramCDF` (built on `functax.interp`) |
| Concatenating time and a control into a FlowJax `condition` | `pack_time_control`, `unpack_time_control`, `time_control_cond_shape` |
| Sphere tangent bases, exponential or log maps | `tangent_basis`, `expmap_sphere`, `logmap_sphere` |
| A NumPyro distribution used as a flow base, or a flow as a NumPyro distribution or guide | `pyrox_flows` (`NumpyroBase`, `flow_to_numpyro`, `FlowGuide`), never code here: gauss_flows does not import numpyro |
| A wrapper that modulates a bijection by a context | `Conditioner` |
| A layer that conditions an activation on a code (concatenation, FiLM, a hypernetwork) | `ConcatConditioner`, `AffineModulation`, `HyperLinear` |
| A positive or bounded parameter, an inverse softplus, a Cholesky factor or simplex weights from free parameters | `gauss_flows_maps.reparam` (`Reparametrised(...).parameter(value)`, `CholeskyFactor`, `Simplex`) |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### 1. Bijections

- Subclass `flowjax.bijections.AbstractBijection`; declare `shape: tuple[int, ...]` and `cond_shape` (`ClassVar[None] = None` when unconditional).
- `transform_and_log_det(x, condition=None)` and `inverse_and_log_det(y, condition=None)` each return `(output, log_det)`, where `log_det` is the scalar `log |det ∂output/∂input|` of **that** direction. At matching points the two log-dets sum to zero, and `log_det` equals `slogdet` of the autodiff Jacobian.
- **Single event.** Inputs have `x.shape == self.shape`; never add internal `vmap`, flatten or reshape machinery for a leading batch axis.
- A generative-only layer (`PlanarFlow`, `SylvesterFlow`) raises `NotImplementedError` from the direction it cannot compute, with a message that says what to use instead.

### 2. Surjections and stochastic transforms

- Subclass `AbstractSurjection` (or `AbstractStochastic` when both directions sample) and set the three class flags: `stochastic_forward`, `stochastic_inverse`, `lower_bound`. `SurVAEFlow` reads them to know whether `log_prob` is exact or a lower bound.
- `forward_and_log_det(x, key, cond=None)` and `inverse_and_log_det(z, key, cond=None)` return `(output, log_det)`; a deterministic direction ignores `key`, a stochastic one draws from it. `log_det` is the likelihood contribution (exact, or a bound when `lower_bound` is true), a scalar, for one event.

### 3. Base distributions

- Subclass `flowjax.distributions.AbstractDistribution`; declare `shape` and `cond_shape`; implement `_log_prob(x, condition)` (scalar) and `_sample(key, condition)` (one event). FlowJax vmaps them over sample and batch shapes.

### 4. Public functions and modules

- Constructors that draw random weights take a PRNG key as their first argument (`AffineCoupling(key, shape, ...)`), as FlowJax does; options after it are keyword-only.
- Invalid arguments raise `ValueError` (neither package has a base exception) with a message that names the argument.
- **Documented.** Google-style docstring: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Args:`, `Returns:`, `Raises:`, a **`Shape:`** section (each method's input and output shapes under the single-event convention), and an `Examples:` block (plural) with `>>>` lines or a fenced block: the standalone single-event call and, where relevant, the layer inside `SurVAEFlow`. No reStructuredText (`tests/test_docstrings_render.py`).

### The public API

- Export a public name from its `_src` subpackage `__init__.py` and from its public module, e.g. `packages/gauss-flows-maps/src/gauss_flows_maps/bijections.py` (import and `__all__`, which ruff's `RUF022` keeps sorted). A package root's `__all__` lists only its public modules, never a name.
- Give it a `::: <package>.<module>.<Name>` entry on the matching page in `docs/api/`, e.g. `::: gauss_flows_maps.bijections.AffineCoupling` (`tests/test_public_api.py` checks every exported name has one, and no entry names something unexported).
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the public module path (``[`SurVAEFlow`](xref:api#gauss_flows_models.flows.SurVAEFlow)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

## House style: JAX and Equinox

gauss_flows uses JAX, so the JAX/Equinox rules of `python-style` apply, with the departures listed after them:

- **Layout.** Logic lives only under each package's `_src/`; the public modules only re-export. One concept per file, grouped by the SurVAE taxonomy (see "What this repo is").
- **Imports.** Modules under fixed aliases: `import equinox as eqx`, `import jax`, `import jax.numpy as jnp`, `import jax.random as jr`; jaxtyping names (`from jaxtyping import Array, ArrayLike, PRNGKeyArray`) and FlowJax base classes are imported by name.
- **Modules.** Arrays live in `eqx.Module`s as leaves; fixed configuration (`shape`, `cond_shape`, class flags) is a field or a `ClassVar`. Updates go through `eqx.tree_at`. `vmap` sits outside `jacrev`.
- **No `jax.jit` inside the library.** The caller compiles once at the top (around a training step or a whole `log_prob`); tests may jit, as callers do. The one exception is `fit_gaussianization_flow`, which is itself the top: a Python loop with early stopping that no caller can trace through, so it compiles its own epoch.
- **Precision.** The caller decides: preserve the input dtype and never cast silently. The suite runs in float32 by default (no `jax_enable_x64`), the precision users get.

gauss_flows departs from `python-style` in four places, on purpose, because it follows FlowJax's conventions so that its layers mix with FlowJax's:

- **Shapes** are the single-event convention of FlowJax, documented in each public docstring's `Shape:` section; inside a function, a non-trivial reshape, `vmap`, `rearrange` or `take_along_axis` carries a shape comment above it (`# x: (H, W, C) -> z: (H/2, W/2, C)`). Arrays are annotated `Array` / `ArrayLike`, not with jaxtyping dims. This is a rule for the packages; the tutorial notebooks under `docs/notebooks/<part>/` deliberately annotate every array with jaxtyping dimension names (`SampleState = Float[ArrayLike, "sample state"]`), as the "Code Cells" section of `.github/instructions/docs-examples.instructions.md` sets out.
- **PRNG keys** come first in constructors that draw random weights (`AffineCoupling(key, shape, ...)`), and second (after the event) in a surjection's `forward_and_log_det(x, key, cond=None)`, as in FlowJax, rather than keyword-only and last.
- **Errors** are plain `ValueError`s with a message naming the argument; there is no package base exception.
- **Rearranges** use einops where they are needed (`surjections/sort.py`, `surjections/pool.py`) rather than einx, and linear algebra uses `jnp.linalg` directly.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already (`scripts/build_docs.py` and `scripts/capabilities.py` show the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
