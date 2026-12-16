# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here.

The house style (Python, maths notation, prose, pseudocode, reports) comes from the maintainer's personal skills in [jejagents](https://github.com/jejjohnson/jejagents); "House style" and "Personal skills" below say which skill covers what and carry the essentials, so an agent without those skills installed can still follow them.

## What this repo is

`gauss_flows` is a JAX library of normalizing flows built on [FlowJax](https://github.com/danielward27/flowjax): Gaussianization flows (alternating marginal CDF transforms with rotations, the RBIG pattern), the SurVAE hierarchy of bijections, surjections and stochastic transforms (Nielsen et al. 2020), base distributions, flow factories and filters, NumPyro integration, and the information-theoretic measures those flows unlock (entropy, total correlation, mutual information, KL divergence, negentropy).

People build on it, so **each package is a library of primitives**: new code composes what is here and in FlowJax, and anything genuinely new lands where the next person will find and reuse it.

It is a uv workspace of two packages, and in geostack's dependency graph they sit on different layers:

- **gauss-flows-maps** (`packages/gauss-flows-maps/`, import `gauss_flows_maps`) sits in tier 1 of the Core layer: the invertible and conditioned maps (bijections, surjections, stochastic transforms, conditioning, sphere maps), which a Core library such as geonnax or argminax can use without the flows.
- **gauss-flows-models** (`packages/gauss-flows-models/`, import `gauss_flows_models`) sits in tier 0 of GeoML, "layers and flows": the flows built from those maps (`SurVAEFlow`, the factories, RBIG, `FFJORD`), the filters, the base distributions, training and the information-theoretic measures. It depends on gauss-flows-maps.

In each package every implementation lives under the private `src/<package>/_src/`, and the public API is a handful of public modules: `gauss_flows_maps` has `bijections`, `surjections`, `conditioning`, `monotone`, `sphere` and `reparam`, and `gauss_flows_models` has `flows`, `filters`, `distributions`, `inference` and `info_theory`. A package root's `__all__` lists only its public modules, and every public name is reached through its module (`from gauss_flows_maps.bijections import AffineCoupling`). The layout follows the SurVAE taxonomy.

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

### Boundaries

- **Runtime dependencies** are the ones in `[project] dependencies` of each package's `pyproject.toml`. gauss-flows-maps needs jax, flowjax, equinox, paramax, jaxtyping, einops, einx, optimistix, lineax and functax, the only stack library it imports. gauss-flows-models needs gauss-flows-maps, jax, flowjax, equinox, paramax and jaxtyping, and adds optax and tqdm (for `fit_gaussianization_flow`), diffrax, lineax and gaussx (the one stack library it imports). A new one needs discussion.
- **Maps never imports models.** gauss-flows-maps sits below gauss-flows-models, so nothing under `packages/gauss-flows-maps/` imports `gauss_flows_models` (`tests/test_public_api.py::test_maps_never_imports_models` checks it). Code that both packages need goes into gauss-flows-maps.
- **Stack position.** `tests/test_dependency_rules.py` is generated by geostack (`scripts/dependency_graph.py --guard gauss_flows` there) and must stay byte-identical: change the rules in geostack and regenerate it, never edit it here. It forbids imports of the stack libraries that sit above or beside gauss_flows (filterax, geonnax, kernellib, optax_bayes, plumax, pyrox, radtrax, somax, vardax, xtremax) and requires every stack import to be a declared dependency.

Whatever the package, dependencies point one way. gauss_flows has no users outside the stack, so a rename or removal of a public name lands without a deprecation window (owner's decision, 1 Dec 2026): the PR body lists every old and new import path, and the commit is marked breaking (`!` and a `BREAKING CHANGE:` footer).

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

Before writing a bijection, a log-density, an inverse or a measure, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, grouped by the module that defines it, with a one-line summary, followed by the public API of flowjax, equinox, paramax, functax, optimistix, diffrax and numpyro (gaussx, like jax, is left out: FFJORD uses only `gaussx_linalg.trace`). It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table below: several invariants live in exactly one place each.
3. **If it is missing, add it to the module that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a helper two modules need goes into `_src/utils.py`.
4. **One object, one name.** A name means one thing across both packages and the libraries it builds on (`tests/test_capabilities.py` fails when a gauss_flows name shadows an upstream one); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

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

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | Each package root lists its public modules and has no other submodule but `_src`; each module's `__all__` is unique and importable; gauss-flows-maps never imports gauss-flows-models; every exported name has a `docs/api` entry and every entry is exported |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects, or shadows an upstream name |
| `tests/test_docstrings_render.py` | No reStructuredText in docstrings; `Examples:` (plural) with `>>>` or fenced code, so mkdocstrings renders them |
| `tests/test_dependency_rules.py` | geostack's dependency rules (generated; never edit) |
| `packages/*/tests/test_transforms_*.py`, `packages/gauss-flows-maps/tests/test_continuous_affine_coupling.py`, `packages/gauss-flows-models/tests/test_ffjord.py` | Round trips (`x → y → x`), log-dets that cancel between directions and match `slogdet` of the Jacobian, shapes, `jit` and `vmap` |
| `packages/gauss-flows-models/tests/test_survae_base.py`, `packages/gauss-flows-models/tests/test_flows*.py` | The SurVAE flags and `SurVAEFlow`'s exact and lower-bound `log_prob`, the factories and the filters |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml` |
| `[tool.coverage.report] fail_under = 80` | Coverage of both packages' `src/`, combined over CI's four shards in the `coverage` job (and `uv run poe test-cov`) |
| `--strict-markers` (`addopts`) | Only the registered tier markers (`slow`, `integration`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on both packages' `src/` and `scripts` (with the `[tool.ty.rules]` suppressions tracked in #19) |

Docstring examples are not collected as doctests: three of them import `gaussx`, and the whole set takes about a minute. `tests/test_docstrings_render.py` checks that they render.

## Recipes

Step-by-step recipes for the common jobs live as plain Markdown in `.claude/skills/<name>/SKILL.md` (Claude Code loads them automatically; any agent can read and follow them), and two read-only review checklists in `.claude/agents/`:

| Job | Recipe |
|---|---|
| Add a bijection (coupling, elementwise, linear, …) | `add-bijection` |
| Add a surjection or stochastic transform | `add-surjection` |
| Add a base distribution | `add-distribution` |
| Add a conditioner `(h, c) → y` | `add-conditioner` |
| Add or update a guide page (MyST prose) | `add-guide-page` |
| Add or update an example notebook | `add-notebook` |
| Verify before a PR | `pre-pr-check` |
| Review a change | `gauss_flows-review` (+ the read-only `.claude/agents/reuse-reviewer.md` and `numerics-reviewer.md`) |
| Write a squash commit message | `squash-commit` |
| Link GitHub issues | `link-gh-issues` (templates in `.github/ISSUE_TEMPLATE/`; `uv run poe gh-labels`, `gh-sub`, `gh-block`, `gh-show`) |

There is no downstream plugin (a Claude Code skill for projects that use gauss_flows) yet: it is still to be written, now that the package and module names are final.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe                  # list every task (they live in [tool.poe.tasks] in pyproject.toml)
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier (no coverage)
uv run poe test-docs        # the tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tests (CI runs them after the merge)
uv run poe test-all         # every tier
uv run poe test-cov         # the unit tier with coverage and the 80 % floor
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check on both packages' src/ and scripts (what CI runs)
uv run poe check            # lint + format-check + typecheck + test-cov + test-docs
uv run poe capabilities     # regenerate docs/api/capabilities.md
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-check       # strict validation of both halves, no themed render
uv run poe docs-api         # Zensical API reference only (zensical build --strict)
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe precommit        # every pre-commit hook on every file
uv run poe build            # wheel + sdist into dist/
```

Extra arguments after a task name are passed to its command (`uv run poe test packages/gauss-flows-models/tests/test_flows.py -k sample`).

`addopts` turns coverage on, and a partial run never reaches the 80 % floor, so pass `--no-cov` when running part of the suite:

```bash
uv run pytest --no-cov packages/gauss-flows-maps/tests/test_transforms_coupling.py -k affine -v
```

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (training loops, large-sample convergence checks). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow (build a model, fit it, evaluate it), or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

The unit tier runs in four shards; a `coverage` job combines their data and applies `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml`, `full-tests.yml`, `stack-top.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

### Tests that assert on random draws

The root `conftest.py` gives every test, in `tests/` and in both packages' `tests/`, the fixed keys `key` (`jr.key(42)`) and `key2` (`jr.key(123)`) and the small datasets `data_2d` and `data_4d` drawn from them.

- **Incidental randomness** (any draw would do): use a fixed key, so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.

### Before every commit

All of these must pass, from the repo root:

1. `uv run poe test` and `uv run poe test-docs`: zero failures, plus the slow tests of the modules you changed.
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check packages/gauss-flows-maps/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check` on both packages' `src/` and `scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or `uv run poe docs-check`, or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

## Coding principles

1. **Think before coding.** State assumptions; if a request has several readings, name them instead of picking one silently; if something is unclear, stop and ask; push back when a simpler approach exists.
2. **Simplicity first.** The minimum code that solves the problem: no speculative features, no single-use abstractions, no configurability nobody asked for, no error handling for impossible cases.
3. **Surgical changes.** Touch only what the task needs; match the existing style; don't refactor or add docstrings to code you didn't change; remove only what your change made unused, and mention (don't delete) unrelated dead code.
4. **Goal-driven.** Turn the task into a check (a failing test, a reproduced bug, a closed form to match) and loop until it passes; for multi-step work, state the plan with a check per step.

These are the `karpathy-coding-principles` skill in four lines. When you suggest a change, propose the code; when you fix a bug or add a feature, add the test that checks it.

## House style

### Python

`python-style` is the house style. Its general rules:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

### JAX and Equinox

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

### Maths notation

Maths follows `eman-style-math` in every format: the letter says what kind of object a symbol is, the subscript says which variable it belongs to, and every symbol is defined, with its shape, before it is used.

- **Code and docstrings:** Unicode only (x̄, σ², Σ⁻¹, ∑, 𝔼, ⊙), never `$…$`; identifiers stay ASCII.
- **MyST prose and MkDocs pages:** `$…$` and `$$…$$` with the kind-named macros (`\vect{x}`, `\gvect{\mu}`, `\mat{K}`, `\gmat{\Sigma}`). The macros are installed in `docs/myst.yml` (`math:`) and `docs/api/javascripts/mathjax.js`; regenerate both with the skill's `scripts/emit_macros.py` when the macros change.
- **GitHub issues and PRs:** expand the macros first (`scripts/expand_macros.py`), display maths in a `math` fence.
- **Everywhere:** each `$…$` expression on one source line; no spacing or sizing macros (`\,`, `\;`, `\quad`, `\qquad`, `\big`, `\tfrac`, `\boxed`, `\cdots`, `\operatorname`). Check a page with `uv run --with cyclopts --with loguru --with pyyaml python ~/.claude/skills/eman-style-math/scripts/check_math.py <file> --target myst` (the skill's scripts need those three packages, which this repo does not install).

### Prose and diagrams

- Markdown prose is never hard-wrapped: one line per paragraph or list item in docs, skills and agent instructions; issue bodies follow `report` (one sentence per line); PR text, one line per paragraph. Don't rewrap untouched text in a file you edit.
- Docs, READMEs and release notes written in the maintainer's voice follow `eman-prose-tech` (the docs register): plain words, "we" for the maintainers, parentheses rather than em dashes.
- Pseudocode in design pages, issues and READMEs follows `code-sketch`: a shapes header, the equation above each line, an aligned shape column and a status marker (`today (pkg)`, `proposed (X)`, `user`) on every call into the stack.
- Never draw ASCII box-and-arrow diagrams; use Mermaid (both docs halves render it). Directory trees stay plain text.

## Personal skills

The maintainer's skills live in [jejagents](https://github.com/jejjohnson/jejagents) and install into `~/.claude/skills/` with its `install.sh`. Use them when they are installed; the sections above carry what an agent without them needs. Where a skill and this file disagree, this file wins: it records gauss_flows's deliberate departures.

| Job | Skill |
|---|---|
| Write, review or refactor Python | `python-style` |
| Maths in docstrings, docs pages, issues or PRs | `eman-style-math` |
| Pseudocode in a design page, issue or README | `code-sketch` |
| Prose in the maintainer's voice (docs, README, release notes, PR descriptions) | `eman-prose-tech` |
| Write up a research, feature, bug, design, epic or chore report | `report`, then file it with `gh-issue` |
| File or link issues in another of the maintainer's repos | `gh-issue` (in this repo, `link-gh-issues` follows it) |
| A derivation walkthrough for the docs | `derivation`, with `derivation-myst` for a page in `docs/` |
| A learning explainer page | `explainer` |
| General coding discipline | `karpathy-coding-principles` ("Coding principles" above) |

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(bijections): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).

### Pull Request Review Comments

Fix a review comment in code, push the fix to the PR branch, then resolve its thread; don't post a reply comment. Don't resolve threads you didn't address.

```bash
# 1. List the review threads and their IDs
gh api graphql -f query='
  query($owner: String!, $repo: String!, $pr: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100) {
          nodes { id isResolved comments(first: 1) { nodes { body path line } } }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 2. Resolve an addressed thread
gh api graphql -f query='mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) { thread { isResolved } } }' \
  -f threadId=THREAD_ID
```

GraphQL is blocked in Claude sessions; there, and whenever the `gh` CLI is unavailable, use the GitHub MCP tools for the same operations (they can resolve review threads).

## Documentation

The docs are built by **two tools** and deployed as one site (`docs/README.md` has the rationale); `docs.yml` builds them on every PR and push to `main`, and `pages.yml` deploys `public/` to GitHub Pages from `main`.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, example notebooks, contributing, changelog | mystmd | `docs/*.md`, `docs/notebooks/` (toc in `docs/myst.yml`) | `/` |
| API reference | Zensical + mkdocstrings | `docs/api/` (`docs_dir` in `mkdocs.yml`) | `/reference/` |

`uv run poe docs` runs `scripts/build_docs.py`: it builds the API with `zensical build --strict` (Zensical reads `mkdocs.yml`), serves `site/` on port 8910 so mystmd can read its `objects.inv` (mystmd loads inventories only over http), runs `myst build --html --strict`, rewrites the localhost API URLs to `/reference/`, repairs anchors lowercased by mystmd's `$`-expansion bug, and fails if any internal link in the assembled `public/` site does not resolve. mystmd is a Node CLI (`npm install -g mystmd`), not a uv dependency; an old local mystmd may hang at the theme step, in which case `uv run poe docs-check` still validates both halves. If the theme download is blocked, `docs/README.md` says how to build against a local clone of the theme.

- **Prose is MyST Markdown**, not MkDocs-Material syntax: `:::{note}`, `:::{tab-set}`, `:::{dropdown}` directives, not `!!!` / `===` / `???`.
- **Link to the API** with the `xref:` protocol and the name's public module path: ``[`SurVAEFlow`](xref:api#gauss_flows_models.flows.SurVAEFlow)``, never a `_src` path (mystmd lowercases `$`-abbreviated anchors; see `docs/README.md`). A missing target fails `myst build --strict`.
- **URLs are flat**: a page's URL is its basename, with `_` turned into `-` (`notebooks/05_ffjord_2d.ipynb` → `/05-ffjord-2d/`), so keep basenames unique across `docs/` and `docs/notebooks/`; frontmatter `slug:` is ignored.
- **Site-nav URLs stay absolute** (`site.nav` in `docs/myst.yml`): the theme prefixes root-relative ones with `BASE_URL` a second time (`tests/test_build_docs.py` checks it).
- **API pages** (`docs/api/*.md`) are MkDocs-format pages, built by Zensical (which runs only the plugins it supports and ignores the rest silently; check its plugin list before adding one): prose plus `:::` blocks, `!!!` admonitions, listed in the `nav` of `mkdocs.yml`; docstrings are Google style (`docstring_style: google`) with Unicode maths; maths in the API pages themselves goes through MathJax (`pymdownx.arithmatex`), with the `eman-style-math` macros loaded by `docs/api/javascripts/mathjax.js`.
- **Notebooks** in `docs/notebooks/` are committed as executed `.ipynb` files, with no jupytext `.py` pair; mystmd renders the stored outputs and never re-executes them, so each must be listed in the `docs/myst.yml` toc, and a notebook is re-executed by hand when its code changes (`add-notebook`). Figures render inline with `plt.show()`: no `savefig`, no committed PNGs. Full standards: `.github/instructions/docs-examples.instructions.md`.
- **The tutorials** live in `docs/notebooks/<part>/` (Part 0 is `00_foundations/`) and build on the docs workspace package `gauss-flows-docs` (`docs/pyproject.toml`, import `gauss_flows_docs`): its `notebooks` extra holds everything the notebooks import, and its helpers give every figure one look and store it as a palette PNG (`use_compact_figures()`). The library packages never import it. Each display equation is written once with an `eq-<topic>-<name>` label and referenced elsewhere; `uv run poe equations` collects them into the equation bank `docs/equations.md`, which an agent can read instead of every notebook. `tests/test_equations.py` and `tests/test_tutorial_notebook_sizes.py` enforce both.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).

There is one exception, which the maintainer chose to publish: the contents pages of the two tutorial series, `docs/notebooks/tutorials.md` and `docs/notebooks/maps_tutorials.md`, list notebooks before they are written and give every row its status (exists, port, new). When a notebook lands, update its row in the same pull request. Work from either page is still tracked as GitHub issues.
