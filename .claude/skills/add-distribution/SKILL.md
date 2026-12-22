---
name: add-distribution
description: Add a base distribution to gauss-flows-models — a FlowJax AbstractDistribution under packages/gauss-flows-models/src/gauss_flows_models/_src/distributions/ with _log_prob and _sample for one event, exports through _src/distributions/__init__.py and the public module gauss_flows_models.distributions, a docs/api/distributions.md entry, the capability index and tests against a reference density. Use when asked to add a flow base, a conditional Gaussian or a manifold distribution.
---

# Add a base distribution

Read "3. Base distributions" under "The contracts" in `.claude/rules/code.md` first; this is the step-by-step.

## 1. Make sure it does not exist yet

- Search `docs/api/capabilities.md`: `GaussianMixture`, `LowRankGaussian`, `StructuredGaussian` (any gaussx covariance operator), `ConditionalDiagGaussian`, `ClassCondDiagGaussian`, `UniformOnSphere`, `VonMisesFisher`.
- A NumPyro distribution used as a base is `pyrox_flows.NumpyroBase` (gauss_flows does not import numpyro); a plain Gaussian, Laplace or Student-t is already in `flowjax.distributions`.

## 2. Write it (`packages/gauss-flows-models/src/gauss_flows_models/_src/distributions/<name>.py`)

One concept per file, directly under `distributions/` (`mixture.py`, `low_rank.py`, `sphere.py`).

- Subclass `flowjax.distributions.AbstractDistribution`, an `eqx.Module`. Declare `shape: tuple[int, ...]` (the event shape) and `cond_shape` (`ClassVar[None] = None` when unconditional, as `GaussianMixture` does). Array fields are the trainable parameters; fixed configuration is `eqx.field(static=True)`.
- Implement `_log_prob(self, x, condition=None)`, returning a scalar for one event, and `_sample(self, key, condition=None)`, returning one event. FlowJax's public `log_prob` and `sample` vmap them over sample and batch shapes and check shapes, so never handle a batch axis inside.
- A constructor that draws random parameters takes `key` first and options keyword-only; invalid arguments raise `ValueError` naming the argument (`GaussianMixture` rejects `n_components <= 0` and non-1D event shapes).
- Use `jax.scipy.special.logsumexp` for mixtures and `jax.scipy.stats.norm.logpdf` for a Gaussian log-density (it is exact far in the tails); constrain parameters through `paramax` or an exp/softmax parameterisation, not by clipping.
- Docstring: the density in Unicode (`p(x) = ∑ₖ wₖ · N(x; locₖ, Σₖ)`), `Args:`, `Raises:`, `Shape:` (`log_prob: (D,) → scalar`, `sample: (key, sample_shape) → (*sample_shape, D)`) and an `Examples:` block. End the module with `__all__`.

## 3. Export it

1. `packages/gauss-flows-models/src/gauss_flows_models/_src/distributions/__init__.py`: import and `__all__`, sorted.
2. The public module `packages/gauss-flows-models/src/gauss_flows_models/distributions.py`: add it to the import from `gauss_flows_models._src.distributions` and to `__all__`. The package root lists only the public modules and does not change.

## 4. Document it

- Add `::: gauss_flows_models.distributions.<Name>` to `docs/api/distributions.md`, under "Euclidean bases" or "Manifold (sphere) distributions".
- `uv run poe capabilities`.

## 5. Tests (`packages/gauss-flows-models/tests/test_distributions_<name>.py`)

Model them on `packages/gauss-flows-models/tests/test_distributions_mixture.py`; import from `gauss_flows_models.distributions` and use the `key` fixture from the root `conftest.py`.

- **Shapes**, as `test_diagonal_sample_shape`: `dist.sample(key, sample_shape=(8,))` has shape `(8, D)` and is finite.
- **`log_prob` against a reference** written independently in the test (`_reference_log_prob` there), `jnp.allclose(actual, expected, atol=1e-5)`, for each parameterisation.
- **Sample and `log_prob` together**, as `test_sample_log_prob_roundtrip_finite`: finite log-probs of shape `(n,)`.
- **Sampling behaviour**, as `test_weights_respected`: bound a statistic by its sampling distribution.
- **Errors**: `test_event_shape_mismatch_raises`, `test_n_components_must_be_positive`, `test_only_1d_event_shape`.
- **As a flow base**, marked `@pytest.mark.integration` (`test_as_base_dist_in_gaussianization_flow`).
- **Tiers.** A training or fitting test is `@pytest.mark.slow` (`test_fits_known_gmm_via_log_prob_improvement`); unmarked tests stay fast.

## 6. Verify

```bash
uv run pytest --no-cov packages/gauss-flows-models/tests/test_distributions_mixture.py -k <name> -v
```

Replace the file with the one you added. Then the export and docs gates:

```bash
uv run pytest --no-cov tests/test_public_api.py tests/test_capabilities.py tests/test_docstrings_render.py
```

then the `pre-pr-check` skill.
