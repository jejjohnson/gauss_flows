---
name: add-bijection
description: Add a bijection to gauss-flows-maps — a FlowJax AbstractBijection under packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/bijections/<technique>/ with single-event shapes, a scalar log-det in both directions, exports through the _src subpackages and the public module gauss_flows_maps.bijections, a docs/api entry, the capability index and round-trip, log-det and Jacobian tests. Use when asked to add a coupling, elementwise CDF, linear, normalization, periodic or other exactly invertible layer.
---

# Add a bijection

Read "1. Bijections" under "The contracts" in `.claude/rules/code.md` first; this is the step-by-step.

## 1. Make sure it does not exist yet

- Search `docs/api/capabilities.md` and the "Reuse before you write" table in `.claude/rules/code.md`: a stack of layers is FlowJax `Chain` or `Scan`, a bisection inverse is `utils.bisection_inverse`, an empirical CDF is `HistogramCDF`.
- A bijection that FlowJax already ships (`flowjax.bijections`) is imported or wrapped, not rewritten; `AffineCoupling` wraps `flowjax.bijections.Coupling` with an `Affine` transformer.

## 2. Pick the file

One concept per file, in the subpackage of its technique under `packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/bijections/`:

| Technique | Subpackage | Exemplar |
|---|---|---|
| Masked-conditioner couplings | `coupling/` | `coupling/affine.py` |
| Per-dimension CDFs and splines | `elementwise/` | `elementwise/inverse_gauss.py` |
| Matrix-shaped layers (rotations, LU, 1×1 conv) | `linear/` | `linear/rotation.py` |
| ActNorm, BatchNorm, GDN | `normalization/` | `normalization/actnorm.py` |
| Wrap and shift on the torus | `periodic/` | `periodic/wrap.py` |
| Squeeze-style shape rewriters | `reshape/` | `reshape/squeeze.py` |
| Low-expressivity VI-only flows | `classic/` | `classic/planar.py` |

A wrapper that modulates a bijection by a context is `conditioner.py`, directly under `bijections/`, and is public in `gauss_flows_maps.conditioning`. An ODE-defined continuous flow belongs to gauss-flows-models, beside `FFJORD` in `packages/gauss-flows-models/src/gauss_flows_models/_src/continuous/ffjord.py`, and is public in `gauss_flows_models.flows`.

## 3. Write it

- Subclass `flowjax.bijections.AbstractBijection` (`from flowjax.bijections import AbstractBijection`), an `eqx.Module`. Declare `shape: tuple[int, ...]` and `cond_shape`: `cond_shape: ClassVar[None] = None` when unconditional (as `InverseGaussCDF` does), or a field that is `None` or `(cond_dim,)` when optional (as `AffineCoupling` does).
- Implement `transform_and_log_det(self, x, condition=None)` and `inverse_and_log_det(self, y, condition=None)`, each returning `(output, log_det)`. `transform` is the sampling direction (base to data) and `inverse` the density direction (data to base).
- **Single event.** `x.shape == self.shape` and `log_det` is a scalar `log |det ∂output/∂input|` of that direction (`jnp.sum` an elementwise log-det). No internal `vmap`, flatten or reshape for a batch axis.
- The two log-dets sum to zero at matching points, and each equals `slogdet` of the Jacobian of its direction.
- A generative-only layer implements one direction and raises `NotImplementedError` from the other, with a message saying what to use instead (`PlanarFlow`, `SylvesterFlow`).
- A constructor that draws random weights takes `key` first (`AffineCoupling(key, shape, *, cond_dim=None, ...)`) and keyword-only options after it; invalid arguments raise `ValueError` naming the argument.
- Constrain a parameter through `paramax` (`paramax.Parameterize`, `paramax.NonTrainable`), not by clipping in the forward pass. A monotone map without a closed-form inverse uses `utils.bisection_inverse` or `optimistix`, so gradients follow the implicit function theorem. No `jax.jit` inside the library.
- Docstring: a one-line summary, the defining equation in Unicode (`eman-style-math`, never `$…$`), `Args:`, `Raises:` when it raises, a `Shape:` section (`transform_and_log_det: (n_dims,) → (n_dims,), scalar log_det`) and an `Examples:` block with a single-event call and, where it makes sense, the layer in a chain or `SurVAEFlow`. End the module with `__all__ = ["<Name>"]`.

## 4. Export it

Add the name to each of these, keeping the lists sorted (`ruff` RUF022 checks `__all__`):

1. The technique subpackage, e.g. `packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/bijections/elementwise/__init__.py` (import and `__all__`).
2. `packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/bijections/__init__.py` (import from the subpackage and `__all__`).
3. `packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/__init__.py` (the import list and `__all__`).
4. The public module `packages/gauss-flows-maps/src/gauss_flows_maps/bijections.py` (the import from `gauss_flows_maps._src.transforms.bijections` and `__all__`). The package root `packages/gauss-flows-maps/src/gauss_flows_maps/__init__.py` lists only the public modules and does not change.

## 5. Document it

- Add `::: gauss_flows_maps.bijections.<Name>` to the matching section of `docs/api/bijections.md` (Coupling layers, Marginal (elementwise) transforms, Linear & rotation layers, Normalisation layers, Periodic layers, Reshape layers, Classic residual flows, Continuous (FFJORD) flows or Conditional wrappers). `tests/test_public_api.py` fails if an exported name has no entry.
- `uv run poe capabilities` to regenerate `docs/api/capabilities.md`; `tests/test_capabilities.py` fails when it is stale or when the name shadows an upstream one.
- If the layer changes the picture (a new family), mention it in the prose of `docs/api/bijections.md` and the row in `docs/api/index.md`.

## 6. Tests

Put them in the file for the technique, in the style of the existing ones: `packages/gauss-flows-maps/tests/test_transforms_coupling.py` for couplings, `packages/gauss-flows-maps/tests/test_transforms_marginal.py` for elementwise layers, `packages/gauss-flows-maps/tests/test_transforms_matrix_exponential.py` and `packages/gauss-flows-maps/tests/test_transforms_conv.py` for linear ones, `packages/gauss-flows-maps/tests/test_transforms_normalization.py`, `packages/gauss-flows-maps/tests/test_transforms_periodic.py`; a new family gets its own `packages/gauss-flows-maps/tests/test_transforms_<family>.py`. A test that needs `SurVAEFlow` or another gauss-flows-models name goes under `packages/gauss-flows-models/tests/` instead, as the rotation tests in `packages/gauss-flows-models/tests/test_transforms_rotation.py` do, because gauss-flows-maps never imports gauss-flows-models. Import from the public module (`from gauss_flows_maps.bijections import ...`), use the `key` fixture from the root `conftest.py`, and keep sizes small (`nn_width=16, nn_depth=1`).

- **Round trip and cancellation**, as `test_affine_coupling_forward_inverse`: `transform_and_log_det` then `inverse_and_log_det`, `jnp.allclose(x, x_rec)` and `jnp.allclose(log_det_f + log_det_i, 0.0)`.
- **Shapes**, as `test_affine_coupling_shape`: `y.shape == shape` and `log_det.shape == ()`.
- **Log-det against the Jacobian**, as `test_deep_sigmoid_coupling_logdet_matches_jacobian`: `jax.jacobian` of the forward map, `jnp.linalg.slogdet`, `jnp.allclose(log_det, logabsdet, atol=1e-5)`.
- **Error paths**: each `ValueError` with `pytest.raises(ValueError, match=...)`; a generative-only layer's `NotImplementedError`.
- **Gradients and `jit`** when the inverse is iterative (`test_mixture_gaussian_cdf_inverse_grad_matches_implicit`, `test_gin_coupling_jit_and_grad`).
- **Tiers.** Unmarked tests take at most 5 s. Mark a training loop or a large-sample check `@pytest.mark.slow`, and for a parametrised test only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`). Tests with random draws follow "Tests that assert on random draws" in `.claude/rules/tests.md`.

## 7. Verify

```bash
uv run pytest --no-cov packages/gauss-flows-maps/tests/test_transforms_marginal.py -k <name> -v
```

Replace the file with the one you added to. Then the export and docs gates:

```bash
uv run pytest --no-cov tests/test_public_api.py tests/test_capabilities.py tests/test_docstrings_render.py
```

then the `pre-pr-check` skill.
