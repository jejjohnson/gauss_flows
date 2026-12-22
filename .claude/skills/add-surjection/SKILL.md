---
name: add-surjection
description: Add a SurVAE surjection or stochastic transform to gauss-flows-maps — an AbstractSurjection or AbstractStochastic subclass under packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/surjections/ or stochastic/ with the three class flags, keyed forward_and_log_det and inverse_and_log_det, exports, a docs/api/surjections.md entry, the capability index and tests. Use when asked to add a many-to-one, dimension-changing or stochastic layer that goes in a SurVAEFlow.
---

# Add a surjection or stochastic transform

Read "2. Surjections and stochastic transforms" under "The contracts" in `.claude/rules/code.md` and `packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/base.py` first; this is the step-by-step.

## 1. Make sure it needs to be one

- A deterministic, exactly invertible map is a bijection (`add-bijection`), not a surjection.
- Search `docs/api/capabilities.md`: `SimpleAbsSurjection`, `SimpleSortSurjection`, `SimpleMaxPoolSurjection2d`, `Augment`, `Slice`, `VAE`, `StochasticPermutation`.

## 2. Pick the base class and the file

| It… | Base class | Flags | Where |
|---|---|---|---|
| Is deterministic forward and samples in the inverse (an inference surjection) | `AbstractSurjection` | `stochastic_forward = False`, `stochastic_inverse = True`, `lower_bound = False` when the log-det is exact | `_src/transforms/surjections/` (`abs.py`, `sort.py`, `pool.py`; encoder/decoder ones that change dimension in `surjections/dimension/`) |
| Samples forward and is deterministic in the inverse (a generative surjection) | `AbstractSurjection` | `stochastic_forward = True`, `stochastic_inverse = False`, `lower_bound = True` | same |
| Samples in both directions | `AbstractStochastic`, which sets all three flags to `True` | inherited | `_src/transforms/stochastic/` (`vae.py`, `permutation.py`) |

`SurVAEFlow` reads the flags to know whether `log_prob` is exact or a lower bound, so set all three class flags explicitly as `ClassVar[bool]` (as `SimpleAbsSurjection` does) and say in the docstring why the bound is exact or not. Import the base with `from gauss_flows_maps._src.transforms.base import AbstractSurjection` (it is public as `gauss_flows_maps.surjections.AbstractSurjection`).

## 3. Write it

- Surjections do not inherit from FlowJax's `AbstractBijection`: this is a parallel hierarchy, an `eqx.Module`. Declare `shape: tuple[int, ...]` and `cond_shape: ClassVar[None] = None` (or the conditional shape).
- Implement `forward_and_log_det(self, x, key, cond=None)` and `inverse_and_log_det(self, z, key, cond=None)`, each returning `(output, log_det)`. `key` is second, after the event, as in FlowJax; a deterministic direction does `del key, cond`, a stochastic one draws from `key` (`jr.bernoulli(key, ...)`).
- `log_det` is the likelihood contribution, a scalar for one event: exact, or a bound when `lower_bound` is true. A shape-only surjection has a constant one (`-D · log 2` for `SimpleAbsSurjection`).
- Single event, as for bijections: no batch axis handled inside; `SurVAEFlow` vmaps `log_prob` and `sample`.
- Constructor validation raises `ValueError` naming the argument (`SimpleMaxPoolSurjection2d` rejects a bad shape). A shape comment sits above each non-trivial reshape (`# x: (H, W, C) -> z: (H/2, W/2, C)`). No `jax.jit` inside the library.
- Docstring: the forward and inverse maps and the log-det in Unicode, a reference to the paper (Nielsen et al. 2020 for the SurVAE hierarchy), `Args:`, `Shape:` and an `Examples:` block with the single-event call and the layer inside a `SurVAEFlow`, as `SimpleAbsSurjection` does. End the module with `__all__`.

## 4. Export it

Keep the lists sorted:

1. `packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/surjections/__init__.py` (or `.../surjections/dimension/__init__.py` and then the former, or `.../stochastic/__init__.py`): import and `__all__`.
2. `packages/gauss-flows-maps/src/gauss_flows_maps/_src/transforms/__init__.py`: the import list and `__all__`.
3. The public module `packages/gauss-flows-maps/src/gauss_flows_maps/surjections.py`: the import from `gauss_flows_maps._src.transforms.surjections` (or `.stochastic`) and `__all__`. The package root lists only the public modules and does not change.

## 5. Document it

- Add `::: gauss_flows_maps.surjections.<Name>` to `docs/api/surjections.md`, under "Surjections" or "Stochastic transforms".
- `uv run poe capabilities`.

## 6. Tests

Surjection and stochastic tests need `SurVAEFlow`, so they live in the gauss-flows-models package's tests: `packages/gauss-flows-models/tests/test_transforms_surjections.py` (it covers `StochasticPermutation` too); the flags and `SurVAEFlow`'s exact and lower-bound `log_prob` are in `packages/gauss-flows-models/tests/test_survae_base.py`; `VAE` is in `packages/gauss-flows-models/tests/test_transforms_stochastic.py`. Use the `key` fixture and split it with `jr.fold_in`.

- **Single-event round trip and log-dets**, as `test_simple_abs_single_event_forward_inverse`: output shapes, both `log_det`s have `shape == ()` and equal the expected constant or bound.
- **Distribution check** when the inverse samples, as `test_simple_abs_distribution_roundtrip`: vmap forward then inverse over a few thousand draws and check the result against the known distribution (`_assert_gaussian_ks`).
- **Dimension-changing layers**: the log-det against the encoder or decoder `log_prob` (`test_slice_forward_log_det_matches_decoder`, `test_augment_forward_log_det_matches_neg_encoder_log_prob`).
- **`jit` and `vmap`** (`test_simple_maxpool_forward_jit_and_vmap_compatible`) and **argument validation** (`test_simple_maxpool_rejects_bad_shape`).
- **Inside a `SurVAEFlow`**: `log_prob` and `sample` finite with the right shapes, marked `@pytest.mark.integration` (`test_survaeflow_integration_abs_sort_perm`).
- **Tiers.** Mark a training loop `@pytest.mark.slow` (`test_survaeflow_slice_chain_trains_10_steps_without_nan`); unmarked tests stay fast.

## 7. Verify

```bash
uv run pytest --no-cov packages/gauss-flows-models/tests/test_transforms_surjections.py -k <name> -v
```

Then the export and docs gates:

```bash
uv run pytest --no-cov tests/test_public_api.py tests/test_capabilities.py tests/test_docstrings_render.py packages/gauss-flows-models/tests/test_survae_base.py
```

then the `pre-pr-check` skill.
