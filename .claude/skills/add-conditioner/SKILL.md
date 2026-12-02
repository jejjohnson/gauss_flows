---
name: add-conditioner
description: Add a conditioning layer to gauss-flows-maps — an AbstractConditioner subclass c(h, z) -> y (concatenation, feature-wise modulation, hypernetwork style) built by init(num_features, cond_dim, *, key, **options), in packages/gauss-flows-maps/src/gauss_flows_maps/_src/conditioners.py, public in gauss_flows_maps.conditioning, with the docs/api/conditioning.md entry, the capability index and tests. Use when asked to add FiLM-like modulation, a hypernetwork, or latent / context conditioning of an activation.
---

# Add a conditioner

Read the module docstring of `packages/gauss-flows-maps/src/gauss_flows_maps/_src/conditioners.py` and the prose of `docs/api/conditioning.md` first; this is the step-by-step. A conditioner is not a bijection: a bijection modulated by a context is `Conditioner` (the `add-bijection` skill), and a conditioner `c(h, z) → y` is the layer inside it, or inside a conditioned neural field in geonnax. Two users depend on the classes' surface beyond this package:

- geonnax's `ConditionedINR` builds a conditioner after every layer of an inner network through `cls.init(num_features=..., cond_dim=..., key=...)`, so that keyword interface is part of the contract (`HyperLinear` is special-cased there because it needs `target_in` and `target_out`; avoid adding another special case).
- pyrox-nn's Bayesian conditioners swap `proj.weight` / `proj.bias` and `generator.weight` / `generator.bias` by name, so the field names are part of the contract.

## 1. Make sure it does not exist yet

- `ConcatConditioner` (`y = W [h ; z] + b`), `AffineModulation` (FiLM, `y = γ(z) ⊙ h + β(z)`, with `gamma_activation` in `"one_plus_tanh"`, `"exp"`, `"softplus"`, `"identity"`; `log_det` in `"exp"` mode) and `HyperLinear` (`(W, b) = g(z)`, then `y = W x + b`): search `docs/api/capabilities.md`.
- A new γ activation is a new `gamma_activation` value in `_apply_gamma` (and `_GAMMA_ACTIVATIONS`, `GammaActivation`), not a new class.
- An encoder of the context itself (lon/lat, time features, covariates) belongs to geonnax, not here; packing time and a control into a FlowJax `condition` is `pack_time_control`.

## 2. Write it (`packages/gauss-flows-maps/src/gauss_flows_maps/_src/conditioners.py`)

- `class Name(AbstractConditioner)`: it inherits the static `num_features` (`h.shape[-1]`) and `cond_dim` (`z.shape[-1]`). Add its parameters as fields, with an `eqx.nn.Linear` named like the existing ones (`proj` for a projection of `[h ; z]`, `generator` for a map from `z` to parameters) so wrappers can swap `.weight` and `.bias`, and its configuration as static fields (`eqx.field(static=True)`).
- `@classmethod init(cls, num_features, cond_dim, *, key, **options)`: the conditioners keep geonnax's keyword-`key` interface rather than gauss_flows's key-first constructors, because `ConditionedINR.init` calls it that way. Validate sizes and options with a `ValueError` that names the argument.
- Initialise so the conditioner is the identity in `h` for every code: `AffineModulation` starts its generator at weight 0 and bias (0, r₀) with r₀ = σ⁻¹(1) (`zero_readout` does it for any readout), and `ConcatConditioner` at `[I | 0]` (gate B-G1, `test_identity_at_init_for_every_code`, checks both). A large random modulation at init destroys the inner network's initialisation.
- `__call__(self, h: Float[Array, " C"], z: Float[Array, " K"]) -> Float[Array, " C"]` on one example, checking `h.shape[-1]` and `z.shape[-1]` against the static sizes; use einx for the concatenations, splits and reductions, as the existing classes do.
- Docstring: a one-line summary with the formula in Unicode, the parameter count, `Args:`, `References:` when a paper defines it, and a plural `Examples:` section with `>>>` lines (the typical case, an edge case, and `jax.vmap` over a batch of `(h, z)`). Add the name to the module's `__all__`.

## 3. Export, document, index

- Import it in `packages/gauss-flows-maps/src/gauss_flows_maps/conditioning.py` and add it to `__all__` (ruff's `RUF022` keeps it sorted); the package root does not change.
- Add `::: gauss_flows_maps.conditioning.<Name>` to `docs/api/conditioning.md` and a bullet to its prose saying what the layer computes and when to pick it (`tests/test_public_api.py` fails if an exported name has no entry).
- `uv run poe capabilities` to regenerate `docs/api/capabilities.md`.
- If geonnax's `ConditionedINR` should offer it, say so in the PR body: its `conditioner_cls` list lives in geonnax.

## 4. Tests (`packages/gauss-flows-maps/tests/test_conditioners.py`)

- shapes on one example and under `jax.vmap`;
- identity (or the documented behaviour) at init;
- the `z.shape[-1] != cond_dim` and `h.shape[-1] != num_features` errors, and option validation;
- a changed initialisation of an existing class updates the `test_init_matches_geonnax` cases on purpose and says why in the commit; `test_call_matches_geonnax` (geonnax's parameters in, geonnax's outputs out, to 0 in float32) keeps passing unless the forward pass is meant to change.

## 5. Verify

```bash
uv run pytest --no-cov -q packages/gauss-flows-maps/tests/test_conditioners.py
uv run pytest --no-cov -q tests/test_public_api.py tests/test_capabilities.py tests/test_docstrings_render.py
```

then the `pre-pr-check` skill.
