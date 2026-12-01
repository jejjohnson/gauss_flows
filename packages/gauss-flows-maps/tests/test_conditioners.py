"""Tests of the conditioners `ConcatConditioner`, `AffineModulation` and `HyperLinear`.

The shape, ``vmap``, identity, ``log_det`` and validation tests are the conditioner
tests of geonnax's "Tier B: conditioning" section, ported. The gate tests compare
with geonnax itself: ``tests/data/conditioners_geonnax_91efd7c.npz`` holds, for
each class built by geonnax's ``_conditioners.py`` at ``91efd7c`` with a fixed key,
its generator (or projection) parameters, a batch of five inputs ``(h, z)`` drawn
from ``numpy.random.default_rng(0)``, and the outputs of ``jax.vmap`` of the layer
on them (and of ``log_det`` in ``"exp"`` mode). `HyperLinear`'s initialisation has
changed since (gauss_flows#179), so for it only the forward pass is compared. The
file was written by a script that imported geonnax's ``_conditioners.py`` at
``91efd7c`` under this workspace's locked JAX (0.9.2); these tests do not import
geonnax. In one environment the two
copies agree bit for bit; geonnax's own environment (JAX 0.10.1) moves the outputs
by at most 2.4e-7, the last bit, and so does another CPU's matrix-multiply kernel
(1.2e-7 on CI), so the outputs are compared to 1e-6 while the parameters, which come
from the random number generator alone, are compared bit for bit.
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from gauss_flows_maps.conditioning import (
    AbstractConditioner,
    AffineModulation,
    ConcatConditioner,
    HyperLinear,
)


REFERENCE = Path(__file__).parent / "data" / "conditioners_geonnax_91efd7c.npz"
GAMMA_ACTIVATIONS = ("one_plus_tanh", "exp", "softplus", "identity")


def _build(case: str) -> AbstractConditioner:
    """Build the layer of a reference case with the key and sizes the script used."""
    if case == "concat":
        return ConcatConditioner.init(num_features=8, cond_dim=4, key=jr.key(0))
    if case.startswith("affine_"):
        return AffineModulation.init(
            num_features=6,
            cond_dim=3,
            key=jr.key(1),
            gamma_activation=case.removeprefix("affine_"),  # ty: ignore[invalid-argument-type]
        )
    if case == "hyper":
        return HyperLinear.init(target_in=4, target_out=8, cond_dim=3, key=jr.key(2))
    if case == "hyper_scale":
        return HyperLinear.init(
            target_in=4, target_out=8, cond_dim=3, key=jr.key(2), init_scale=0.5
        )
    raise ValueError(f"unknown case {case!r}")


def _linear_name(case: str) -> str:
    return "proj" if case == "concat" else "generator"


CASES = [
    "concat",
    *(f"affine_{act}" for act in GAMMA_ACTIVATIONS),
    "hyper",
    "hyper_scale",
]


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    with np.load(REFERENCE) as data:
        return dict(data)


# ---- gate: the same output as geonnax at 91efd7c ---------------------------


# HyperLinear's initialisation changed on purpose (gauss_flows#179), so only the
# forward pass of its cases is compared with geonnax.
INIT_CASES = [case for case in CASES if not case.startswith("hyper")]


@pytest.mark.parametrize("case", INIT_CASES)
def test_init_matches_geonnax(case: str, reference: dict[str, np.ndarray]) -> None:
    """The same key draws the same parameters as geonnax, bit for bit."""
    layer = _build(case)
    linear = getattr(layer, _linear_name(case))
    prefix = f"{case}/{_linear_name(case)}"
    np.testing.assert_array_equal(
        np.asarray(linear.weight), reference[f"{prefix}/weight"]
    )
    np.testing.assert_array_equal(np.asarray(linear.bias), reference[f"{prefix}/bias"])


@pytest.mark.parametrize("case", CASES)
def test_call_matches_geonnax(case: str, reference: dict[str, np.ndarray]) -> None:
    """Given geonnax's parameters, it returns geonnax's outputs, to 1e-6."""
    layer = _build(case)
    name = _linear_name(case)
    prefix = f"{case}/{name}"
    layer = eqx.tree_at(
        lambda m: (getattr(m, name).weight, getattr(m, name).bias),
        layer,
        (
            jnp.asarray(reference[f"{prefix}/weight"]),
            jnp.asarray(reference[f"{prefix}/bias"]),
        ),
    )
    h = jnp.asarray(reference[f"{case}/h"])
    z = jnp.asarray(reference[f"{case}/z"])
    y = jax.vmap(layer)(h, z)
    assert y.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(y), reference[f"{case}/y"], rtol=1e-6, atol=1e-6
    )
    if case == "affine_exp":
        assert isinstance(layer, AffineModulation)
        log_det = jax.vmap(layer.log_det)(z)
        np.testing.assert_allclose(
            np.asarray(log_det), reference[f"{case}/log_det"], rtol=1e-6, atol=1e-6
        )


# ---- ported from geonnax's "Tier B: conditioning" ---------------------------


def test_concat_conditioner_shape() -> None:
    cond = ConcatConditioner.init(num_features=8, cond_dim=4, key=jr.key(0))
    out = cond(jnp.ones(8), jnp.ones(4))
    assert out.shape == (8,)


def test_concat_conditioner_vmap_over_batch() -> None:
    cond = ConcatConditioner.init(num_features=8, cond_dim=4, key=jr.key(0))
    out = jax.vmap(cond)(jnp.ones((5, 8)), jnp.ones((5, 4)))
    assert out.shape == (5, 8)


def test_affine_modulation_identity_at_init() -> None:
    """With a zero context, raw_γ = 0, so γ = 1 + tanh(0) = 1 and β = 0."""
    cond = AffineModulation.init(num_features=6, cond_dim=3, key=jr.key(0))
    h = jnp.arange(6.0)
    out = cond(h, jnp.zeros(3))
    assert jnp.allclose(out, h, atol=1e-6)


def test_affine_modulation_log_det_exp_only() -> None:
    cond = AffineModulation.init(
        num_features=4, cond_dim=2, key=jr.key(0), gamma_activation="exp"
    )
    assert cond.log_det(jnp.zeros(2)).shape == ()
    tanh = AffineModulation.init(num_features=4, cond_dim=2, key=jr.key(0))
    with pytest.raises(NotImplementedError, match="gamma_activation='exp'"):
        tanh.log_det(jnp.zeros(2))


def test_hyper_linear_single_example() -> None:
    hyper = HyperLinear.init(target_in=4, target_out=8, cond_dim=3, key=jr.key(0))
    out = hyper(jnp.ones(4), jnp.ones(3))
    assert out.shape == (8,)


def test_hyper_linear_vmap_over_batch() -> None:
    hyper = HyperLinear.init(target_in=4, target_out=8, cond_dim=3, key=jr.key(0))
    out = jax.vmap(hyper)(jnp.ones((6, 4)), jnp.ones((6, 3)))
    assert out.shape == (6, 8)


# ---- B-G2: HyperLinear starts at the target layer's variance (#179) ----------


def _generated_weight_ratio(
    hyper: HyperLinear, codes: jax.Array, target_std: float
) -> float:
    """std of the generated weights over codes and entries, divided by σ*."""
    # θ: (N, C_out·C_in + C_out), one generated parameter vector per code
    flat = jax.vmap(hyper.generator)(codes)
    # W: (N, C_out·C_in), the generated weights
    weights = flat[:, : hyper.target_out * hyper.target_in]
    return float(jnp.std(weights)) / target_std


# The ratio's relative spread from the draws is about √(1/(2NK) + 1/(2K·C_out·C_in))
# (N codes, K code dimensions): 2.2 % for K = 4, so 5 % is more than two of it.
@pytest.mark.parametrize("cond_dim", [4, 16, 64])
@pytest.mark.parametrize("init_scale", [1.0, 0.5])
def test_hyper_linear_generated_std_matches_target(
    cond_dim: int, init_scale: float
) -> None:
    """Over 256 codes z ~ 𝒩(0, I), std(W) / σ* is within 5 % of `init_scale`."""
    # a SIREN hidden layer's half-width a = √(6/C_in)/ω with ω = 30, target_std = a/√3
    target_std = (6.0 / 64) ** 0.5 / 30.0 / 3.0**0.5
    key_init, key_codes = jr.split(jr.key(cond_dim))
    hyper = HyperLinear.init(
        64,
        64,
        cond_dim,
        key=key_init,
        target_std=target_std,
        init_scale=init_scale,
    )
    codes = jr.normal(key_codes, (256, cond_dim))
    ratio = _generated_weight_ratio(hyper, codes, target_std)
    assert ratio == pytest.approx(init_scale, rel=0.05)


@pytest.mark.parametrize("cond_dim", [4, 16, 64])
def test_hyper_linear_generated_std_with_cond_second_moment(cond_dim: int) -> None:
    """With m₂ = 4 and codes z ~ 𝒩(0, 4I), the ratio is still within 5 % of 1."""
    target_std = 0.05
    key_init, key_codes = jr.split(jr.key(cond_dim))
    hyper = HyperLinear.init(
        64,
        64,
        cond_dim,
        key=key_init,
        target_std=target_std,
        cond_second_moment=4.0,
    )
    # z = 2ε with ε standard normal, so the second moment of each z_k is 4
    codes = 2.0 * jr.normal(key_codes, (256, cond_dim))
    ratio = _generated_weight_ratio(hyper, codes, target_std)
    assert ratio == pytest.approx(1.0, rel=0.05)


def test_hyper_linear_default_target_std_is_eqx_linear() -> None:
    """Without `target_std` the generated W starts at eqx.nn.Linear's 1/√(3 C_in)."""
    key_init, key_codes = jr.split(jr.key(0))
    hyper = HyperLinear.init(32, 16, 8, key=key_init)
    codes = jr.normal(key_codes, (256, 8))
    linear_std = 1.0 / (3.0 * 32) ** 0.5
    ratio = _generated_weight_ratio(hyper, codes, linear_std)
    assert ratio == pytest.approx(1.0, rel=0.05)


def test_hyper_linear_generated_bias_starts_at_zero() -> None:
    hyper = HyperLinear.init(4, 8, 3, key=jr.key(0))
    codes = jr.normal(jr.key(1), (16, 3))
    flat = jax.vmap(hyper.generator)(codes)
    np.testing.assert_array_equal(np.asarray(flat[:, 4 * 8 :]), 0.0)


# ---- validation errors ------------------------------------------------------


@pytest.mark.parametrize("cls", [ConcatConditioner, AffineModulation])
@pytest.mark.parametrize(("num_features", "cond_dim"), [(0, 3), (4, 0)])
def test_init_rejects_non_positive_sizes(
    cls: type[ConcatConditioner] | type[AffineModulation],
    num_features: int,
    cond_dim: int,
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        cls.init(num_features=num_features, cond_dim=cond_dim, key=jr.key(0))


def test_affine_modulation_rejects_unknown_gamma_activation() -> None:
    with pytest.raises(ValueError, match="gamma_activation must be one of"):
        AffineModulation.init(
            num_features=4,
            cond_dim=2,
            key=jr.key(0),
            gamma_activation="sigmoid",  # ty: ignore[invalid-argument-type]
        )


def test_hyper_linear_rejects_bad_init_arguments() -> None:
    with pytest.raises(ValueError, match="must all be positive"):
        HyperLinear.init(target_in=0, target_out=8, cond_dim=3, key=jr.key(0))
    with pytest.raises(ValueError, match="init_scale"):
        HyperLinear.init(
            target_in=4, target_out=8, cond_dim=3, key=jr.key(0), init_scale=0.0
        )
    with pytest.raises(ValueError, match="target_std"):
        HyperLinear.init(
            target_in=4, target_out=8, cond_dim=3, key=jr.key(0), target_std=-1.0
        )
    with pytest.raises(ValueError, match="cond_second_moment"):
        HyperLinear.init(
            target_in=4,
            target_out=8,
            cond_dim=3,
            key=jr.key(0),
            cond_second_moment=0.0,
        )


@pytest.mark.parametrize(
    "layer",
    [
        ConcatConditioner.init(num_features=4, cond_dim=2, key=jr.key(0)),
        AffineModulation.init(num_features=4, cond_dim=2, key=jr.key(0)),
        HyperLinear.init(target_in=4, target_out=4, cond_dim=2, key=jr.key(0)),
    ],
    ids=["concat", "affine", "hyper"],
)
def test_call_rejects_mismatched_shapes(layer: AbstractConditioner) -> None:
    with pytest.raises(ValueError, match="cond_dim"):
        layer(jnp.ones(4), jnp.ones(3))
    with pytest.raises(ValueError, match="does not match"):
        layer(jnp.ones(5), jnp.ones(2))
