"""Tests for the FiLM-style Conditioner wrapper."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from gauss_flows_maps.bijections import (
    AffineCoupling,
    HouseholderRotation,
    OrthogonalRotation,
)
from gauss_flows_maps.conditioning import AffineModulation, Conditioner


@pytest.mark.slow
def test_shape_contracts_and_metadata(key):
    inner = OrthogonalRotation(shape=(4,))
    bij = Conditioner(key, inner=inner, cond_dim=2)
    assert bij.shape == (4,)
    assert bij.cond_shape == (2,)

    x = jr.normal(jr.fold_in(key, 1), (4,))
    cond = jnp.array([0.5, -0.5])
    y, log_det = bij.transform_and_log_det(x, cond)
    assert y.shape == (4,)
    assert log_det.shape == ()
    assert jnp.isfinite(log_det)


def _random_objective(model, step_key):
    """Negative log-likelihood, under a standard normal base, of random data.

    The data are standard normal draws with a random shift and scale, so each
    step pulls the layer a different way while the loss stays bounded below.
    """
    noise_key, shift_key, scale_key, cond_key = jr.split(step_key, 4)
    shift = jr.normal(shift_key, model.shape)
    scale = jnp.exp(0.5 * jr.normal(scale_key, model.shape))
    data = shift + scale * jr.normal(noise_key, model.shape)
    cond = jr.normal(cond_key, model.cond_shape)
    # -log p(x | c) = ½ ‖f⁻¹(x)‖² - log |det ∂f⁻¹/∂x| + const
    z, log_det = model.inverse_and_log_det(data, cond)
    return 0.5 * jnp.sum(z * z) - log_det


@pytest.mark.parametrize(
    "scale_map", ["exp", "softplus", "one_plus_tanh"], ids=lambda m: m
)
def test_identity_at_init_for_every_condition(key, scale_map):
    """B-G1: at init the layer equals its inner bijection for 64 conditions."""
    inner = HouseholderRotation(n_reflections=2, shape=(4,))
    bij = Conditioner(key, inner=inner, cond_dim=3, scale_map=scale_map)
    xs = jr.normal(jr.fold_in(key, 1), (64, 4))
    # c ~ N(0, 4I), wider than the unit scale the head would see in training
    conds = 2.0 * jr.normal(jr.fold_in(key, 2), (64, 3))
    ys, log_dets = jax.vmap(bij.transform_and_log_det)(xs, conds)
    ys_inner, log_dets_inner = jax.vmap(inner.transform_and_log_det)(xs)
    assert jnp.allclose(ys, ys_inner, atol=1e-6)
    assert jnp.allclose(log_dets, log_dets_inner, atol=1e-6)


@pytest.mark.slow
def test_roundtrip_and_logdet_cancel_after_training(key, random_gradient_steps):
    """B-G3: after 10 random gradient steps the inverse undoes the forward map."""
    inner = OrthogonalRotation(shape=(4,))
    bij = Conditioner(key, inner=inner, cond_dim=3)
    bij = random_gradient_steps(bij, _random_objective, jr.fold_in(key, 5))
    xs = jr.normal(jr.fold_in(key, 1), (64, 4))
    conds = jr.normal(jr.fold_in(key, 2), (64, 3))
    ys, log_det_f = jax.vmap(bij.transform_and_log_det)(xs, conds)
    # training moved the layer away from its inner bijection
    assert not jnp.allclose(ys, jax.vmap(inner.transform)(xs), atol=1e-3)
    x_rec, log_det_i = jax.vmap(bij.inverse_and_log_det)(ys, conds)
    assert jnp.allclose(x_rec, xs, atol=1e-5)
    assert jnp.allclose(log_det_f + log_det_i, 0.0, atol=1e-5)


@pytest.mark.slow
def test_logdet_matches_jacobian_slogdet(key, random_gradient_steps):
    inner = OrthogonalRotation(shape=(3,))
    bij = Conditioner(key, inner=inner, cond_dim=2)
    bij = random_gradient_steps(bij, _random_objective, jr.fold_in(key, 5))
    x = jr.normal(jr.fold_in(key, 1), (3,))
    cond = jnp.array([0.4, -0.3])

    def fwd(inp):
        y, _ = bij.transform_and_log_det(inp, cond)
        return y

    _, log_det = bij.transform_and_log_det(x, cond)
    jac = jax.jacrev(fwd)(x)
    _, slogdet_logdet = jnp.linalg.slogdet(jac)
    assert jnp.allclose(log_det, slogdet_logdet, atol=1e-5)


def test_condition_affects_output_after_training(key, random_gradient_steps):
    inner = HouseholderRotation(n_reflections=2, shape=(4,))
    bij = Conditioner(key, inner=inner, cond_dim=2)
    bij = random_gradient_steps(bij, _random_objective, jr.fold_in(key, 5))
    x = jr.normal(jr.fold_in(key, 1), (4,))
    y_a, _ = bij.transform_and_log_det(x, jnp.array([1.0, 0.0]))
    y_b, _ = bij.transform_and_log_det(x, jnp.array([0.0, 1.0]))
    assert not jnp.allclose(y_a, y_b, atol=1e-3)


def test_jit_and_grad(key):
    inner = OrthogonalRotation(shape=(4,))
    bij = Conditioner(key, inner=inner, cond_dim=3)
    x = jr.normal(jr.fold_in(key, 1), (4,))
    cond = jr.normal(jr.fold_in(key, 2), (3,))

    @eqx.filter_jit
    def loss(model, x, cond):
        y, log_det = model.transform_and_log_det(x, cond)
        return jnp.sum(y * y) + log_det

    val = loss(bij, x, cond)
    assert jnp.isfinite(val)

    grads = eqx.filter_grad(loss)(bij, x, cond)
    grad_leaves = [
        leaf
        for leaf in jax.tree_util.tree_leaves(grads.modulation)
        if eqx.is_array(leaf)
    ]
    assert grad_leaves
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in grad_leaves)
    assert any(jnp.any(jnp.abs(leaf) > 0) for leaf in grad_leaves)


def test_prebuilt_modulation_is_used(key):
    """A pre-built AffineModulation replaces the default head."""
    d = 4
    modulation = AffineModulation.init(
        d, 3, key=jr.fold_in(key, 9), gamma_activation="softplus", readout_scale=0.1
    )
    inner = OrthogonalRotation(shape=(d,))
    bij = Conditioner(key, inner=inner, cond_dim=3, modulation=modulation)
    assert bij.modulation is modulation
    x = jr.normal(jr.fold_in(key, 1), (d,))
    cond = jr.normal(jr.fold_in(key, 2), (3,))
    y, log_det = bij.transform_and_log_det(x, cond)
    gamma, _log_gamma, beta = modulation.modulation(cond)
    assert jnp.allclose(y, gamma * inner.transform(x) + beta, atol=1e-6)
    assert jnp.allclose(log_det, modulation.log_det(cond), atol=1e-6)


def test_rejects_inner_with_non_none_cond_shape(key):
    inner = AffineCoupling(jr.fold_in(key, 0), shape=(4,), cond_dim=3)
    assert inner.cond_shape == (3,)
    with pytest.raises(ValueError, match="strictly unconditional"):
        Conditioner(key, inner=inner, cond_dim=3)


def test_rejects_modulation_with_wrong_sizes(key):
    inner = OrthogonalRotation(shape=(4,))
    modulation = AffineModulation.init(3, 2, key=key)
    with pytest.raises(ValueError, match="modulation must map 2 inputs to 4"):
        Conditioner(key, inner=inner, cond_dim=2, modulation=modulation)


def test_rejects_identity_scale_map(key):
    inner = OrthogonalRotation(shape=(4,))
    with pytest.raises(ValueError, match="scale_map must be a positive map"):
        Conditioner(key, inner=inner, cond_dim=2, scale_map="identity")


def test_rejects_zero_cond_dim(key):
    inner = OrthogonalRotation(shape=(4,))
    with pytest.raises(ValueError, match="cond_dim must be a positive int"):
        Conditioner(key, inner=inner, cond_dim=0)


def test_rejects_non_1d_inner_shape(key):
    """The current Conditioner contract is 1D-only (matches the rest of the package)."""

    class FakeMultiDim(eqx.Module):
        shape: tuple[int, ...] = (2, 2)
        cond_shape: tuple[int, ...] | None = None

        def transform_and_log_det(self, x, condition=None):
            return x, jnp.zeros(())

        def inverse_and_log_det(self, y, condition=None):
            return y, jnp.zeros(())

    inner = FakeMultiDim()
    with pytest.raises(ValueError, match="1D inner event shapes"):
        Conditioner(key, inner=inner, cond_dim=2)
