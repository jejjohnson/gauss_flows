"""Tests for ConditionalDiagGaussian."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.stats as jstats
import pytest
from flowjax.distributions import StandardNormal
from gauss_flows_maps.conditioning import AffineModulation, zero_readout
from gauss_flows_models.distributions import ConditionalDiagGaussian


def test_shape_contracts(key):
    base = ConditionalDiagGaussian(key, event_shape=(3,), cond_dim=2)
    cond = jnp.array([0.5, -0.5])
    assert base.shape == (3,)
    assert base.cond_shape == (2,)

    x = base.sample(jr.fold_in(key, 1), condition=cond)
    assert x.shape == (3,)

    log_p = base.log_prob(x, condition=cond)
    assert log_p.shape == ()
    assert jnp.isfinite(log_p)


def test_sample_shape_with_leading_dims(key):
    base = ConditionalDiagGaussian(key, event_shape=(4,), cond_dim=2)
    cond = jnp.array([1.0, -1.0])
    samples = base.sample(jr.fold_in(key, 1), sample_shape=(7,), condition=cond)
    assert samples.shape == (7, 4)


def _constant_modulation(key, loc, log_scale, cond_dim):
    """An exp-map modulation that returns β = loc and log γ = log_scale for any c."""
    modulation = AffineModulation.init(
        loc.shape[0], cond_dim, key=key, gamma_activation="exp"
    )
    bias = jnp.concatenate([loc, log_scale])
    generator = zero_readout(modulation.generator, bias=bias)
    return eqx.tree_at(lambda m: m.generator, modulation, generator)


def test_log_prob_matches_diag_normal_with_fixed_params(key):
    """Check log-prob against jax.scipy.stats.norm with a hand-set modulation."""
    d = 3
    fixed_loc = jnp.array([0.5, -0.25, 1.0])
    fixed_log_scale = jnp.array([0.0, jnp.log(2.0), jnp.log(0.5)])
    base = ConditionalDiagGaussian(
        key,
        event_shape=(d,),
        cond_dim=2,
        modulation=_constant_modulation(key, fixed_loc, fixed_log_scale, 2),
    )

    x = jr.normal(jr.fold_in(key, 1), (d,))
    cond = jnp.zeros(2)
    expected = jnp.sum(jstats.norm.logpdf(x, fixed_loc, jnp.exp(fixed_log_scale)))
    assert jnp.allclose(base.log_prob(x, condition=cond), expected, atol=1e-5)


def test_sample_uses_beta_as_loc_and_gamma_as_scale(key):
    """A draw is β + γ ⊙ ε: location ones and unit scale give mean 1, variance 1."""
    d = 4
    base = ConditionalDiagGaussian(
        key,
        event_shape=(d,),
        cond_dim=1,
        modulation=_constant_modulation(key, jnp.ones(d), jnp.zeros(d), 1),
    )
    cond = jnp.zeros(1)
    sample = base.sample(jr.fold_in(key, 1), condition=cond)
    big_sample = base.sample(jr.fold_in(key, 2), sample_shape=(2000,), condition=cond)
    # 8000 draws: the standard error of the mean is 1/√8000 ≈ 0.011, of the
    # variance √(2/8000) ≈ 0.016, so 0.1 and 0.15 are beyond 6 standard errors
    assert jnp.allclose(jnp.mean(big_sample), 1.0, atol=0.1)
    assert jnp.allclose(jnp.var(big_sample), 1.0, atol=0.15)
    assert sample.shape == (d,)


@pytest.mark.parametrize(
    "scale_map", ["exp", "softplus", "one_plus_tanh"], ids=lambda m: m
)
def test_log_prob_is_standard_normal_at_init(key, scale_map):
    """B-G1: at init log p(x | c) is the standard normal's for 64 conditions."""
    base = ConditionalDiagGaussian(
        key, event_shape=(5,), cond_dim=3, scale_map=scale_map
    )
    xs = jr.normal(jr.fold_in(key, 1), (64, 5))
    # c ~ N(0, 4I)
    conds = 2.0 * jr.normal(jr.fold_in(key, 2), (64, 3))
    log_ps = base.log_prob(xs, condition=conds)
    expected = StandardNormal((5,)).log_prob(xs)
    assert jnp.allclose(log_ps, expected, atol=1e-6)


def test_jit_and_grad(key):
    base = ConditionalDiagGaussian(key, event_shape=(3,), cond_dim=2)
    cond = jnp.array([0.5, -0.5])
    x = base.sample(jr.fold_in(key, 1), condition=cond)

    eager = base.log_prob(x, condition=cond)
    jit_lp = eqx.filter_jit(base.log_prob)(x, condition=cond)
    assert jnp.allclose(eager, jit_lp, atol=1e-6)

    def loss_fn(model):
        x_local = jr.normal(jr.fold_in(key, 7), (3,))
        return jnp.sum(model.log_prob(x_local, condition=cond) ** 2)

    grads = eqx.filter_grad(loss_fn)(base)
    grad_leaves = [
        leaf
        for leaf in jax.tree_util.tree_leaves(grads.modulation)
        if eqx.is_array(leaf)
    ]
    assert grad_leaves
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in grad_leaves)
    assert any(jnp.any(jnp.abs(leaf) > 0) for leaf in grad_leaves)


def test_vmap_over_conditions(key):
    base = ConditionalDiagGaussian(key, event_shape=(3,), cond_dim=2)
    conds = jr.normal(jr.fold_in(key, 1), (5, 2))
    xs = jr.normal(jr.fold_in(key, 2), (5, 3))
    log_ps = jax.vmap(base.log_prob, in_axes=(0, 0))(xs, conds)
    assert log_ps.shape == (5,)
    assert jnp.all(jnp.isfinite(log_ps))


def test_rejects_non_1d_event_shape(key):
    with pytest.raises(ValueError, match="1D event shapes"):
        ConditionalDiagGaussian(key, event_shape=(2, 2), cond_dim=2)


def test_rejects_zero_event_dim(key):
    with pytest.raises(ValueError, match="positive dimension"):
        ConditionalDiagGaussian(key, event_shape=(0,), cond_dim=2)


def test_rejects_zero_cond_dim(key):
    with pytest.raises(ValueError, match="cond_dim must be a positive int"):
        ConditionalDiagGaussian(key, event_shape=(3,), cond_dim=0)


def test_rejects_modulation_with_wrong_sizes(key):
    """A pre-built modulation whose sizes differ from (D, K) must raise at init."""
    modulation = AffineModulation.init(2, 2, key=key)
    with pytest.raises(ValueError, match="modulation must map 2 inputs to 3"):
        ConditionalDiagGaussian(
            key, event_shape=(3,), cond_dim=2, modulation=modulation
        )


def test_rejects_identity_scale_map(key):
    with pytest.raises(ValueError, match="scale_map must be a positive map"):
        ConditionalDiagGaussian(key, event_shape=(3,), cond_dim=2, scale_map="identity")
