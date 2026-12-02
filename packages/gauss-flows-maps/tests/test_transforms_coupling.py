"""Tests for coupling transforms."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
import paramax
import pytest
from flowjax.bijections import Chain, Coupling
from gauss_flows_maps._src.transforms.bijections.coupling.deepsigmoid import (
    _DeepSigmoidTransformer,
)
from gauss_flows_maps.bijections import (
    ActNorm1D,
    AffineCoupling,
    BatchNorm,
    DeepSigmoidCoupling,
    GINCoupling,
    RQSplineCoupling,
)
from gauss_flows_maps.conditioning import zero_readout
from paramax.utils import inv_softplus


def test_act_norm_1d_forward_inverse(key):
    shape = (4,)
    act_norm = ActNorm1D(shape)
    x = jr.normal(key, shape)
    y, log_det = act_norm.transform_and_log_det(x)
    x_rec, log_det_inv = act_norm.inverse_and_log_det(y)
    assert jnp.allclose(x, x_rec, atol=1e-5)
    assert jnp.allclose(log_det + log_det_inv, 0.0, atol=1e-5)


def test_act_norm_1d_shape(key):
    shape = (4,)
    act_norm = ActNorm1D(shape)
    x = jr.normal(key, shape)
    y, log_det = act_norm.transform_and_log_det(x)
    assert y.shape == shape
    assert log_det.shape == ()


def test_affine_coupling_forward_inverse(key):
    shape = (4,)
    coupling = AffineCoupling(key, shape, nn_width=16, nn_depth=1)
    x = jr.normal(key, shape)
    y, log_det_f = coupling.transform_and_log_det(x)
    x_rec, log_det_i = coupling.inverse_and_log_det(y)
    assert jnp.allclose(x, x_rec, atol=1e-5)
    assert jnp.allclose(log_det_f + log_det_i, 0.0, atol=1e-5)


def test_affine_coupling_shape(key):
    shape = (4,)
    coupling = AffineCoupling(key, shape, nn_width=16, nn_depth=1)
    x = jr.normal(key, shape)
    y, log_det = coupling.transform_and_log_det(x)
    assert y.shape == shape
    assert log_det.shape == ()


def test_rqspline_coupling_forward_inverse(key):
    shape = (4,)
    coupling = RQSplineCoupling(key, shape, n_bins=4, nn_width=16, nn_depth=1)
    x = jr.normal(key, shape)
    y, log_det_f = coupling.transform_and_log_det(x)
    x_rec, log_det_i = coupling.inverse_and_log_det(y)
    assert jnp.allclose(x, x_rec, atol=1e-4)
    assert jnp.allclose(log_det_f + log_det_i, 0.0, atol=1e-4)


def test_deep_sigmoid_coupling_forward_inverse(key):
    shape = (4,)
    coupling = DeepSigmoidCoupling(key, shape, nn_width=16, nn_depth=1)
    x = jr.normal(key, shape)
    y, log_det_f = coupling.transform_and_log_det(x)
    x_rec, log_det_i = coupling.inverse_and_log_det(y)
    assert jnp.allclose(x, x_rec, atol=1e-6)
    assert jnp.allclose(log_det_f + log_det_i, 0.0, atol=1e-6)


def test_deep_sigmoid_coupling_logdet_matches_jacobian(key):
    shape = (4,)
    coupling = DeepSigmoidCoupling(key, shape, n_components=4, nn_width=32, nn_depth=2)
    x = jr.normal(key, shape)

    def _forward(inp):
        y, _ = coupling.transform_and_log_det(inp)
        return y

    _, log_det = coupling.transform_and_log_det(x)
    jac = jax.jacobian(_forward)(x)
    _, logabsdet = jnp.linalg.slogdet(jac)
    assert jnp.allclose(log_det, logabsdet, atol=1e-5)


def _old_positive(t):
    """The positive constraint the transformer built by hand: softplus(t) + 1e-4."""
    return jnn.softplus(t) + 1e-4


def _old_transformer(n_components):
    """The transformer with its three leaves built as they were before the maps."""
    new = _DeepSigmoidTransformer(n_components)
    raw = jnp.asarray(inv_softplus(1.0 - 1e-4))
    return eqx.tree_at(
        lambda t: (t.base_scale, t.amplitudes, t.slopes),
        new,
        (
            paramax.Parameterize(_old_positive, raw),
            paramax.Parameterize(_old_positive, jnp.full((n_components,), raw)),
            paramax.Parameterize(_old_positive, jnp.full((n_components,), raw)),
        ),
    )


def test_deep_sigmoid_transformer_starts_at_its_old_values(key):
    """R-G3 consumers: the initial leaves, forward map and log-det are unchanged."""
    new = _DeepSigmoidTransformer(5)
    old = _old_transformer(5)
    for name in ("base_scale", "amplitudes", "slopes"):
        assert jnp.allclose(
            getattr(paramax.unwrap(new), name),
            getattr(paramax.unwrap(old), name),
            atol=1e-7,
            rtol=0.0,
        )
        # the raw leaf the conditioner's output is added to
        assert jnp.allclose(
            getattr(new, name).args[0], getattr(old, name).args[0], atol=1e-6
        )
    new = eqx.tree_at(lambda t: t.shifts, new, jr.normal(key, (5,)))
    old = eqx.tree_at(lambda t: t.shifts, old, new.shifts)
    for x in jnp.linspace(-3.0, 3.0, 7):
        y_new, ld_new = new.transform_and_log_det(x)
        y_old, ld_old = old.transform_and_log_det(x)
        assert jnp.allclose(y_new, y_old, atol=1e-7, rtol=0.0)
        assert jnp.allclose(ld_new, ld_old, atol=1e-7, rtol=0.0)
        x_new, _ = new.inverse_and_log_det(y_new)
        assert jnp.allclose(x_new, x, atol=1e-5)


def test_deep_sigmoid_coupling_starts_at_its_old_map(key):
    """The same coupling built on the old transformer gives the same y and log-det."""
    shape = (4,)
    coupling = DeepSigmoidCoupling(key, shape, n_components=4, nn_width=16, nn_depth=1)
    old = Coupling(
        key,
        transformer=_old_transformer(4),
        untransformed_dim=2,
        dim=4,
        nn_width=16,
        nn_depth=1,
    )
    # the coupling zeroes its conditioner's readout, so the reference does too
    old = eqx.tree_at(lambda c: c.conditioner, old, zero_readout(old.conditioner))
    for k in range(4):
        x = jr.normal(jr.fold_in(key, k), shape)
        y_new, ld_new = coupling.transform_and_log_det(x)
        y_old, ld_old = old.transform_and_log_det(x)
        assert jnp.allclose(y_new, y_old, atol=1e-7, rtol=0.0)
        assert jnp.allclose(ld_new, ld_old, atol=1e-7, rtol=0.0)


def test_deep_sigmoid_leaves_are_reparametrisation_leaves():
    transformer = _DeepSigmoidTransformer(3)
    assert transformer.base_scale.args[0].shape == ()
    assert transformer.amplitudes.args[0].shape == (3,)
    assert transformer.slopes.args[0].shape == (3,)
    # a >= 1e-4 whatever the raw value
    pushed = eqx.tree_at(lambda t: t.slopes.args[0], transformer, jnp.full((3,), -50.0))
    assert jnp.all(paramax.unwrap(pushed).slopes >= 1e-4)


class _ConstantConditioner(eqx.Module):
    params: jnp.ndarray

    def __call__(self, _x):
        return self.params


def test_gin_coupling_forward_inverse(key):
    shape = (4,)
    coupling = GINCoupling(key, shape, nn_width=16, nn_depth=1)
    x = jr.normal(key, shape)
    y, log_det_f = coupling.transform_and_log_det(x)
    x_rec, log_det_i = coupling.inverse_and_log_det(y)
    assert jnp.allclose(x, x_rec, atol=1e-5)
    assert jnp.array_equal(log_det_f, jnp.array(0.0, dtype=log_det_f.dtype))
    assert jnp.array_equal(log_det_i, jnp.array(0.0, dtype=log_det_i.dtype))


def test_gin_coupling_log_det_is_exact_zero(key):
    shape = (6,)
    coupling = GINCoupling(key, shape, nn_width=16, nn_depth=1)
    x = jr.normal(key, (8, *shape))
    _, log_det = jax.vmap(coupling.transform_and_log_det)(x)
    assert jnp.array_equal(log_det, jnp.zeros((8,), dtype=log_det.dtype))


def test_gin_coupling_stack_preserves_zero_log_det(key):
    shape = (4,)
    layers = [
        GINCoupling(jr.fold_in(key, i), shape, nn_width=16, nn_depth=1)
        for i in range(4)
    ]
    chain = Chain(layers)
    x = jr.normal(jr.fold_in(key, 10), shape)
    y, log_det = chain.transform_and_log_det(x)
    x_rec, log_det_inv = chain.inverse_and_log_det(y)
    assert jnp.allclose(x, x_rec, atol=1e-5)
    assert jnp.array_equal(log_det, jnp.array(0.0, dtype=log_det.dtype))
    assert jnp.array_equal(log_det_inv, jnp.array(0.0, dtype=log_det_inv.dtype))


def test_gin_coupling_centers_log_scales(key):
    shape = (3,)
    coupling = GINCoupling(key, shape, nn_width=8, nn_depth=1)
    params = jnp.array([1.0, -2.0, 2.0, -1.0])
    # A zero readout with bias (β, r) gives β = (1, -2) and log gamma = r = (2, -1)
    # for every input under the default exp scale map
    generator = zero_readout(coupling.modulation.generator, bias=params)
    coupling = eqx.tree_at(lambda c: c.modulation.generator, coupling, generator)

    x = jnp.array([0.5, 2.0, -3.0])
    y, log_det = coupling.transform_and_log_det(x)

    expected_log_scale = jnp.array([2.0, -1.0]) - jnp.mean(jnp.array([2.0, -1.0]))
    expected_active = x[1:] * jnp.exp(expected_log_scale) + jnp.array([1.0, -2.0])
    expected_y = jnp.concatenate((x[:1], expected_active))

    assert jnp.allclose(y, expected_y)
    assert jnp.array_equal(log_det, jnp.array(0.0, dtype=log_det.dtype))


def test_gin_coupling_log_det_matches_jacobian(key):
    shape = (8,)
    coupling = GINCoupling(key, shape, nn_width=16, nn_depth=2)
    x = jr.normal(jr.fold_in(key, 1), shape)

    def fwd(inp):
        return coupling.transform_and_log_det(inp)[0]

    jac = jax.jacrev(fwd)(x)
    _, logabsdet = jnp.linalg.slogdet(jac)
    assert jnp.allclose(logabsdet, 0.0, atol=1e-6)


def test_gin_coupling_jit_and_grad(key):
    coupling = GINCoupling(key, shape=(6,), nn_width=16, nn_depth=1)
    x = jr.normal(jr.fold_in(key, 1), (6,))

    eager_y, eager_log_det = coupling.transform_and_log_det(x)
    jit_y, jit_log_det = eqx.filter_jit(coupling.transform_and_log_det)(x)
    assert jnp.allclose(jit_y, eager_y, atol=1e-6)
    assert jnp.array_equal(jit_log_det, eager_log_det)

    def loss_fn(model):
        y, _ = model.transform_and_log_det(x)
        return jnp.sum(y**2)

    grads = eqx.filter_grad(loss_fn)(coupling)
    nn_leaves = [
        leaf
        for leaf in jax.tree_util.tree_leaves(grads.modulation)
        if eqx.is_array(leaf)
    ]
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in nn_leaves)
    assert any(jnp.any(jnp.abs(leaf) > 0) for leaf in nn_leaves)


def test_gin_coupling_rejects_small_shape():
    with pytest.raises(ValueError, match="shape\\[0\\] >= 3"):
        GINCoupling(jr.key(0), shape=(2,))
    with pytest.raises(ValueError, match="1D inputs"):
        GINCoupling(jr.key(0), shape=(4, 4))


def test_gin_coupling_log_det_promotes_with_output_dtype(key):
    # If the caller passes an integer input the MLP promotes the active half
    # to float; log_det should follow the *output* dtype, not the input dtype,
    # otherwise it lands as an integer zero that breaks downstream sums.
    coupling = GINCoupling(key, shape=(4,), nn_width=8, nn_depth=1)
    x_int = jnp.zeros((4,), dtype=jnp.int32)
    y, log_det_f = coupling.transform_and_log_det(x_int)
    assert jnp.issubdtype(y.dtype, jnp.floating)
    assert log_det_f.dtype == y.dtype

    y_int = jnp.zeros((4,), dtype=jnp.int32)
    x_rec, log_det_i = coupling.inverse_and_log_det(y_int)
    assert jnp.issubdtype(x_rec.dtype, jnp.floating)
    assert log_det_i.dtype == x_rec.dtype


def test_deep_sigmoid_coupling_has_curvature(key):
    shape = (2,)
    deep = DeepSigmoidCoupling(key, shape, n_components=3, nn_width=8, nn_depth=1)
    affine = AffineCoupling(key, shape, nn_width=8, nn_depth=1)

    deep_params = deep._coupling.conditioner(jnp.zeros((shape[0] // 2,)))
    affine_params = affine._coupling.conditioner(jnp.zeros((shape[0] // 2,)))

    deep_conditioner = _ConstantConditioner(jnp.linspace(-1.0, 1.0, deep_params.size))
    affine_conditioner = _ConstantConditioner(
        jnp.linspace(-0.5, 0.5, affine_params.size)
    )

    deep = eqx.tree_at(lambda c: c._coupling.conditioner, deep, deep_conditioner)
    affine = eqx.tree_at(lambda c: c._coupling.conditioner, affine, affine_conditioner)

    def _transformed_value(coupling, x_scalar):
        y, _ = coupling.transform_and_log_det(jnp.array([0.0, x_scalar]))
        return y[1]

    deep_curvature = jax.grad(jax.grad(lambda x: _transformed_value(deep, x)))(0.0)
    affine_curvature = jax.grad(jax.grad(lambda x: _transformed_value(affine, x)))(0.0)

    assert jnp.abs(deep_curvature) > 1e-3
    assert jnp.allclose(affine_curvature, 0.0, atol=1e-6)


def test_batch_norm_requires_stats_source(key):
    """Calling transform/inverse on a bare BatchNorm raises a clear error."""
    shape = (4,)
    bn = BatchNorm(shape)
    x = jr.normal(key, shape)
    with pytest.raises(RuntimeError, match="BatchNorm needs a statistics source"):
        bn.transform_and_log_det(x)
    with pytest.raises(RuntimeError, match="BatchNorm needs a statistics source"):
        bn.inverse_and_log_det(x)


def test_batch_norm_single_event_scalar_log_det(key):
    """Single-event call returns a scalar log_det (flowjax convention)."""
    shape = (4,)
    batch = jr.normal(key, (16, *shape))
    bn = BatchNorm(shape).with_batch_stats_from_data(batch)
    x = batch[0]
    y, log_det = bn.transform_and_log_det(x)
    assert y.shape == shape
    assert log_det.shape == ()


def test_batch_norm_training_uses_batch_stats(key):
    """With batch stats set, vmap over the batch gives expected normalisation."""
    shape = (4,)
    batch = jr.normal(key, (16, *shape))
    bn = BatchNorm(shape, eps=1e-4).with_batch_stats_from_data(batch)
    y, log_det = jax.vmap(bn.transform_and_log_det)(batch)
    batch_mean = jnp.mean(batch, axis=0)
    batch_var = jnp.var(batch, axis=0)
    scale = jnp.exp(bn.log_gamma) / jnp.sqrt(batch_var + bn.eps)
    expected_y = (batch - batch_mean) * scale + bn.beta
    expected_log_det = jnp.sum(bn.log_gamma - 0.5 * jnp.log(batch_var + bn.eps))
    assert jnp.allclose(y, expected_y, atol=1e-5)
    assert jnp.allclose(log_det, jnp.broadcast_to(expected_log_det, (16,)), atol=1e-5)


def test_batch_norm_eval_roundtrip_with_running_stats(key):
    """With running avg enabled, forward∘inverse is exact and log_det matches."""
    shape = (3,)
    batch = jr.normal(key, (8, *shape))
    bn = (
        BatchNorm(shape)
        .update_running_stats_from_batch(batch)
        .with_running_average(True)
    )
    y, log_det = jax.vmap(bn.transform_and_log_det)(batch)
    x_rec, log_det_inv = jax.vmap(bn.inverse_and_log_det)(y)
    expected_log_det = jnp.sum(bn.log_gamma - 0.5 * jnp.log(bn.running_var + bn.eps))
    assert jnp.allclose(batch, x_rec, atol=1e-5)
    assert jnp.allclose(log_det, jnp.broadcast_to(expected_log_det, (8,)), atol=1e-5)
    assert jnp.allclose(log_det + log_det_inv, 0.0, atol=1e-5)


def test_batch_norm_running_stats_update():
    """EMA update formula matches (1 - momentum) * old + momentum * batch."""
    shape = (2,)
    bn = BatchNorm(shape, momentum=0.5)
    batch_mean = jnp.array([1.0, -1.0])
    batch_var = jnp.array([2.0, 3.0])
    updated = bn.update_running_stats(batch_mean, batch_var)
    assert jnp.allclose(updated.running_mean, jnp.array([0.5, -0.5]))
    assert jnp.allclose(updated.running_var, jnp.array([1.5, 2.0]))
    # Original is unchanged (immutable update).
    assert jnp.allclose(bn.running_mean, jnp.zeros_like(bn.running_mean))
    assert jnp.allclose(bn.running_var, jnp.ones_like(bn.running_var))


def test_batch_norm_deep_stack_with_act_norm(key):
    """BatchNorm composes with ActNorm1D in a 10-layer Chain (eval mode)."""
    shape = (3,)
    stats_batch = jr.normal(key, (32, *shape))
    layers = []
    for _ in range(10):
        layers.append(ActNorm1D(shape))
        bn = BatchNorm(shape).update_running_stats_from_batch(stats_batch)
        bn = bn.with_running_average(True)
        layers.append(bn)
    chain = Chain(layers)
    x = jr.normal(jr.fold_in(key, 1), (32, *shape))
    y, log_det = jax.vmap(chain.transform_and_log_det)(x)
    x_rec, log_det_inv = jax.vmap(chain.inverse_and_log_det)(y)
    assert jnp.all(jnp.isfinite(y))
    assert jnp.allclose(x, x_rec, atol=1e-5)
    assert jnp.allclose(log_det + log_det_inv, 0.0, atol=1e-5)


def test_batch_norm_stats_sources_are_mutually_exclusive(key):
    """Toggling one stats source atomically clears the other."""
    shape = (3,)
    batch = jr.normal(key, (8, *shape))
    bn = BatchNorm(shape).update_running_stats_from_batch(batch)

    # Start in eval mode, then switch to batch-stats mode.
    bn_eval = bn.with_running_average(True)
    assert bn_eval.use_running_average and not bn_eval.use_batch_stats
    bn_train = bn_eval.with_batch_stats_from_data(batch)
    assert bn_train.use_batch_stats and not bn_train.use_running_average

    # And back the other direction.
    bn_eval2 = bn_train.with_running_average(True)
    assert bn_eval2.use_running_average and not bn_eval2.use_batch_stats


def test_batch_norm_pytree_structure_is_stable():
    """with_batch_stats_from_data must not change the pytree structure."""
    shape = (3,)
    bn_default = BatchNorm(shape)
    bn_with_stats = bn_default.with_batch_stats_from_data(jnp.zeros((8, *shape)))
    # Same tree structure → same treedef → jit caches are shared.
    _, def_a = jax.tree_util.tree_flatten(bn_default)
    _, def_b = jax.tree_util.tree_flatten(bn_with_stats)
    assert def_a == def_b
