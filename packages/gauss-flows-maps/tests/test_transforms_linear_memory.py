"""The linear layers: same numbers as the dense formulas, without a matrix per row."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from flowjax.bijections import Householder
from gauss_flows_maps._src.utils import apply_reflections
from gauss_flows_maps.bijections import (
    GeneralizedDivisiveNormalization,
    HouseholderRotation,
    MatrixExponential,
)
from jax.scipy.linalg import expm


def _gradient_bytes(bijection, batch, condition=None):
    """Bytes XLA plans for the gradient over a batch. Nothing is run."""
    params, static = eqx.partition(bijection, eqx.is_inexact_array)

    def loss(params, batch, condition):
        layer = eqx.combine(params, static)
        in_axes = (0, None if condition is None else 0)
        y, log_det = jax.vmap(layer.transform_and_log_det, in_axes)(batch, condition)
        return jnp.sum(y**2) + jnp.sum(log_det)

    compiled = jax.jit(jax.grad(loss)).lower(params, batch, condition).compile()
    return compiled.memory_analysis().temp_size_in_bytes


def _one_by_one(vectors, x):
    for v in vectors:
        x = Householder(v).transform(x)
    return x


def test_reflections_at_once_equal_one_after_the_other(key):
    with jax.enable_x64(True):
        vectors = 3.0 * jr.normal(key, (5, 7), dtype=float)
        x = jr.normal(jr.fold_in(key, 1), (7,), dtype=float)
        y = apply_reflections(vectors, x)
        assert jnp.allclose(y, _one_by_one(vectors, x), atol=1e-13)
        assert jnp.allclose(apply_reflections(vectors, y, reverse=True), x, atol=1e-13)
        got = jax.grad(lambda v: jnp.sum(jnp.sin(apply_reflections(v, x))))(vectors)
        want = jax.grad(lambda v: jnp.sum(jnp.sin(_one_by_one(v, x))))(vectors)
        assert jnp.allclose(got, want, atol=1e-13)
        assert jnp.array_equal(apply_reflections(vectors[:0], x), x)


def test_reflections_survive_nan_rows_zero_vectors_and_mixed_dtypes(key):
    vectors, x = jr.normal(key, (3, 4)), jnp.ones((2, 4))
    batched = jax.jit(jax.vmap(apply_reflections, (None, 0)))
    y = batched(vectors, x.at[1, 0].set(jnp.nan))
    assert jnp.all(jnp.isfinite(y[0])) and jnp.all(jnp.isnan(y[1]))

    padded = vectors.at[1].set(0.0)
    y = apply_reflections(padded, x[0])
    # float32 round-off of three reflections
    assert jnp.allclose(y, _one_by_one(vectors[::2], x[0]), atol=1e-5)
    gradient = jax.grad(lambda v: jnp.sum(apply_reflections(v, x[0]) ** 3))(padded)
    assert jnp.all(jnp.isfinite(gradient))

    with jax.enable_x64(True):
        mixed = apply_reflections(vectors.astype(jnp.float32), jnp.ones(4, float))
        assert mixed.dtype == jnp.float64


def test_householder_gradient_keeps_no_vector_per_reflection():
    num_rows, dim, num_reflections = 200, 50, 50
    layer = HouseholderRotation(num_reflections, (dim,))
    per_reflection = num_rows * dim * num_reflections * 4  # float32
    assert _gradient_bytes(layer, jnp.ones((num_rows, dim))) < per_reflection / 4


@pytest.mark.parametrize("scale", [0.0, 0.1, 6.0])
def test_matrix_exponential_equals_the_dense_exponential(key, scale):
    """Up to a 1-norm of about 30, so several Taylor steps, with a time per row."""
    with jax.enable_x64(True):
        # shifted to decay, so the entries of the exponential stay of order one
        W = scale * (jr.normal(key, (6, 6), dtype=float) / 2 - jnp.eye(6))
        layer = MatrixExponential(key, (6,), use_bias=False)
        layer = eqx.tree_at(lambda m: m.W, layer, W)
        x = jr.normal(jr.fold_in(key, 1), (4, 6), dtype=float)
        times = jnp.array([0.0, 0.3, 1.0, -0.2])

        def ours(W):
            exponential = eqx.tree_at(lambda m: m.W, layer, W)
            return jax.vmap(exponential.transform)(x, times[:, None])

        def dense(W):
            return jax.vmap(lambda x, t: expm(t * W) @ x)(x, times)

        size = jnp.max(jnp.abs(dense(W)))
        assert jnp.max(jnp.abs(ours(W) - dense(W))) < 1e-11 * size
        got, want = (
            jax.grad(lambda W, f=f: jnp.sum(f(W) ** 2))(W) for f in (ours, dense)
        )
        assert jnp.max(jnp.abs(got - want)) < 1e-10 * jnp.max(jnp.abs(want))
        jacobian = jax.jacfwd(layer.transform)(x[1], times[1:2])
        assert jnp.allclose(jacobian, expm(times[1] * W), atol=1e-11 * size)


def test_matrix_exponential_forms_no_matrix_per_row(key):
    num_rows, dim = 50, 400
    layer = MatrixExponential(key, (dim,))
    bytes_ = _gradient_bytes(
        layer, jnp.ones((num_rows, dim)), jnp.linspace(0.0, 1.0, num_rows)[:, None]
    )
    assert bytes_ < num_rows * dim**2 * 4 / 2  # float32


@pytest.mark.parametrize("direction", ["transform_and_log_det", "inverse_and_log_det"])
def test_gdn_in_batches_equals_all_at_once(key, direction):
    # batches of 5 do not divide the 12 positions
    layers = [
        GeneralizedDivisiveNormalization((3, 4, 3), batch_size=b) for b in (None, 5)
    ]
    x = 0.5 * jr.normal(key, (3, 4, 3))

    def value(layer, x):
        y, log_det = getattr(layer, direction)(x)
        return jnp.sum(jnp.sin(y)) + log_det

    (whole, grad_whole), (parts, grad_parts) = (
        eqx.filter_value_and_grad(value)(layer, x) for layer in layers
    )
    # float32, one solve per position
    assert jnp.allclose(whole, parts, rtol=1e-5)
    leaves = zip(jax.tree.leaves(grad_whole), jax.tree.leaves(grad_parts), strict=True)
    for a, b in leaves:
        assert jnp.allclose(a, b, rtol=1e-4, atol=1e-6)


def test_gdn_batch_size_bounds_the_memory():
    x = jnp.ones((1, 16, 16, 32))
    whole, parts = (
        _gradient_bytes(GeneralizedDivisiveNormalization(x.shape[1:], batch_size=b), x)
        for b in (None, 16)
    )
    assert parts < whole / 4
    with pytest.raises(ValueError, match="batch_size"):
        GeneralizedDivisiveNormalization((3,), batch_size=0)
