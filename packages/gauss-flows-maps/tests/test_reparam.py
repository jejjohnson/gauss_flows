"""Tests for `gauss_flows_maps.reparam`, constrained parameters written as x = g(u).

The elementwise maps invert their forward to the precision x carries, their
log-value and log-derivative match log g and log ∂g/∂u by autodiff in float64
and stay finite far into the tails in float32; `parameter()` reproduces
sesmax-core's `positive` and `interval` (values and errors) and gives equal
pytree structures for equal maps; the structured maps give valid factors and
weights with log-dets equal to log |det| of the autodiff Jacobian.
"""

# ruff: noqa: RUF003

from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest
from gauss_flows_maps.reparam import (
    CholeskyFactor,
    Composed,
    Reparametrised,
    Simplex,
)


@contextlib.contextmanager
def x64_enabled():
    """Enable float64 for the duration of a test, then restore (no global leak)."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


ELEMENTWISE = {
    "exp": Reparametrised("exp"),
    "exp-lower": Reparametrised("exp", lower=1.0),
    "softplus": Reparametrised("softplus"),
    "softplus-lower": Reparametrised("softplus", lower=1.0),
    "sigmoid-unit": Reparametrised("sigmoid", lower=0.0, upper=1.0),
    "sigmoid-signed": Reparametrised("sigmoid", lower=-2.0, upper=3.0),
    "sigmoid-positive": Reparametrised("sigmoid", lower=0.5, upper=2.0),
    "composed": Composed(
        outer=Reparametrised("exp"),
        inner=Reparametrised("sigmoid", lower=-3.0, upper=3.0),
    ),
}
UNBOUNDED = ("exp", "softplus")


def _bounds(reparam) -> list[float]:
    maps = (
        [reparam.outer, reparam.inner] if isinstance(reparam, Composed) else [reparam]
    )
    return [abs(b) for m in maps for b in (m.lower, m.upper) if b is not None]


def _grad(reparam, u):
    return jax.vmap(jax.grad(reparam.forward))(u)


# --- elementwise maps -------------------------------------------------------


@pytest.mark.parametrize("name", UNBOUNDED)
def test_unbounded_round_trip_where_the_slope_is_not_tiny(name) -> None:
    reparam = ELEMENTWISE[name]
    with x64_enabled():
        u = jnp.linspace(-30.0, 30.0, 601)
        keep = reparam.derivative(u) > 1e-8
        back = reparam.inverse(reparam.forward(u))
        np.testing.assert_allclose(back[keep], u[keep], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", list(ELEMENTWISE))
def test_round_trip_to_the_precision_x_carries(name) -> None:
    """|û − u| ≤ 1e-12 max(1, |u|) + 16 ε s / g′(u), with s = max(|x|, |a|, |b|).

    x is stored with an absolute error ε s, which g⁻¹ turns into ε s / g′(u)
    in u. A bounded map's x sits near its bound where g′ is small, so a
    relative 1e-12 holds only where g′(u) ≥ 10⁻³ s; the bound above holds
    wherever g′(u) > 10⁻⁸.
    """
    reparam = ELEMENTWISE[name]
    with x64_enabled():
        u = jnp.linspace(-30.0, 30.0, 6001)
        x = reparam.forward(u)
        slope = reparam.derivative(u)
        scale = jnp.maximum(jnp.abs(x), max(_bounds(reparam), default=0.0))
        error = jnp.abs(reparam.inverse(x) - u)
        relative = 1e-12 * jnp.maximum(1.0, jnp.abs(u))
        storage = 16.0 * jnp.finfo(u.dtype).eps * scale / slope
        keep = slope > 1e-8
        assert bool(jnp.all(error[keep] <= relative[keep] + storage[keep]))
        well_conditioned = slope >= 1e-3 * scale
        assert int(well_conditioned.sum()) > 100
        assert bool(jnp.all(error[well_conditioned] <= relative[well_conditioned]))


@pytest.mark.parametrize("name", list(ELEMENTWISE))
def test_log_value_is_log_forward(name) -> None:
    reparam = ELEMENTWISE[name]
    with x64_enabled():
        u = jnp.linspace(-30.0, 30.0, 601)
        x = reparam.forward(u)
        positive = x > 0.0
        np.testing.assert_allclose(
            reparam.log_value(u)[positive], jnp.log(x[positive]), rtol=0, atol=1e-10
        )


@pytest.mark.parametrize("name", list(ELEMENTWISE))
def test_log_derivative_is_log_of_the_autodiff_slope(name) -> None:
    reparam = ELEMENTWISE[name]
    with x64_enabled():
        u = jnp.linspace(-30.0, 30.0, 601)
        slope = _grad(reparam, u)
        np.testing.assert_allclose(
            reparam.log_derivative(u), jnp.log(slope), rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(reparam.derivative(u), slope, rtol=1e-12)
        np.testing.assert_allclose(
            reparam.log_det_jacobian(u), jnp.sum(jnp.log(slope)), rtol=1e-12
        )


@pytest.mark.parametrize("name", list(ELEMENTWISE))
def test_logs_are_finite_far_into_the_tails_in_float32(name) -> None:
    reparam = ELEMENTWISE[name]
    u = jnp.array([-100.0, 100.0], dtype=jnp.float32)
    # log g(u) exists where g(u) > 0, which for (−2, 3) excludes u = −100
    u_positive = u[1:] if name == "sigmoid-signed" else u
    assert bool(jnp.all(jnp.isfinite(reparam.log_value(u_positive))))
    log_value_slope = jax.vmap(jax.grad(reparam.log_value))(u_positive)
    assert bool(jnp.all(jnp.isfinite(log_value_slope)))
    assert bool(jnp.all(jnp.isfinite(reparam.log_derivative(u))))
    assert bool(jnp.isfinite(reparam.log_det_jacobian(u)))
    log_derivative_slope = jax.vmap(jax.grad(reparam.log_derivative))(u)
    assert bool(jnp.all(jnp.isfinite(log_derivative_slope)))


@pytest.mark.parametrize("name", [name for name in ELEMENTWISE if name != "composed"])
def test_forward_respects_the_bounds(name) -> None:
    reparam = ELEMENTWISE[name]
    x = reparam.forward(jnp.linspace(-30.0, 30.0, 61))
    assert bool(jnp.all(x >= (reparam.lower or 0.0)))
    if reparam.upper is not None:
        assert bool(jnp.all(x <= reparam.upper))


def test_composed_is_the_bounded_log_scale() -> None:
    """exp(−3 + 6σ(u)) = exp(3 tanh(u/2)), and 1 + tanh u = 2σ(2u)."""
    u = jnp.linspace(-5.0, 5.0, 21)
    scale = ELEMENTWISE["composed"].forward(u)
    np.testing.assert_allclose(scale, jnp.exp(3.0 * jnp.tanh(u / 2.0)), rtol=1e-5)
    one_plus_tanh = Reparametrised("sigmoid", lower=0.0, upper=2.0).forward(2.0 * u)
    np.testing.assert_allclose(one_plus_tanh, 1.0 + jnp.tanh(u), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"transform": "tanh"}, "'transform' must be one of"),
        ({"transform": "exp", "upper": 1.0}, "'upper' must be None"),
        ({"transform": "sigmoid", "lower": 0.0}, "'lower' and 'upper' must both"),
        ({"transform": "sigmoid", "lower": 1.0, "upper": 0.0}, "lower < upper"),
        ({"transform": "softplus", "lower": float("-inf")}, "'lower' must be finite"),
    ],
)
def test_settings_are_validated(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        Reparametrised(**kwargs)


# --- parameter() against sesmax-core --------------------------------------------
# sesmax-core's `positive` and `interval` (sesmax origin/main dd02c60,
# packages/sesmax-core/src/sesmax_core/_src/types.py), copied without their
# validation: gauss_flows cannot import sesmax, which sits above it.


def _sesmax_positive(value):
    array = jnp.asarray(value)
    raw = array + jnp.log(-jnp.expm1(-array))
    return paramax.Parameterize(jax.nn.softplus, raw)


def _sesmax_interval(value, lower, upper):
    array = jnp.asarray(value)
    scaled = (array - lower) / (upper - lower)
    raw = jnp.log(scaled) - jnp.log1p(-scaled)
    return paramax.Parameterize(
        lambda r: lower + (upper - lower) * jax.nn.sigmoid(r), raw
    )


POSITIVE_VALUES = [100.0, [1e-8, 1.0, 1e4], 1e5, 1e-4]
INTERVAL_VALUES = [(0.25, 0.0, 1.0), (4.0, 2.0, 6.0), (0.5, 0.0, 1.0)]


@pytest.mark.parametrize("value", POSITIVE_VALUES)
def test_parameter_matches_positive(value) -> None:
    leaf = Reparametrised("softplus").parameter(value)
    np.testing.assert_array_equal(
        paramax.unwrap(leaf), paramax.unwrap(_sesmax_positive(value))
    )
    np.testing.assert_allclose(paramax.unwrap(leaf), value, rtol=1e-4)


@pytest.mark.parametrize(("value", "lower", "upper"), INTERVAL_VALUES)
def test_parameter_matches_interval(value, lower, upper) -> None:
    leaf = Reparametrised("sigmoid", lower=lower, upper=upper).parameter(value)
    expected = _sesmax_interval(value, lower, upper)
    np.testing.assert_array_equal(paramax.unwrap(leaf), paramax.unwrap(expected))


@pytest.mark.parametrize("name", list(ELEMENTWISE))
def test_parameter_unwraps_to_the_value_in_float64(name) -> None:
    reparam = ELEMENTWISE[name]
    with x64_enabled():
        value = reparam.forward(jnp.linspace(-4.0, 4.0, 9))
        leaf = reparam.parameter(value)
        np.testing.assert_allclose(paramax.unwrap(leaf), value, rtol=1e-12)


@pytest.mark.parametrize(
    "value", [0.0, -1.0, jnp.nan, [1.0, jnp.nan, 3.0], jnp.inf, [1.0, jnp.inf]]
)
def test_parameter_rejects_what_positive_rejects(value) -> None:
    with pytest.raises(ValueError, match="strictly positive and finite"):
        Reparametrised("softplus").parameter(jnp.asarray(value))


@pytest.mark.parametrize(
    ("value", "lower", "upper"),
    [
        (1.5, 0.0, 1.0),
        (jnp.nan, 0.0, 1.0),
        ([0.5, jnp.nan], 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (-0.5, 0.0, 1.0),
        (2.0, 0.0, 1.0),
        (0.5, 1.0, 0.0),
        (0.5, 0.0, float("inf")),
        (0.5, float("-inf"), 1.0),
        (0.5, float("-inf"), float("inf")),
        (0.5, 0.0, float("nan")),
        (0.0, -3e38, 3e38),
    ],
)
def test_parameter_rejects_what_interval_rejects(value, lower, upper) -> None:
    with pytest.raises(ValueError):
        Reparametrised("sigmoid", lower=lower, upper=upper).parameter(
            jnp.asarray(value, dtype=jnp.float32)
        )


def test_a_wide_span_is_fine_in_float64() -> None:
    with x64_enabled():
        reparam = Reparametrised("sigmoid", lower=-3e38, upper=3e38)
        leaf = reparam.parameter(jnp.asarray(0.0, jnp.float64))
        assert bool(jnp.isfinite(paramax.unwrap(leaf)))


def test_parameter_rejects_a_value_below_a_lower_bound() -> None:
    with pytest.raises(ValueError, match=r"strictly above lower=1\.0"):
        Reparametrised("exp", lower=1.0).parameter(1.0)


def test_composed_parameter_checks_both_sets() -> None:
    reparam = ELEMENTWISE["composed"]
    with pytest.raises(ValueError, match="strictly positive"):
        reparam.parameter(-1.0)
    # e⁴ is positive but log e⁴ = 4 lies outside (−3, 3)
    with pytest.raises(ValueError, match="strictly inside"):
        reparam.parameter(float(np.exp(4.0)))


# --- pytree structure ---------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "first", "second"),
    [
        (lambda: Reparametrised("softplus"), 1.0, 2.0),
        (lambda: Reparametrised("sigmoid", lower=0.0, upper=1.0), 0.2, 0.7),
        (lambda: ELEMENTWISE["composed"], 0.5, 2.0),
        (lambda: CholeskyFactor(dim=3), jnp.eye(3), 2.0 * jnp.eye(3)),
        (lambda: Simplex(size=3), jnp.full(3, 1 / 3), jnp.array([0.2, 0.3, 0.5])),
    ],
)
def test_equal_maps_give_equal_structures(build, first, second) -> None:
    left = build().parameter(first)
    right = build().parameter(second)
    assert jax.tree.structure(left) == jax.tree.structure(right)
    # so that an ensemble of models stacks leaf by leaf
    stacked = jax.tree.map(lambda a, b: jnp.stack([a, b]), left, right)
    assert jax.tree.structure(stacked) == jax.tree.structure(left)


def test_different_maps_give_different_structures() -> None:
    left = Reparametrised("sigmoid", lower=0.0, upper=1.0).parameter(0.5)
    right = Reparametrised("sigmoid", lower=0.0, upper=2.0).parameter(0.5)
    assert jax.tree.structure(left) != jax.tree.structure(right)


def test_the_leaf_trains_in_u() -> None:
    """The gradient lands on the stored u, through g′(u)."""
    leaf = Reparametrised("softplus").parameter(1.0)
    gradient = jax.grad(lambda w: paramax.unwrap(w))(leaf)
    u = leaf.args[0]
    np.testing.assert_allclose(gradient.args[0], jax.nn.sigmoid(u), rtol=1e-6)


# --- structured maps ------------------------------------------------------------


def _free_entries(dim: int):
    rows, cols = np.tril_indices(dim)
    return rows, cols


@pytest.mark.parametrize("dim", [1, 2, 4])
def test_cholesky_factor_is_lower_triangular_with_a_positive_diagonal(dim) -> None:
    reparam = CholeskyFactor(dim=dim)
    u = jax.random.normal(jax.random.key(0), (dim * (dim + 1) // 2,)) * 3.0
    factor = reparam.forward(u)
    assert factor.shape == (dim, dim)
    np.testing.assert_array_equal(jnp.triu(factor, k=1), 0.0)
    assert bool(jnp.all(jnp.diagonal(factor) > 0.0))


@pytest.mark.parametrize(
    "diagonal",
    [Reparametrised("softplus"), Reparametrised("exp", lower=0.1)],
    ids=["softplus", "exp-lower"],
)
def test_cholesky_factor_log_det_and_round_trip(diagonal) -> None:
    dim = 4
    reparam = CholeskyFactor(dim=dim, diagonal=diagonal)
    rows, cols = _free_entries(dim)
    with x64_enabled():
        u = jax.random.normal(jax.random.key(1), (dim * (dim + 1) // 2,), jnp.float64)
        jacobian = jax.jacfwd(lambda v: reparam.forward(v)[rows, cols])(u)
        _, expected = jnp.linalg.slogdet(jacobian)
        np.testing.assert_allclose(
            reparam.log_det_jacobian(u), expected, rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            reparam.inverse(reparam.forward(u)), u, rtol=1e-12, atol=1e-12
        )


def test_cholesky_factor_parameter() -> None:
    reparam = CholeskyFactor(dim=3)
    with x64_enabled():
        value = jnp.array([[2.0, 0.0, 0.0], [0.5, 1.0, 0.0], [-1.0, 0.3, 0.1]])
        np.testing.assert_allclose(
            paramax.unwrap(reparam.parameter(value)), value, rtol=1e-12
        )
    with pytest.raises(ValueError, match="lower-triangular"):
        reparam.parameter(jnp.ones((3, 3)))
    with pytest.raises(ValueError, match="shape"):
        reparam.parameter(jnp.eye(2))
    with pytest.raises(ValueError, match="strictly positive"):
        reparam.parameter(-jnp.eye(3))


def test_cholesky_factor_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="'dim'"):
        CholeskyFactor(dim=0)
    with pytest.raises(ValueError, match="'diagonal'"):
        CholeskyFactor(dim=2, diagonal=Reparametrised("softplus", lower=-1.0))


@pytest.mark.parametrize("size", [2, 3, 5])
def test_simplex_weights_sum_to_one(size) -> None:
    u = jax.random.normal(jax.random.key(2), (size - 1,)) * 5.0
    weights = Simplex(size=size).forward(u)
    assert weights.shape == (size,)
    assert bool(jnp.all(weights > 0.0))
    np.testing.assert_allclose(jnp.sum(weights), 1.0, rtol=1e-6)


@pytest.mark.parametrize("size", [2, 3, 5])
def test_simplex_log_det_and_round_trip(size) -> None:
    reparam = Simplex(size=size)
    with x64_enabled():
        u = jax.random.normal(jax.random.key(3), (size - 1,), jnp.float64) * 2.0
        jacobian = jax.jacfwd(lambda v: reparam.forward(v)[:-1])(u)
        _, expected = jnp.linalg.slogdet(jacobian)
        np.testing.assert_allclose(
            reparam.log_det_jacobian(u), expected, rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            reparam.inverse(reparam.forward(u)), u, rtol=1e-12, atol=1e-12
        )


def test_simplex_parameter() -> None:
    reparam = Simplex(size=3)
    with x64_enabled():
        value = jnp.array([0.2, 0.3, 0.5])
        np.testing.assert_allclose(
            paramax.unwrap(reparam.parameter(value)), value, rtol=1e-12
        )
    with pytest.raises(ValueError, match="sum to 1"):
        reparam.parameter(jnp.array([0.2, 0.3, 0.6]))
    with pytest.raises(ValueError, match="strictly positive"):
        reparam.parameter(jnp.array([0.0, 0.5, 0.5]))
    with pytest.raises(ValueError, match="shape"):
        reparam.parameter(jnp.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="'size'"):
        Simplex(size=1)
