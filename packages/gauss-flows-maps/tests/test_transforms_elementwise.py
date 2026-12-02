"""Tests for `Elementwise` and for the reparametrised positive parameters.

The positive parameters of the normalization, mixture-CDF and spline layers are
`paramax.Parameterize` leaves of `gauss_flows_maps.reparam.Reparametrised`; the
tests here check that each layer still starts at the forward map it had when it
built the same constraint by hand.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
import paramax
import pytest
from flowjax.bijections import RationalQuadraticSpline
from gauss_flows_maps.bijections import (
    ActNorm,
    ActNorm1D,
    CircularRationalQuadraticSpline,
    Elementwise,
    GeneralizedDivisiveNormalization,
    GeneralizedDivisiveNormalization1D,
    MixtureGaussianCDF,
    MixtureLogisticCDF,
    PlanarFlow,
)
from gauss_flows_maps.reparam import CholeskyFactor, Composed, Reparametrised
from paramax.utils import inv_softplus


MAPS = {
    "exp": Reparametrised("exp"),
    "softplus": Reparametrised("softplus"),
    "softplus-lower": Reparametrised("softplus", lower=1e-5),
    "sigmoid-unit": Reparametrised("sigmoid", lower=0.0, upper=1.0),
    "sigmoid-signed": Reparametrised("sigmoid", lower=-2.0, upper=3.0),
    "composed": Composed(
        outer=Reparametrised("exp"),
        inner=Reparametrised("sigmoid", lower=-3.0, upper=3.0),
    ),
}


# --- Elementwise ------------------------------------------------------------


@pytest.mark.parametrize("name", MAPS)
def test_log_det_matches_the_autodiff_jacobian(name):
    """Σ log g′(x) equals log |det| of ``jax.jacfwd``, for x over [−30, 30]."""
    layer = Elementwise(MAPS[name], shape=(13,))
    x = jnp.linspace(-30.0, 30.0, 13)
    y, log_det = layer.transform_and_log_det(x)
    jac = jax.jacfwd(lambda t: layer.transform_and_log_det(t)[0])(x)
    sign, logabsdet = jnp.linalg.slogdet(jac)
    assert sign > 0
    assert y.shape == x.shape
    # float32 spacing at |log det| ~ 10² is 1e-5, so the sum carries rtol too
    assert jnp.allclose(log_det, logabsdet, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("name", MAPS)
def test_each_log_derivative_matches_autodiff(name):
    """Each log g′(xᵢ) equals the log of its autodiff slope, to 1e-6."""
    layer = Elementwise(MAPS[name], shape=())
    x = jnp.linspace(-30.0, 30.0, 61)
    grad = jax.vmap(jax.grad(lambda t: layer.transform_and_log_det(t)[0]))(x)
    log_det = jax.vmap(lambda t: layer.transform_and_log_det(t)[1])(x)
    assert jnp.allclose(log_det, jnp.log(grad), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("name", MAPS)
def test_inverts_its_forward(name):
    """x → y → x to 1e-6 wherever y is not rounded onto a bound of g's set."""
    layer = Elementwise(MAPS[name], shape=(25,))
    # |x| <= 30 for exp and softplus. A bound makes y round onto it once g(x) - a
    # is below float32's resolution of y: x < -11 above a = 1e-5, and
    # |x| > 3 on a bounded interval
    limit = {"exp": 30.0, "softplus": 30.0, "softplus-lower": 10.0}.get(name, 2.0)
    x = jnp.linspace(-limit, limit, 25)
    y, log_det = layer.transform_and_log_det(x)
    x_rec, log_det_inv = layer.inverse_and_log_det(y)
    assert jnp.allclose(x, x_rec, atol=1e-6, rtol=1e-6)
    assert jnp.allclose(log_det + log_det_inv, 0.0, atol=1e-5)


@pytest.mark.parametrize("name", MAPS)
def test_forward_inverts_its_inverse_far_into_the_tails(name):
    """y → x → y to 1e-6 for any y the float32 forward map can return."""
    layer = Elementwise(MAPS[name], shape=(25,))
    y, _ = layer.transform_and_log_det(jnp.linspace(-30.0, 30.0, 25))
    x, _ = layer.inverse_and_log_det(y)
    y_rec, _ = layer.transform_and_log_det(x)
    assert jnp.allclose(y, y_rec, atol=1e-6, rtol=1e-6)


def test_log_det_is_finite_in_float32_far_into_the_tails():
    for name in MAPS:
        layer = Elementwise(MAPS[name], shape=(3,))
        _, log_det = layer.transform_and_log_det(jnp.array([-100.0, 0.0, 100.0]))
        assert jnp.isfinite(log_det), name


def test_rejects_a_structured_map():
    with pytest.raises(ValueError, match="elementwise"):
        Elementwise(CholeskyFactor(dim=2), shape=(3,))


def test_checks_the_event_shape():
    layer = Elementwise(Reparametrised("exp"), shape=(3,))
    with pytest.raises(ValueError):
        layer.transform_and_log_det(jnp.zeros(4))


def test_jit_vmap(key):
    layer = Elementwise(Reparametrised("softplus"), shape=(4,))
    xs = jr.normal(key, (8, 4))
    ys, log_dets = jax.jit(jax.vmap(layer.transform_and_log_det))(xs)
    assert ys.shape == (8, 4)
    assert log_dets.shape == (8,)


# --- initial forward maps of the reparametrised layers -----------------------


def test_actnorm_starts_at_its_old_scale(key):
    """scale = softplus(0) + 1e-5, as ``softplus(log_scale) + 1e-5`` at zero was."""
    old_scale = jnn.softplus(jnp.zeros(3)) + 1e-5
    x = jr.normal(key, (3,))
    y, log_det = ActNorm1D(shape=(3,)).transform_and_log_det(x)
    assert jnp.allclose(y, x / old_scale, atol=1e-6)
    assert jnp.allclose(log_det, -jnp.sum(jnp.log(old_scale)), atol=1e-6)

    x = jr.normal(key, (2, 2, 3))
    y, log_det = ActNorm(shape=(2, 2, 3)).transform_and_log_det(x)
    assert jnp.allclose(y, x / old_scale, atol=1e-6)
    assert jnp.allclose(log_det, -4 * jnp.sum(jnp.log(old_scale)), atol=1e-6)
    x_rec, _ = ActNorm(shape=(2, 2, 3)).inverse_and_log_det(y)
    assert jnp.allclose(x_rec, x, atol=1e-6)


@pytest.mark.parametrize("beta_floor", [1e-5, 0.0, 0.3])
def test_gdn_starts_at_its_old_beta_and_gamma(beta_floor):
    """beta = softplus(inv_softplus(1 − floor)) + floor, gamma = softplus(−5)."""
    old_raw_beta = inv_softplus(max(1.0 - beta_floor, beta_floor))
    old_beta = jnn.softplus(jnp.full((3,), old_raw_beta)) + beta_floor
    old_gamma = jnn.softplus(jnp.full((3, 3), -5.0))
    old_gamma = old_gamma * (1.0 - jnp.eye(3))
    for cls, shape in (
        (GeneralizedDivisiveNormalization1D, (3,)),
        (GeneralizedDivisiveNormalization, (2, 3)),
    ):
        beta, gamma = cls(shape=shape, beta_floor=beta_floor)._params()
        assert jnp.allclose(beta, old_beta, atol=1e-6)
        assert jnp.allclose(gamma, old_gamma, atol=1e-6)


@pytest.mark.parametrize("cls", [MixtureGaussianCDF, MixtureLogisticCDF])
def test_mixture_cdf_starts_at_its_old_scales(cls):
    """scales = softplus(0) + 5e-3, as ``softplus(log_scales) + 5e-3`` at zero was."""
    layer = cls(n_components=4, shape=(3,))
    old_scales = jnn.softplus(jnp.zeros((3, 4))) + 5e-3
    assert jnp.allclose(paramax.unwrap(layer.scales), old_scales, atol=1e-6)


def test_mixture_cdf_from_data_matches_the_old_target_scale(key):
    """from_data targets max(std · spacing, 0.1) with its softplus floor of 5e-3."""
    data = jr.normal(key, (500, 2)) * jnp.array([1.0, 3.0])
    layer = MixtureGaussianCDF.from_data(data, n_components=5)
    scales = paramax.unwrap(layer.scales)
    spacing = 1.0 / 5
    expected = jnp.maximum(spacing * data.std(axis=0), 0.1)
    assert jnp.allclose(scales, expected[:, None], atol=1e-6)


def test_circular_spline_starts_at_its_old_derivatives():
    """Free derivatives start at 1, tied at both ends, as the hand-built leaf did."""
    knots, min_derivative = 8, 1e-3
    layer = CircularRationalQuadraticSpline(knots=knots)
    derivatives = paramax.unwrap(layer._spline.derivatives)

    base = jnp.full(knots, inv_softplus(1.0 - min_derivative))
    free = jnn.softplus(base) + min_derivative
    old = jnp.concatenate([free, free[:1], free[:1]])
    assert derivatives.shape == (knots + 2,)
    assert jnp.allclose(derivatives, old, atol=1e-6)

    # and the same spline as flowjax's with those derivatives
    spline = RationalQuadraticSpline(
        knots=knots, interval=layer.bound, min_derivative=min_derivative
    )
    spline = eqx.tree_at(lambda s: s.derivatives, spline, old)
    x = jnp.array(0.7)
    assert jnp.allclose(
        layer.transform_and_log_det(x)[0], spline.transform_and_log_det(x)[0]
    )


def test_planar_flow_constraint_is_minus_one_plus_softplus(key):
    """û·w = m = −1 + softplus(w·u), so ``log|det|`` is unchanged."""
    flow = PlanarFlow(key, shape=(3,), scale_init=0.5)
    wu = jnp.dot(flow.w, flow.u)
    u_hat = flow.u + (-1.0 + jnn.softplus(wu) - wu) * flow.w / (
        jnp.sum(flow.w**2) + 1e-12
    )
    assert jnp.allclose(flow._u_hat(), u_hat, atol=1e-7)
    assert jnp.allclose(jnp.dot(flow._u_hat(), flow.w), -1.0 + jnn.softplus(wu))


@pytest.mark.parametrize(
    "layer",
    [
        ActNorm1D(shape=(3,)),
        GeneralizedDivisiveNormalization1D(shape=(3,)),
        MixtureGaussianCDF(n_components=2, shape=(3,)),
        MixtureLogisticCDF(n_components=2, shape=(3,)),
        CircularRationalQuadraticSpline(knots=4),
    ],
    ids=lambda layer: type(layer).__name__,
)
def test_the_positive_leaves_are_reparametrisation_leaves(layer):
    """The positive parameters are Parameterize leaves of a Reparametrised map."""
    leaves = [
        leaf
        for leaf in jax.tree.leaves(
            layer, is_leaf=lambda t: isinstance(t, paramax.Parameterize)
        )
        if isinstance(leaf, paramax.Parameterize)
    ]
    assert leaves
    assert all(
        isinstance(getattr(leaf.fn, "__self__", None), Reparametrised)
        or isinstance(leaf.args[0], paramax.Parameterize)
        for leaf in leaves
    )
