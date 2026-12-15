"""Tests for GMRFBase, the flow base over gaussx's Gaussian Markov random fields."""

import equinox as eqx
import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest
from flowjax.bijections import Affine
from flowjax.distributions import Transformed
from gauss_flows_models.distributions import GaussianFieldLike, GMRFBase


GRID = (32, 32)
N = GRID[0] * GRID[1]


def _matern_field(shape=GRID, kappa=0.2, tau=1.0, alpha=2, loc=None):
    precision = gaussx_linalg.spde_precision_grid(
        shape, kappa=kappa, tau=tau, alpha=alpha
    )
    n = shape[0] * shape[1]
    loc = jnp.zeros(n) if loc is None else loc
    return gaussx_infer.GaussianMRF(loc, precision)


def test_matern_log_prob_and_sample_equal_the_field(key):
    """G-G9: the base is the wrapped field's log_prob and sample, to 1e-6."""
    field = _matern_field(loc=0.3 * jr.normal(key, (N,)))
    base = GMRFBase(field)
    k_x, k_s = jr.split(jr.fold_in(key, 1))
    x = jr.normal(k_x, (N,))
    assert base.shape == (N,)
    assert jnp.allclose(base.log_prob(x), field.log_prob(x), atol=1e-6)
    # FlowJax draws with one key per sample, jr.split(key, n); so does the field here.
    draw_keys = jr.split(k_s, 3)
    expected = jnp.stack([field.sample(k) for k in draw_keys])
    assert jnp.allclose(base.sample(k_s, (3,)), expected, atol=1e-6)
    assert jnp.allclose(base.sample(k_s), field.sample(jr.split(k_s, 1)[0]), atol=1e-6)
    xs = jr.normal(k_x, (4, N))
    assert jnp.allclose(base.log_prob(xs), field.log_prob(xs), atol=1e-6)
    assert base.sample(k_s, (3,)).shape == (3, N)


def test_transformed_matches_dense_change_of_variables(key):
    """G-G9: Transformed(GMRFBase, Affine) is the dense change of variables, to 1e-5."""
    shape = (8, 8)
    n = 64
    k_l, k_s, k_x = jr.split(key, 3)
    field = _matern_field(shape, kappa=0.4, loc=0.2 * jr.normal(k_l, (n,)))
    loc = 0.5 * jr.normal(k_s, (n,))
    scale = jnp.exp(0.3 * jr.normal(jr.fold_in(k_s, 1), (n,)))
    flow = Transformed(GMRFBase(field), Affine(loc, scale))
    x = jr.normal(k_x, (n,))

    # Dense reference: y = loc + scale ⊙ z, z ~ N(μ, Λ⁻¹), so
    # log p(y) = log N(z; μ, Λ⁻¹) - Σ log scale, with Λ densified from the operator.
    dense_precision = field.precision.as_matrix()
    z = (x - loc) / scale
    residual = z - field.loc
    _, logdet = jnp.linalg.slogdet(dense_precision)
    log_base = 0.5 * (
        logdet - residual @ dense_precision @ residual - n * jnp.log(2 * jnp.pi)
    )
    expected = log_base - jnp.sum(jnp.log(scale))
    assert jnp.allclose(flow.log_prob(x), expected, atol=1e-5)


@pytest.mark.slow
def test_ar1_field(key):
    n = 50
    precision = gaussx_linalg.ar1_precision(n, rho=0.8, tau=1.5)
    field = gaussx_infer.GaussianMRF(jnp.zeros(n), precision)
    base = GMRFBase(field)
    x = jr.normal(key, (n,))
    assert base.shape == (n,)
    assert jnp.allclose(base.log_prob(x), field.log_prob(x), atol=1e-6)
    # Dense reference N(x; 0, Λ⁻¹).
    dense = precision.as_matrix()
    covariance = jnp.linalg.inv(dense)
    expected = jax.scipy.stats.multivariate_normal.logpdf(x, jnp.zeros(n), covariance)
    assert jnp.allclose(base.log_prob(x), expected, atol=1e-4)
    assert base.sample(jr.fold_in(key, 1), (5,)).shape == (5, n)


def test_wraps_constrained_gmrf(key):
    n = 20
    base_field = gaussx_infer.GaussianMRF(
        jnp.zeros(n), gaussx_linalg.ar1_precision(n, 0.5, 1.0)
    )
    field = gaussx_infer.ConstrainedGMRF(base_field, jnp.ones(n), 0.0)
    base = GMRFBase(field)
    draw = base.sample(key)
    assert draw.shape == (n,)
    assert jnp.allclose(jnp.sum(draw), 0.0, atol=1e-4)


def _intrinsic(constraint):
    # RW1 structure on a path of n nodes; the constant vector spans its null space.
    n = 6
    structure = jnp.diag(jnp.r_[1.0, 2.0 * jnp.ones(n - 2), 1.0])
    structure = structure - jnp.eye(n, k=1) - jnp.eye(n, k=-1)
    operator = lx.MatrixLinearOperator(structure, lx.positive_semidefinite_tag)
    return gaussx_infer.IntrinsicGMRF(
        jnp.zeros(n), 1.0, operator, jnp.ones(n) / jnp.sqrt(n), constraint=constraint
    )


def test_refuses_unconstrained_intrinsic_gmrf():
    with pytest.raises(ValueError, match="constraint='none'"):
        GMRFBase(_intrinsic("none"))


@pytest.mark.parametrize("constraint", ["soft", "hard"])
def test_accepts_constrained_intrinsic_gmrf(key, constraint):
    field = _intrinsic(constraint)
    base = GMRFBase(field)
    x = base.sample(key)
    assert x.shape == (6,)
    assert jnp.allclose(base.log_prob(x), field.log_prob(x), atol=1e-6)


def test_fields_satisfy_the_protocol():
    assert isinstance(_matern_field((4, 4)), GaussianFieldLike)
    assert isinstance(_intrinsic("hard"), GaussianFieldLike)


def test_field_parameters_are_trainable_leaves(key):
    """The field's precision parameters get gradients through log_prob."""
    n = 5
    x = jr.normal(key, (n,))

    def loss(tau):
        precision = gaussx_linalg.ar1_precision(n, 0.5, tau)
        return -GMRFBase(gaussx_infer.GaussianMRF(jnp.zeros(n), precision)).log_prob(x)

    grad = jax.grad(loss)(jnp.asarray(1.2))
    assert jnp.isfinite(grad)
    assert grad != 0.0

    base = GMRFBase(
        gaussx_infer.GaussianMRF(jnp.zeros(n), gaussx_linalg.ar1_precision(n, 0.5, 1.0))
    )
    assert any(eqx.is_inexact_array(leaf) for leaf in jax.tree.leaves(base))
