"""Tests for information-theoretic measures."""

import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from gauss_flows_models.flows import gaussianization_flow
from gauss_flows_models.inference import fit_rbig
from gauss_flows_models.info_theory import (
    entropy,
    entropy_reduction,
    gaussian_entropy,
    gaussian_kl_divergence,
    gaussian_mutual_information,
    gaussian_total_correlation,
    information_reduction,
    kl_divergence,
    kl_divergence_reduction,
    mutual_information,
    negentropy,
    total_correlation,
    total_correlation_reduction,
)


@pytest.mark.slow
def test_entropy_returns_scalar(key):
    flow = gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    h = entropy(flow, n_samples=200, key=key)
    assert h.shape == ()
    assert jnp.isfinite(h)


@pytest.mark.slow
def test_entropy_positive(key):
    flow = gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    h = entropy(flow, n_samples=200, key=key)
    assert h > 0


@pytest.mark.slow
def test_total_correlation_returns_scalar(key):
    flow = gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    tc = total_correlation(flow, n_samples=200, key=key)
    assert tc.shape == ()
    assert jnp.isfinite(tc)


@pytest.mark.slow
def test_kl_divergence_self_is_zero(key, key2):
    """KL(P || P) should be approximately zero."""
    flow = gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    kl = kl_divergence(flow, flow, n_samples=1000, key=key2)
    assert jnp.isfinite(kl)
    assert jnp.abs(kl) < 1.0  # Should be close to zero


def test_negentropy_nonnegative(key):
    """Negentropy should be non-negative (Gaussian has minimum entropy)."""
    from flowjax.distributions import Normal

    gauss = Normal(jnp.zeros(2))
    # For a Gaussian, negentropy ≈ 0
    j = negentropy(gauss, n_samples=500, key=key)
    assert jnp.isfinite(j)
    assert j >= -0.5  # Allow for MC noise


def test_mutual_information_returns_scalar(key, key2):
    from flowjax.distributions import Normal

    dist_x = Normal(jnp.zeros(2))
    dist_y = Normal(jnp.zeros(2))
    dist_xy = Normal(jnp.zeros(4))
    mi = mutual_information(dist_xy, dist_x, dist_y, n_samples=200, key=key)
    assert mi.shape == ()
    assert jnp.isfinite(mi)


# ---------------------------------------------------------------------------
# Analytical Gaussian closed forms
# ---------------------------------------------------------------------------


def test_gaussian_entropy_matches_known():
    """Entropy of an identity-covariance Gaussian: d/2 * (1 + log(2*pi))."""
    cov = jnp.eye(3)
    h = gaussian_entropy(cov)
    expected = 3 / 2 * (1 + jnp.log(2 * jnp.pi))
    assert jnp.allclose(h, expected, atol=1e-5)


def test_gaussian_total_correlation_diagonal_is_zero():
    """A diagonal covariance has zero total correlation."""
    cov = jnp.diag(jnp.array([1.0, 2.0, 0.5]))
    tc = gaussian_total_correlation(cov)
    assert jnp.allclose(tc, 0.0, atol=1e-5)


def test_gaussian_mutual_information_independent_is_zero():
    """Block-diagonal joint covariance has zero mutual information."""
    cov = jnp.eye(4)
    mi = gaussian_mutual_information(cov, dim_x=2)
    assert jnp.allclose(mi, 0.0, atol=1e-5)


def test_gaussian_mutual_information_positive_when_correlated():
    cov = jnp.eye(4).at[0, 2].set(0.8).at[2, 0].set(0.8)
    mi = gaussian_mutual_information(cov, dim_x=2)
    assert mi > 0


def _spd(seed: int, dim: int, condition: float) -> np.ndarray:
    """A random SPD matrix with the given condition number (float64, NumPy)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    eigenvalues = np.geomspace(1.0, condition, dim)
    return (q * eigenvalues) @ q.T


def _closed_forms(cov: np.ndarray, dim_x: int):
    """Entropy, total correlation and mutual information by dense NumPy algebra."""
    dim = cov.shape[0]
    logdet = np.linalg.slogdet(cov)[1]
    entropy = 0.5 * (dim * (1.0 + np.log(2.0 * np.pi)) + logdet)
    total_correlation = 0.5 * (np.sum(np.log(np.diag(cov))) - logdet)
    mutual_information = 0.5 * (
        np.linalg.slogdet(cov[:dim_x, :dim_x])[1]
        + np.linalg.slogdet(cov[dim_x:, dim_x:])[1]
        - logdet
    )
    return entropy, total_correlation, mutual_information


def _closed_form_kl(mu_p, cov_p, mu_q, cov_q) -> float:
    diff = mu_q - mu_p
    return 0.5 * (
        np.trace(np.linalg.solve(cov_q, cov_p))
        + diff @ np.linalg.solve(cov_q, diff)
        - cov_p.shape[0]
        + np.linalg.slogdet(cov_q)[1]
        - np.linalg.slogdet(cov_p)[1]
    )


@pytest.mark.parametrize("condition", [1.0, 10.0, 100.0, 1000.0])
def test_gaussian_forms_match_closed_forms(condition):
    """Gate G-G3: the four forms equal their dense closed forms to 1e-5."""
    dim, dim_x = 6, 2
    cov_p = _spd(0, dim, condition)
    cov_q = _spd(1, dim, condition)
    mu_p = np.linspace(-0.5, 0.5, dim)
    mu_q = np.linspace(0.3, -0.2, dim)
    entropy, tc, mi = _closed_forms(cov_p, dim_x)
    cov = jnp.asarray(cov_p)
    assert jnp.allclose(gaussian_entropy(cov), entropy, atol=1e-5)
    assert jnp.allclose(gaussian_total_correlation(cov), tc, atol=1e-5)
    assert jnp.allclose(gaussian_mutual_information(cov, dim_x), mi, atol=1e-5)
    kl = gaussian_kl_divergence(
        jnp.asarray(mu_p), cov, jnp.asarray(mu_q), jnp.asarray(cov_q)
    )
    assert jnp.allclose(kl, _closed_form_kl(mu_p, cov_p, mu_q, cov_q), atol=1e-5)


def _operators():
    """Operators of each structure the issue names, with their dense matrices."""
    dim = 6
    rng = np.random.default_rng(2)
    diagonal = lx.DiagonalLinearOperator(jnp.asarray(rng.uniform(0.5, 2.0, dim)))
    low_rank = gaussx_linalg.low_rank_plus_diag(
        jnp.asarray(rng.uniform(0.5, 2.0, dim)),
        jnp.asarray(0.5 * rng.normal(size=(dim, 2))),
        psd=True,
    )
    dense = lx.MatrixLinearOperator(
        jnp.asarray(_spd(3, dim, 100.0)), lx.positive_semidefinite_tag
    )
    return {"dense": dense, "diagonal": diagonal, "low_rank_plus_diag": low_rank}


@pytest.fixture(params=["dense", "diagonal", "low_rank_plus_diag"])
def operator(request):
    return _operators()[request.param]


def test_gaussian_forms_operator_equals_array(operator):
    """Each form gives the same value for an operator and its dense matrix."""
    dense = operator.as_matrix()
    assert jnp.allclose(gaussian_entropy(operator), gaussian_entropy(dense), atol=1e-5)
    assert jnp.allclose(
        gaussian_total_correlation(operator),
        gaussian_total_correlation(dense),
        atol=1e-5,
    )
    for dim_x in (1, 3):
        assert jnp.allclose(
            gaussian_mutual_information(operator, dim_x),
            gaussian_mutual_information(dense, dim_x),
            atol=1e-5,
        )


def test_gaussian_kl_operator_equals_array(operator):
    other = _operators()["dense"]
    mu_p, mu_q = jnp.linspace(-0.5, 0.5, 6), jnp.linspace(0.3, -0.2, 6)
    kl_p = gaussian_kl_divergence(mu_p, operator, mu_q, other)
    kl_q = gaussian_kl_divergence(mu_q, other, mu_p, operator)
    assert jnp.allclose(
        kl_p,
        gaussian_kl_divergence(mu_p, operator.as_matrix(), mu_q, other.as_matrix()),
        atol=1e-5,
    )
    assert jnp.allclose(
        kl_q,
        gaussian_kl_divergence(mu_q, other.as_matrix(), mu_p, operator.as_matrix()),
        atol=1e-5,
    )


def test_gaussian_mutual_information_keeps_low_rank_blocks():
    """The blocks of a low-rank-plus-diagonal covariance stay low-rank updates."""
    from gauss_flows_models._src.info_theory import _diagonal_block

    block = _diagonal_block(_operators()["low_rank_plus_diag"], 2, 6)
    assert isinstance(block, gaussx_linalg.LowRankUpdate)
    assert block.in_size() == 4


def test_gaussian_kl_divergence_self_is_zero():
    cov = jnp.array([[1.0, 0.3], [0.3, 1.0]])
    mu = jnp.array([0.5, -0.2])
    kl = gaussian_kl_divergence(mu, cov, mu, cov)
    assert jnp.allclose(kl, 0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# RBIG-way (total-correlation reduction) measures
# ---------------------------------------------------------------------------


def test_information_reduction_identical_is_zero(key):
    x = jax.random.normal(key, (500, 3))
    red = information_reduction(x, x)
    assert jnp.allclose(red, 0.0, atol=1e-6)


@pytest.mark.slow
def test_total_correlation_reduction_matches_analytical(key):
    """RBIG-way TC of a correlated Gaussian should track the analytical value."""
    cov = (
        jnp.eye(4)
        .at[0, 2]
        .set(0.8)
        .at[2, 0]
        .set(0.8)
        .at[1, 3]
        .set(0.5)
        .at[3, 1]
        .set(0.5)
    )
    chol = jnp.linalg.cholesky(cov)
    x = jax.random.normal(key, (2000, 4)) @ chol.T
    flow = fit_rbig(x, n_layers=8, n_components=8)
    tc = total_correlation_reduction(flow, x)
    tc_true = gaussian_total_correlation(cov)
    assert jnp.isfinite(tc)
    assert jnp.abs(tc - tc_true) < 0.2


@pytest.mark.slow
def test_entropy_reduction_returns_finite(key):
    x = jax.random.normal(key, (1000, 3))
    flow = fit_rbig(x, n_layers=6, n_components=8)
    h = entropy_reduction(flow, x)
    assert h.shape == ()
    assert jnp.isfinite(h)


@pytest.mark.slow
def test_kl_divergence_reduction_self_is_small(key):
    x = jax.random.normal(key, (1500, 2))
    flow = fit_rbig(x, n_layers=6, n_components=8)
    kl = kl_divergence_reduction(flow, x)
    assert jnp.isfinite(kl)
    assert jnp.abs(kl) < 0.2


# Not strict: the estimate passed in one full run and was -0.28 in the next.
@pytest.mark.xfail(
    reason="the residual total correlation can be negative (gauss_flows#218)",
    strict=False,
)
@pytest.mark.slow
def test_kl_divergence_reduction_positive_for_shift(key, key2):
    x = jax.random.normal(key, (1500, 2))
    x_shift = jax.random.normal(key2, (1500, 2)) + jnp.array([1.0, 0.0])
    flow = fit_rbig(x, n_layers=6, n_components=8)
    kl = kl_divergence_reduction(flow, x_shift)
    assert kl > 0
