"""Tests for `LinearGaussianSSM` against the dense joint Gaussian of y_1:T."""

# ruff: noqa: RUF003

from __future__ import annotations

import doctest

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from gauss_flows_models._src.distributions import linear_gaussian_ssm
from gauss_flows_models.distributions import LinearGaussianSSM


N_STEPS, OBS_SIZE, STATE_SIZE = 6, 2, 3


# ---------------------------------------------------------------------------
# Reference: the dense joint Gaussian of y_1:T, in float64 NumPy
# ---------------------------------------------------------------------------


def _per_step(matrix, n_steps):
    """A (rows, cols) matrix or a (T, rows, cols) stack, as a list of T arrays."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim == 2:
        return [matrix] * n_steps
    return list(matrix)


def _dense_moments(ssm):
    """Mean (T M,) and covariance (T M, T M) of y_1:T, flattened step-major.

    Built from the recursions m_t = A_t m_{t−1}, P_t = A_t P_{t−1} A_tᵀ + Q_t
    and Cov(s_t, s_k) = A_t ⋯ A_{k+1} P_k for t ≥ k, independently of the
    Kalman filter.
    """
    n_steps, obs_size = ssm.shape
    transitions = _per_step(ssm.transition, n_steps)
    obs_models = _per_step(ssm.obs_model, n_steps)
    process_noises = _per_step(ssm.process_noise, n_steps)
    obs_noises = _per_step(ssm.obs_noise, n_steps)

    mean = np.asarray(ssm.init_mean, dtype=np.float64)
    cov = np.asarray(ssm.init_cov, dtype=np.float64)
    state_means, state_covs = [], []
    for transition, process_noise in zip(transitions, process_noises, strict=True):
        mean = transition @ mean
        cov = transition @ cov @ transition.T + process_noise
        state_means.append(mean)
        state_covs.append(cov)

    y_mean = np.concatenate(
        [h @ m for h, m in zip(obs_models, state_means, strict=True)]
    )
    y_cov = np.zeros((n_steps * obs_size, n_steps * obs_size))
    for later in range(n_steps):
        for earlier in range(later + 1):
            # Cov(s_later, s_earlier) = A_later ⋯ A_{earlier+1} P_earlier
            cross = state_covs[earlier]
            for step in range(earlier + 1, later + 1):
                cross = transitions[step] @ cross
            block = obs_models[later] @ cross @ obs_models[earlier].T
            if later == earlier:
                block = block + obs_noises[later]
            rows = slice(later * obs_size, (later + 1) * obs_size)
            cols = slice(earlier * obs_size, (earlier + 1) * obs_size)
            y_cov[rows, cols] = block
            y_cov[cols, rows] = block.T
    return y_mean, y_cov


def _gaussian_log_density(x, mean, cov):
    """log 𝒩(x; mean, cov) in float64 through a Cholesky factor."""
    chol = np.linalg.cholesky(cov)
    whitened = np.linalg.solve(chol, x - mean)
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (whitened @ whitened + log_det + x.size * np.log(2.0 * np.pi))


def _reference_log_prob(ssm, y, mask=None):
    """log p(y_obs) from the dense joint, dropping the unobserved entries."""
    mean, cov = _dense_moments(ssm)
    flat = np.asarray(y, dtype=np.float64).reshape(-1)
    keep = np.ones(flat.size, bool) if mask is None else np.asarray(mask).reshape(-1)
    return _gaussian_log_density(flat[keep], mean[keep], cov[np.ix_(keep, keep)])


def _random_psd(key, size, scale=0.3):
    factor = jr.normal(key, (size, size))
    return scale * (factor @ factor.T / size + jnp.eye(size))


def _time_invariant_ssm(*, masked=False):
    keys = jr.split(jr.key(0), 5)
    return LinearGaussianSSM(
        transition=0.8 * jnp.eye(STATE_SIZE)
        + 0.1 * jr.normal(keys[0], (STATE_SIZE, STATE_SIZE)),
        obs_model=jr.normal(keys[1], (OBS_SIZE, STATE_SIZE)),
        process_noise=_random_psd(keys[2], STATE_SIZE),
        obs_noise=_random_psd(keys[3], OBS_SIZE, scale=0.2),
        init_mean=jr.normal(keys[4], (STATE_SIZE,)),
        init_cov=jnp.eye(STATE_SIZE),
        n_steps=N_STEPS,
        masked=masked,
    )


def _time_varying_ssm(*, masked=False):
    keys = jr.split(jr.key(1), 4)
    stack_keys = jr.split(keys[2], N_STEPS)
    return LinearGaussianSSM(
        transition=0.7 * jnp.eye(STATE_SIZE)
        + 0.2 * jr.normal(keys[0], (N_STEPS, STATE_SIZE, STATE_SIZE)),
        obs_model=jr.normal(keys[1], (N_STEPS, OBS_SIZE, STATE_SIZE)),
        process_noise=jax.vmap(lambda k: _random_psd(k, STATE_SIZE))(stack_keys),
        obs_noise=0.1 * jnp.eye(OBS_SIZE),
        init_mean=jr.normal(keys[3], (STATE_SIZE,)),
        init_cov=0.5 * jnp.eye(STATE_SIZE),
        n_steps=N_STEPS,
        masked=masked,
    )


# ---------------------------------------------------------------------------
# Density
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", [_time_invariant_ssm, _time_varying_ssm])
def test_log_prob_matches_the_dense_joint_gaussian(build):
    ssm = build()
    y = jr.normal(jr.key(2), ssm.shape)
    expected = _reference_log_prob(ssm, y)
    assert np.isclose(float(ssm.log_prob(y)), expected, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("build", [_time_invariant_ssm, _time_varying_ssm])
def test_masked_log_prob_equals_dropping_the_unobserved_entries(build):
    ssm = build(masked=True)
    y = jr.normal(jr.key(3), ssm.shape)
    mask = jr.bernoulli(jr.key(4), 0.6, ssm.shape)
    # One fully unobserved step, which the filter must only predict through.
    mask = mask.at[2].set(False)
    expected = _reference_log_prob(ssm, y, mask)
    got = ssm.log_prob(y, condition=mask)
    assert np.isclose(float(got), expected, rtol=1e-5, atol=1e-4)


def test_masked_log_prob_never_reads_the_unobserved_entries():
    ssm = _time_invariant_ssm(masked=True)
    y = jr.normal(jr.key(5), ssm.shape)
    mask = jr.bernoulli(jr.key(6), 0.6, ssm.shape)
    with_nan = jnp.where(mask, y, jnp.nan)
    assert jnp.allclose(
        ssm.log_prob(with_nan, condition=mask), ssm.log_prob(y, condition=mask)
    )


def test_log_prob_is_the_kalman_log_likelihood():
    ssm = _time_varying_ssm()
    y = jr.normal(jr.key(7), ssm.shape)
    state = gaussx_infer.kalman_filter(
        ssm.transition,
        ssm.obs_model,
        ssm.process_noise,
        ssm.obs_noise,
        y,
        ssm.init_mean,
        ssm.init_cov,
    )
    assert jnp.array_equal(ssm.log_prob(y), state.log_likelihood)


@pytest.mark.slow
def test_masked_shapes_and_cond_shape():
    assert _time_invariant_ssm().cond_shape is None
    ssm = _time_invariant_ssm(masked=True)
    assert ssm.cond_shape == (N_STEPS, OBS_SIZE)
    mask = jnp.ones((4, N_STEPS, OBS_SIZE), dtype=bool)
    y = ssm.sample(jr.key(8), condition=mask)
    assert y.shape == (4, N_STEPS, OBS_SIZE)
    assert ssm.log_prob(y, condition=mask).shape == (4,)


def test_log_prob_jits_and_differentiates():
    ssm = _time_varying_ssm()
    y = jr.normal(jr.key(9), ssm.shape)
    out = eqx.filter_jit(lambda d, obs: d.log_prob(obs))(ssm, y)
    assert jnp.isclose(out, ssm.log_prob(y), rtol=1e-6)
    grads = eqx.filter_grad(lambda d, obs: d.log_prob(obs))(ssm, y)
    for leaf in jax.tree.leaves(eqx.filter(grads, eqx.is_inexact_array)):
        assert jnp.all(jnp.isfinite(leaf))
    assert jnp.any(grads.transition != 0.0)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [pytest.param(_time_invariant_ssm, marks=pytest.mark.slow), _time_varying_ssm],
)
def test_sample_moments_match_the_model(build):
    """Sample mean and covariance agree with the model to 3 standard errors.

    For n Gaussian draws the sample mean of entry i has standard error
    √(C_ii / n), and the sample covariance of entries (i, j) has standard
    error √((C_ii C_jj + C_ij²) / n). The draws use a fixed key, so the check
    is deterministic.
    """
    ssm = build()
    n_draws = 10_000
    samples = ssm.sample(jr.key(10), (n_draws,)).reshape(n_draws, -1)
    samples = np.asarray(samples, dtype=np.float64)
    mean, cov = _dense_moments(ssm)

    mean_error = np.sqrt(np.diag(cov) / n_draws)
    assert np.all(np.abs(samples.mean(axis=0) - mean) < 3.0 * mean_error)

    variances = np.diag(cov)
    cov_error = np.sqrt((np.outer(variances, variances) + cov**2) / n_draws)
    sample_cov = np.cov(samples, rowvar=False)
    assert np.all(np.abs(sample_cov - cov) < 3.0 * cov_error)


# ---------------------------------------------------------------------------
# Gaussian process from an SDE kernel
# ---------------------------------------------------------------------------


def _matern32(lags, variance, lengthscale):
    # k(τ) = σ² (1 + √3|τ|/ℓ) exp(−√3|τ|/ℓ)
    scaled = np.sqrt(3.0) * np.abs(lags) / lengthscale
    return variance * (1.0 + scaled) * np.exp(-scaled)


@pytest.mark.slow
def test_from_sde_is_the_dense_gaussian_process_marginal_likelihood():
    """Gate G-G4: Matérn-3/2 at 50 irregular times, 1e-4 relative in float32."""
    variance, lengthscale, noise = 1.3, 5.0, 0.01
    times = jnp.sort(jr.uniform(jr.key(11), (50,)) * 30.0)
    kernel = gaussx_infer.MaternSDE(variance=variance, lengthscale=lengthscale, order=1)
    gp = LinearGaussianSSM.from_sde(kernel, times, obs_noise=noise)
    assert gp.shape == (50, 1)

    y = gp.sample(jr.key(12))  # (50, 1)
    times64 = np.asarray(times, dtype=np.float64)
    # K + σ_v² I, with K_ij = k(t_i − t_j)
    gram = _matern32(times64[:, None] - times64[None, :], variance, lengthscale)
    expected = _gaussian_log_density(
        np.asarray(y, dtype=np.float64)[:, 0],
        np.zeros(50),
        gram + noise * np.eye(50),
    )
    assert np.isclose(float(gp.log_prob(y)), expected, rtol=1e-4)


def test_from_sde_first_step_observes_the_stationary_prior():
    kernel = gaussx_infer.MaternSDE(variance=2.0, lengthscale=1.0, order=1)
    gp = LinearGaussianSSM.from_sde(kernel, jnp.array([0.0, 0.4, 1.7]), 0.05)
    assert jnp.array_equal(gp.transition[0], jnp.eye(2))
    assert jnp.array_equal(gp.process_noise[0], jnp.zeros((2, 2)))
    assert jnp.allclose(gp.init_cov, kernel.initial_covariance())
    # The marginal variance of y_1 is σ² + σ_v².
    _, cov = _dense_moments(gp)
    assert np.isclose(cov[0, 0], 2.05, rtol=1e-6)


def test_from_sde_masked_matches_the_gaussian_process_on_the_kept_times():
    variance, lengthscale, noise = 1.0, 3.0, 0.02
    times = jnp.sort(jr.uniform(jr.key(13), (20,)) * 15.0)
    kernel = gaussx_infer.MaternSDE(variance=variance, lengthscale=lengthscale, order=1)
    gp = LinearGaussianSSM.from_sde(kernel, times, obs_noise=noise, masked=True)
    assert gp.cond_shape == (20, 1)

    y = jr.normal(jr.key(14), (20, 1))
    mask = jr.bernoulli(jr.key(15), 0.6, (20, 1))
    keep = np.asarray(mask[:, 0])
    kept_times = np.asarray(times, dtype=np.float64)[keep]
    gram = _matern32(kept_times[:, None] - kept_times[None, :], variance, lengthscale)
    expected = _gaussian_log_density(
        np.asarray(y, dtype=np.float64)[keep, 0],
        np.zeros(keep.sum()),
        gram + noise * np.eye(keep.sum()),
    )
    got = gp.log_prob(y, condition=mask)
    assert np.isclose(float(got), expected, rtol=1e-4)


@pytest.mark.slow
def test_from_sde_gradient_reaches_the_kernel():
    times = jnp.linspace(0.0, 10.0, 12)
    y = jnp.sin(times)[:, None]

    def negative_log_likelihood(kernel):
        return -LinearGaussianSSM.from_sde(kernel, times, 0.1).log_prob(y)

    kernel = gaussx_infer.MaternSDE(
        variance=jnp.asarray(1.0), lengthscale=jnp.asarray(2.0), order=1
    )
    grads = eqx.filter_grad(negative_log_likelihood)(kernel)
    assert jnp.isfinite(grads.lengthscale) and grads.lengthscale != 0.0
    assert jnp.isfinite(grads.variance) and grads.variance != 0.0


def test_from_sde_single_time():
    kernel = gaussx_infer.MaternSDE(variance=1.0, lengthscale=1.0, order=0)
    gp = LinearGaussianSSM.from_sde(kernel, jnp.array([3.0]), 0.5)
    expected = jax.scipy.stats.norm.logpdf(0.2, scale=jnp.sqrt(1.5))
    assert jnp.isclose(gp.log_prob(jnp.array([[0.2]])), expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def _kwargs(**overrides):
    kwargs = {
        "transition": jnp.eye(STATE_SIZE),
        "obs_model": jnp.ones((OBS_SIZE, STATE_SIZE)),
        "process_noise": jnp.eye(STATE_SIZE),
        "obs_noise": jnp.eye(OBS_SIZE),
        "init_mean": jnp.zeros(STATE_SIZE),
        "init_cov": jnp.eye(STATE_SIZE),
        "n_steps": N_STEPS,
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"n_steps": 0}, "n_steps"),
        ({"init_mean": jnp.zeros((STATE_SIZE, 1))}, "init_mean"),
        ({"obs_model": jnp.ones(STATE_SIZE)}, "obs_model"),
        ({"transition": jnp.eye(STATE_SIZE + 1)}, "transition"),
        ({"transition": jnp.zeros((N_STEPS + 1, STATE_SIZE, STATE_SIZE))}, "n_steps"),
        ({"process_noise": jnp.eye(OBS_SIZE)}, "process_noise"),
        ({"obs_noise": jnp.eye(STATE_SIZE)}, "obs_noise"),
        ({"init_cov": jnp.eye(OBS_SIZE)}, "init_cov"),
    ],
)
def test_invalid_shapes_raise(overrides, match):
    with pytest.raises(ValueError, match=match):
        LinearGaussianSSM(**_kwargs(**overrides))


def test_from_sde_rejects_bad_times_and_noise():
    kernel = gaussx_infer.MaternSDE(variance=1.0, lengthscale=1.0, order=1)
    with pytest.raises(ValueError, match="times"):
        LinearGaussianSSM.from_sde(kernel, jnp.zeros((3, 1)), 0.1)
    with pytest.raises(ValueError, match="obs_noise"):
        LinearGaussianSSM.from_sde(kernel, jnp.arange(3.0), jnp.ones(3))


@pytest.mark.slow
def test_docstring_examples_run():
    results = doctest.testmod(
        linear_gaussian_ssm, optionflags=doctest.NORMALIZE_WHITESPACE
    )
    assert results.attempted > 0
    assert results.failed == 0
