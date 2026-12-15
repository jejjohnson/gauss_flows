"""Tests for LowRankGaussian, the low-rank-plus-diagonal Gaussian base."""

import contextlib
import statistics
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.stats as jstats
import numpy as np
import pytest
from gauss_flows_models.distributions import LowRankGaussian
from gauss_flows_models.flows import gaussianization_flow


def _reference_log_prob(dist: LowRankGaussian, x):
    return jstats.multivariate_normal.logpdf(x, dist.loc, dist.covariance())


def _with_noise_variance(dist: LowRankGaussian, variance) -> LowRankGaussian:
    """The same distribution with its noise variance ψ set (ε aside)."""
    # log s = ½ log ψ
    log_scale = 0.5 * jnp.log(jnp.asarray(variance, dtype=float))
    log_scale = jnp.broadcast_to(log_scale, dist.log_noise_scale.shape)
    return eqx.tree_at(lambda d: d.log_noise_scale, dist, log_scale)


def _assert_sample_covariance_within_se(samples, covariance):
    """Every entry of the sample covariance lies within its standard-error bound.

    For n Gaussian draws, Var(Σ̂ᵢⱼ) ≈ (Σᵢᵢ Σⱼⱼ + Σᵢⱼ²) / n (Isserlis' theorem),
    so each z-score (Σ̂ᵢⱼ − Σᵢⱼ) / SEᵢⱼ is approximately standard normal. The
    D(D + 1)/2 distinct entries are checked together, so the bound is 3
    standard errors at the family-wise level: the two-sided 3σ false-alarm
    probability 0.0027 is Bonferroni-split over the entries (about 4.8 SE for
    D = 50), else one entry in 370 would fail by chance.
    """
    num_samples, event_size = samples.shape
    centred = samples - samples.mean(axis=0)
    sample_covariance = centred.T @ centred / (num_samples - 1)
    variances = jnp.diag(covariance)
    standard_error = jnp.sqrt(
        (variances[:, None] * variances[None, :] + covariance**2) / num_samples
    )
    num_entries = event_size * (event_size + 1) // 2
    false_alarm = 2.0 * (1.0 - statistics.NormalDist().cdf(3.0))
    bound = statistics.NormalDist().inv_cdf(1.0 - false_alarm / (2.0 * num_entries))
    z_scores = jnp.abs(sample_covariance - covariance) / standard_error
    assert float(jnp.max(z_scores)) < bound


# --- G-G1: log-density against the dense reference ---------------------------


@pytest.mark.parametrize("noise_variance", [0.1, 1.0, 10.0])
def test_isotropic_log_prob_matches_dense(key, noise_variance):
    """G-G1, isotropic: σ² ≠ 1 is the case GaussianPCA got wrong (#138)."""
    k_init, k_x = jr.split(key)
    dist = LowRankGaussian(k_init, event_shape=(50,), rank=5, W_init_scale=1.0)
    dist = _with_noise_variance(dist, noise_variance)
    x = jr.normal(k_x, (50,)) * jnp.sqrt(noise_variance + 1.0)
    actual = dist.log_prob(x)
    expected = _reference_log_prob(dist, x)
    assert jnp.allclose(actual, expected, rtol=1e-5)


def test_diagonal_log_prob_matches_dense(key):
    """G-G1, diagonal: ψ log-uniform over [0.1, 10]."""
    k_init, k_psi, k_x = jr.split(key, 3)
    dist = LowRankGaussian(
        k_init, event_shape=(50,), rank=5, noise="diagonal", W_init_scale=1.0
    )
    noise_variance = 10.0 ** jr.uniform(k_psi, (50,), minval=-1.0, maxval=1.0)
    dist = _with_noise_variance(dist, noise_variance)
    x = jr.normal(k_x, (50,)) * 2.0
    actual = dist.log_prob(x)
    expected = _reference_log_prob(dist, x)
    assert jnp.allclose(actual, expected, rtol=1e-5)


@pytest.mark.parametrize("rank", [1, 5, 10])
@pytest.mark.parametrize("noise_variance", [0.01, 0.25, 4.0, 100.0])
def test_log_prob_rank_boundaries(key, rank, noise_variance):
    """K = 1 and K = D, where the old (D − K) log σ² term vanished (#138)."""
    k_init, k_x = jr.split(key)
    dist = LowRankGaussian(k_init, event_shape=(10,), rank=rank, W_init_scale=0.5)
    dist = _with_noise_variance(dist, noise_variance)
    x = jr.normal(k_x, (10,))
    actual = dist.log_prob(x)
    expected = _reference_log_prob(dist, x)
    assert jnp.allclose(actual, expected, rtol=1e-5, atol=1e-4)


@pytest.mark.slow
def test_log_prob_vmap_matches_loop(key):
    dist = _with_noise_variance(
        LowRankGaussian(key, event_shape=(6,), rank=3, noise="diagonal"),
        jnp.linspace(0.2, 3.0, 6),
    )
    xs = jr.normal(jr.fold_in(key, 1), (32, 6))
    batched = jax.vmap(dist.log_prob)(xs)
    looped = jnp.stack([dist.log_prob(x) for x in xs])
    assert batched.shape == (32,)
    assert jnp.allclose(batched, looped, rtol=1e-6)
    assert jnp.allclose(dist.log_prob(xs), looped, rtol=1e-6)


@contextlib.contextmanager
def _x64_enabled():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_log_prob_at_eps_floor(key):
    """log s = −50 leaves ψ = ε = 1e-12: finite in float32, exact in float64.

    The Woodbury quadratic cancels terms of size ‖r‖²/ε, so in float32 only
    finiteness is meaningful; the value is checked in float64 against NumPy's
    dense solve, as #138 asked.
    """
    dist = LowRankGaussian(key, event_shape=(4,), rank=2)
    dist = eqx.tree_at(lambda d: d.log_noise_scale, dist, jnp.full((1,), -50.0))
    assert jnp.isfinite(dist.log_prob(jr.normal(jr.fold_in(key, 1), (4,))))
    with _x64_enabled():
        dist = jax.tree.map(
            lambda leaf: (
                leaf.astype(jnp.float64) if eqx.is_inexact_array(leaf) else leaf
            ),
            dist,
        )
        x = dist.loc + dist.W @ jnp.array([0.3, -0.2]) + 1e-6
        actual = dist.log_prob(x)
        weights = np.asarray(dist.W)
        covariance = weights @ weights.T + 1e-12 * np.eye(4)
        residual = np.asarray(x) - np.asarray(dist.loc)
        _, logdet = np.linalg.slogdet(covariance)
        quadratic = residual @ np.linalg.solve(covariance, residual)
        expected = -0.5 * (4 * np.log(2 * np.pi) + logdet + quadratic)
        assert actual.dtype == jnp.float64
        assert np.isclose(float(actual), expected, rtol=1e-6)


# --- G-G1: samples against Σ --------------------------------------------------


@pytest.mark.parametrize(
    "noise", [pytest.param("isotropic", marks=pytest.mark.slow), "diagonal"]
)
def test_sample_covariance_within_standard_errors(key, noise):
    """G-G1: 10⁵ draws give a sample covariance within 3 SE of Σ (family-wise)."""
    k_init, k_psi, k_sample = jr.split(key, 3)
    dist = LowRankGaussian(
        k_init, event_shape=(50,), rank=5, noise=noise, W_init_scale=1.0
    )
    if noise == "diagonal":
        noise_variance = 10.0 ** jr.uniform(k_psi, (50,), minval=-1.0, maxval=1.0)
    else:
        noise_variance = 0.1
    dist = _with_noise_variance(dist, noise_variance)
    samples = dist.sample(k_sample, sample_shape=(100_000,))
    _assert_sample_covariance_within_se(samples, dist.covariance())


def test_sample_shape_and_finite(key):
    dist = LowRankGaussian(key, event_shape=(5,), rank=2)
    samples = dist.sample(jr.fold_in(key, 1), sample_shape=(16,))
    assert samples.shape == (16, 5)
    assert jnp.all(jnp.isfinite(samples))


def test_covariance_is_low_rank_plus_noise(key):
    dist = _with_noise_variance(
        LowRankGaussian(key, event_shape=(5,), rank=2, noise="diagonal"),
        jnp.arange(1.0, 6.0),
    )
    expected = dist.W @ dist.W.T + jnp.diag(jnp.arange(1.0, 6.0) + dist.eps)
    assert jnp.allclose(dist.covariance(), expected, rtol=1e-6)


@pytest.mark.integration
def test_as_base_dist_in_gaussianization_flow(key):
    k_base, k_flow, k_sample = jr.split(key, 3)
    base = LowRankGaussian(k_base, event_shape=(4,), rank=2)
    flow = gaussianization_flow(k_flow, n_dims=4, n_layers=2, base_dist=base)
    samples = flow.sample(k_sample, (8,))
    log_probs = flow.log_prob(samples)
    assert samples.shape == (8, 4)
    assert log_probs.shape == (8,)
    assert jnp.all(jnp.isfinite(log_probs))


# --- G-G5: cost against the hand-written Woodbury density ---------------------


def _hand_written_log_prob(loc, loading, log_noise_scale, x):
    """GaussianPCA's former Woodbury log-density (σ power corrected, same cost)."""
    event_size, rank = loading.shape
    noise_variance = jnp.exp(2.0 * log_noise_scale) + 1e-12
    residual = x - loc
    capacitance = noise_variance * jnp.eye(rank) + loading.T @ loading
    factor = jnp.linalg.cholesky(capacitance)
    projected = loading.T @ residual
    solved = jax.scipy.linalg.cho_solve((factor, True), projected)
    quadratic = (jnp.sum(residual**2) - projected @ solved) / noise_variance
    logdet = (event_size - rank) * jnp.log(noise_variance) + 2.0 * jnp.sum(
        jnp.log(jnp.diag(factor))
    )
    return -0.5 * (event_size * jnp.log(2.0 * jnp.pi) + logdet + quadratic)


@pytest.mark.slow
def test_log_prob_cost_against_hand_written_woodbury(key):
    """G-G5: at D = 1000, K = 10 the jitted log_prob costs ≤ 1.5× the hand-written one.

    Both run under plain ``jax.jit`` on the same arrays (``eqx.filter_jit``
    adds Python dispatch that would swamp a ~100 µs call). Calls alternate,
    and the minimum over many calls is compared, so load from other processes
    on the machine slows both alike rather than one.
    """
    dist = LowRankGaussian(key, event_shape=(1000,), rank=10, W_init_scale=0.3)
    params, static = eqx.partition(dist, eqx.is_array)
    x = jr.normal(jr.fold_in(key, 1), (1000,))

    def structured(params, x):
        return eqx.combine(params, static).log_prob(x)

    def hand_written(params, x):
        return _hand_written_log_prob(
            params.loc, params.W, params.log_noise_scale[0], x
        )

    compiled = [jax.jit(structured), jax.jit(hand_written)]
    values = [jax.block_until_ready(function(params, x)) for function in compiled]
    assert jnp.allclose(values[0], values[1], rtol=1e-4)
    timings: list[list[float]] = [[], []]
    for _ in range(1000):
        for function, times in zip(compiled, timings, strict=True):
            start = time.perf_counter()
            jax.block_until_ready(function(params, x))
            times.append(time.perf_counter() - start)
    assert min(timings[0]) <= 1.5 * min(timings[1])


# --- construction -------------------------------------------------------------


def test_noise_parameter_shapes(key):
    isotropic = LowRankGaussian(key, event_shape=(7,), rank=2)
    diagonal = LowRankGaussian(key, event_shape=(7,), rank=2, noise="diagonal")
    assert isotropic.log_noise_scale.shape == (1,)
    assert diagonal.log_noise_scale.shape == (7,)


def test_rank_bounds(key):
    with pytest.raises(ValueError, match="rank"):
        LowRankGaussian(key, event_shape=(3,), rank=0)
    with pytest.raises(ValueError, match="rank"):
        LowRankGaussian(key, event_shape=(3,), rank=4)


def test_only_1d_event_shape(key):
    with pytest.raises(ValueError, match="1D event"):
        LowRankGaussian(key, event_shape=(3, 2), rank=1)


def test_unknown_noise_kind(key):
    with pytest.raises(ValueError, match="noise"):
        LowRankGaussian(key, event_shape=(3,), rank=1, noise="full")


def test_custom_loc(key):
    loc = jnp.array([1.0, -2.0, 3.0])
    dist = LowRankGaussian(key, event_shape=(3,), rank=2, loc=loc)
    assert jnp.allclose(dist.loc, loc)


def test_eps_must_be_non_negative(key):
    with pytest.raises(ValueError, match="eps"):
        LowRankGaussian(key, event_shape=(3,), rank=2, eps=-1.0)
