"""Tests for the GaussianMixture trainable base distribution."""

import contextlib

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.stats as jstats
import numpy as np
import paramax
import pytest
from gauss_flows_maps.reparam import CholeskyFactor, Reparametrised, Simplex
from gauss_flows_models.distributions import GaussianMixture
from gauss_flows_models.flows import gaussianization_flow
from jax.scipy.special import logsumexp


@contextlib.contextmanager
def x64_enabled():
    """Enable float64 for the duration of a test, then restore (no global leak)."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _factors(dist: GaussianMixture):
    """The component Cholesky factors ``(K, D, D)`` of either mode."""
    values = paramax.unwrap(dist.scale_tril)
    if dist.diagonal:
        return jax.vmap(jnp.diag)(values)
    return values


def _with_raw(dist: GaussianMixture, scale_raw, weights_raw):
    """Set the unconstrained values of the two leaves."""
    return eqx.tree_at(
        lambda d: (d.scale_tril.args[0], d.weights.args[0]),
        dist,
        (scale_raw, weights_raw),
    )


def _random_mixture(key, k, d, *, diagonal):
    """A mixture with random means, scales or factors, and weights."""
    k_loc, k_scale, k_tril, k_w = jr.split(key, 4)
    loc = jr.normal(k_loc, (k, d))
    weights = jax.nn.softmax(jr.normal(k_w, (k,)))
    scales = jnp.exp(jr.uniform(k_scale, (k, d), minval=-0.7, maxval=0.7))
    if diagonal:
        return GaussianMixture.from_fitted(loc, scales, weights)
    tril = jnp.tril(jr.normal(k_tril, (k, d, d)) * 0.4, k=-1)
    factors = tril + jax.vmap(jnp.diag)(scales)
    return GaussianMixture.from_fitted(loc, factors, weights, diagonal=False)


def _reference_log_prob(dist: GaussianMixture, x):
    """Oracle GMM log-prob via jstats.multivariate_normal.logpdf."""
    log_weights = jnp.log(paramax.unwrap(dist.weights))
    L = _factors(dist)

    def _component(loc_k, L_k):
        Sigma = L_k @ L_k.T
        return jstats.multivariate_normal.logpdf(x, loc_k, Sigma)

    log_pdfs = jax.vmap(_component)(dist.loc, L)
    return logsumexp(log_weights + log_pdfs)


def test_diagonal_sample_shape(key):
    dist = GaussianMixture(key, n_components=3, event_shape=(4,))
    samples = dist.sample(jr.fold_in(key, 1), sample_shape=(8,))
    assert samples.shape == (8, 4)
    assert jnp.all(jnp.isfinite(samples))


def test_full_sample_shape(key):
    dist = GaussianMixture(key, n_components=3, event_shape=(4,), diagonal=False)
    samples = dist.sample(jr.fold_in(key, 1), sample_shape=(8,))
    assert samples.shape == (8, 4)
    assert jnp.all(jnp.isfinite(samples))


def test_diagonal_log_prob_matches_reference(key):
    dist = GaussianMixture(key, n_components=3, event_shape=(4,))
    x = jr.normal(jr.fold_in(key, 1), (4,))
    actual = dist.log_prob(x)
    expected = _reference_log_prob(dist, x)
    assert jnp.allclose(actual, expected, atol=1e-5)


def test_full_log_prob_matches_reference(key):
    # non-zero strict lower triangles exercise the off-diagonal terms
    dist = _random_mixture(jr.fold_in(key, 2), 3, 4, diagonal=False)

    x = jr.normal(jr.fold_in(key, 3), (4,))
    actual = dist.log_prob(x)
    expected = _reference_log_prob(dist, x)
    assert jnp.allclose(actual, expected, atol=1e-5)


@pytest.mark.slow
def test_full_log_prob_matches_dense_logsumexp(key):
    """G-G2: the gaussx-based mixture equals a log-sum-exp of dense log-pdfs."""
    k_init, k_x = jr.split(key)
    dist = _random_mixture(k_init, 3, 6, diagonal=False)
    xs = jr.normal(k_x, (16, 6)) * 2.0
    actual = eqx.filter_jit(lambda d, x: d.log_prob(x))(dist, xs)
    expected = eqx.filter_jit(jax.vmap(_reference_log_prob, in_axes=(None, 0)))(
        dist, xs
    )
    assert jnp.allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("diagonal", [True, False])
def test_starts_uniform_with_unit_scales(key, diagonal):
    """Uniform weights and ``exp(log_scale_init)`` scales, in both modes."""
    dist = GaussianMixture(
        key, n_components=4, event_shape=(3,), diagonal=diagonal, log_scale_init=0.5
    )
    assert jnp.allclose(paramax.unwrap(dist.weights), 0.25)
    assert jnp.allclose(_factors(dist), jnp.exp(0.5) * jnp.eye(3), atol=1e-6)
    raw_scale = dist.scale_tril.args[0]
    assert raw_scale.shape == ((4, 6) if not diagonal else (4, 3))
    assert dist.weights.args[0].shape == (3,)


@pytest.mark.parametrize(
    "diagonal", [pytest.param(True, marks=pytest.mark.slow), False]
)
def test_log_prob_equals_the_dense_oracle_from_given_moments(key, diagonal):
    """A mixture built from given means, covariances and weights has their density.

    The oracle is a log-sum-exp of ``multivariate_normal`` log-densities of those
    covariances, which does not go through the maps.
    """
    k_loc, k_cov, k_w, k_x = jr.split(key, 4)
    k, d = 3, 4
    loc = jr.normal(k_loc, (k, d))
    a = jr.normal(k_cov, (k, d, d)) * 0.4
    if diagonal:
        covariances = jax.vmap(jnp.diag)(jnp.exp(jnp.diagonal(a, axis1=1, axis2=2)))
        scale = jnp.sqrt(jnp.diagonal(covariances, axis1=1, axis2=2))
    else:
        covariances = a @ jnp.swapaxes(a, 1, 2) + 0.5 * jnp.eye(d)
        scale = jnp.linalg.cholesky(covariances)
    weights = jax.nn.softmax(jr.normal(k_w, (k,)))
    dist = GaussianMixture.from_fitted(loc, scale, weights, diagonal=diagonal)

    xs = jr.normal(k_x, (8, d)) * 1.5

    def oracle(x):
        log_pdfs = jnp.stack(
            [
                jstats.multivariate_normal.logpdf(x, loc[i], covariances[i])
                for i in range(k)
            ]
        )
        return logsumexp(jnp.log(weights) + log_pdfs)

    assert jnp.allclose(
        jax.vmap(dist.log_prob)(xs), jax.vmap(oracle)(xs), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("diagonal", [True, False])
def test_from_fitted_unwraps_to_the_given_values(key, diagonal):
    dist = _random_mixture(key, 3, 4, diagonal=diagonal)
    again = GaussianMixture.from_fitted(
        dist.loc,
        paramax.unwrap(dist.scale_tril),
        paramax.unwrap(dist.weights),
        diagonal=diagonal,
    )
    assert jnp.allclose(
        paramax.unwrap(again.scale_tril), paramax.unwrap(dist.scale_tril), atol=1e-6
    )
    assert jnp.allclose(
        paramax.unwrap(again.weights), paramax.unwrap(dist.weights), atol=1e-6
    )
    x = jr.normal(jr.fold_in(key, 1), (4,))
    assert jnp.allclose(again.log_prob(x), dist.log_prob(x), atol=1e-6)


def test_from_fitted_rejects_values_outside_the_sets(key):
    loc = jnp.zeros((2, 2))
    with pytest.raises(ValueError, match="sum to 1"):
        GaussianMixture.from_fitted(loc, jnp.ones((2, 2)), jnp.array([0.5, 0.6]))
    with pytest.raises(ValueError, match="strictly positive"):
        GaussianMixture.from_fitted(loc, jnp.zeros((2, 2)), jnp.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="lower-triangular"):
        GaussianMixture.from_fitted(
            loc, jnp.ones((2, 2, 2)), jnp.array([0.5, 0.5]), diagonal=False
        )


def test_one_component_has_constant_weights(key):
    """A one-point simplex has nothing to train; the density is that component's."""
    dist = GaussianMixture(key, n_components=1, event_shape=(2,))
    assert jnp.allclose(paramax.unwrap(dist.weights), 1.0)
    assert jnp.allclose(dist.log_prob(dist.loc[0]), -jnp.log(2 * jnp.pi))
    # NonTrainable stops the gradient into the constant weights
    grads = eqx.filter_grad(lambda d: d.log_prob(jnp.ones(2)))(dist)
    assert jnp.all(jnp.isfinite(grads.loc))
    assert jnp.all(grads.weights.tree == 0.0)


def test_equal_mixtures_have_equal_structures(key):
    """Two mixtures built alike stack with ``jax.tree.map``."""
    a = GaussianMixture(key, 3, (2,), diagonal=False)
    b = GaussianMixture(jr.fold_in(key, 1), 3, (2,), diagonal=False)
    assert jax.tree.structure(a) == jax.tree.structure(b)
    stacked = jax.tree.map(lambda p, q: jnp.stack([p, q]), a, b)
    assert stacked.loc.shape == (2, 3, 2)


@pytest.mark.parametrize("diagonal", [True, False])
def test_the_leaves_train_in_their_raw_values(key, diagonal):
    dist = GaussianMixture(key, 3, (2,), diagonal=diagonal)
    x = jnp.array([0.3, -0.2])

    def loss(d):
        return -d.log_prob(x)

    grads = eqx.filter_grad(loss)(dist)
    assert jnp.all(jnp.isfinite(grads.scale_tril.args[0]))
    assert jnp.all(jnp.isfinite(grads.weights.args[0]))
    assert jnp.any(grads.scale_tril.args[0] != 0.0)
    assert jnp.any(grads.weights.args[0] != 0.0)


@pytest.mark.parametrize("diagonal", [True, False])
def test_factors_are_lower_triangular_with_positive_diagonals(key, diagonal):
    """R-G3: any raw values give valid factors and weights on the simplex."""
    k_scale, k_weights = jr.split(key)
    dist = GaussianMixture(key, 3, (4,), diagonal=diagonal)
    scale_raw = jr.normal(k_scale, dist.scale_tril.args[0].shape) * 3.0
    weights_raw = jr.normal(k_weights, (2,)) * 3.0
    dist = _with_raw(dist, scale_raw, weights_raw)
    factors = _factors(dist)
    assert factors.shape == (3, 4, 4)
    assert jnp.all(jnp.triu(factors, k=1) == 0.0)
    assert jnp.all(jnp.diagonal(factors, axis1=1, axis2=2) > 0.0)
    weights = paramax.unwrap(dist.weights)
    assert weights.shape == (3,)
    assert jnp.all(weights > 0.0)
    assert jnp.allclose(jnp.sum(weights), 1.0, atol=1e-6)


@pytest.mark.slow
def test_log_det_jacobians_match_autodiff_in_float64(key):
    """R-G3: the leaves' log-Jacobians equal log |det| of ``jacfwd``, to 1e-10."""
    with x64_enabled():
        k_scale, k_weights = jr.split(key)
        dist = GaussianMixture(key, 3, (4,), diagonal=False)
        n = 4 * 5 // 2
        scale_raw = jr.normal(k_scale, (3, n), dtype=jnp.float64)
        weights_raw = jr.normal(k_weights, (2,), dtype=jnp.float64)
        dist = _with_raw(dist, scale_raw, weights_raw)

        # one CholeskyFactor per component: u -> the free entries of L
        chol = CholeskyFactor(dim=4, diagonal=Reparametrised("exp"))
        assert dist.scale_tril.fn.reparam == chol
        rows, cols = np.tril_indices(4)

        def free_entries(u):
            return chol.forward(u)[rows, cols]

        for k in range(3):
            u = dist.scale_tril.args[0][k]
            jac = jax.jacfwd(free_entries)(u)
            _, logabsdet = jnp.linalg.slogdet(jac)
            assert jnp.allclose(chol.log_det_jacobian(u), logabsdet, atol=1e-10)

        # the weights: u -> the first K - 1 weights
        simplex = Simplex(size=3)
        assert jnp.isclose(jnp.sum(simplex.forward(weights_raw)), 1.0, atol=1e-12)

        def first_weights(u):
            return simplex.forward(u)[:-1]

        _, logabsdet = jnp.linalg.slogdet(jax.jacfwd(first_weights)(weights_raw))
        assert jnp.allclose(
            simplex.log_det_jacobian(weights_raw), logabsdet, atol=1e-10
        )

        # and the raw leaves unwrap to what the maps give
        assert jnp.allclose(
            paramax.unwrap(dist.weights), simplex.forward(weights_raw), atol=1e-12
        )


def test_sample_log_prob_roundtrip_finite(key):
    dist = GaussianMixture(key, n_components=3, event_shape=(3,))
    samples = dist.sample(jr.fold_in(key, 1), sample_shape=(16,))
    log_probs = dist.log_prob(samples)
    assert log_probs.shape == (16,)
    assert jnp.all(jnp.isfinite(log_probs))


def test_weights_respected(key):
    """Heavy-weighted component should dominate a sample-based estimate."""
    dist = GaussianMixture(key, n_components=2, event_shape=(2,))
    # Pin locs far apart so the nearest-component assignment is unambiguous.
    dist = eqx.tree_at(lambda d: d.loc, dist, jnp.array([[-10.0, 0.0], [10.0, 0.0]]))
    # Skew weights strongly toward component 0.
    weights = Simplex(size=2).parameter(jnp.array([0.99, 0.01]))
    dist = eqx.tree_at(lambda d: d.weights, dist, weights)
    samples = dist.sample(jr.fold_in(key, 1), sample_shape=(2000,))
    d0 = jnp.linalg.norm(samples - dist.loc[0], axis=-1)
    d1 = jnp.linalg.norm(samples - dist.loc[1], axis=-1)
    fraction_near_c0 = jnp.mean(d0 < d1)
    assert fraction_near_c0 > 0.95


@pytest.mark.slow
@pytest.mark.integration
def test_fits_known_gmm_via_log_prob_improvement(key):
    """Crude fit test: after a few steps of max-likelihood the model should
    assign strictly higher average log-prob than a poorly-initialised one.
    Avoids a full optimisation dependency; we just check local improvement.
    """
    target_locs = jnp.array([[-3.0, 0.0], [3.0, 0.0]])
    n = 500
    k_sample = jr.fold_in(key, 1)
    comp = jr.bernoulli(k_sample, 0.5, (n,)).astype(jnp.int32)
    noise = jr.normal(jr.fold_in(key, 2), (n, 2)) * 0.5
    data = target_locs[comp] + noise

    init = GaussianMixture(key, n_components=2, event_shape=(2,), loc_init_scale=3.0)

    # Fit locs directly to empirical means for each component under hard
    # assignment. This is a single-step E/M, good enough to beat init.
    def hard_assign(d):
        L = _factors(d)

        def _component(loc_k, L_k):
            Sigma = L_k @ L_k.T
            return jstats.multivariate_normal.logpdf(data, loc_k, Sigma)

        log_pdfs = jax.vmap(_component)(d.loc, L)
        return jnp.argmax(log_pdfs, axis=0)

    assign = hard_assign(init)

    # Guard against empty assignments: keep the prior loc for any component
    # that received zero points (otherwise jnp.mean of an empty slice is NaN
    # and the test fails for reasons unrelated to GaussianMixture itself).
    def _safe_mean(mask, prior_loc):
        count = jnp.sum(mask)
        masked_sum = jnp.sum(jnp.where(mask[:, None], data, 0.0), axis=0)
        return jnp.where(count > 0, masked_sum / jnp.maximum(count, 1), prior_loc)

    new_loc = jnp.stack(
        [
            _safe_mean(assign == 0, init.loc[0]),
            _safe_mean(assign == 1, init.loc[1]),
        ]
    )
    fitted = eqx.tree_at(lambda d: d.loc, init, new_loc)
    mean_lp_init = jnp.mean(init.log_prob(data))
    mean_lp_fit = jnp.mean(fitted.log_prob(data))
    assert mean_lp_fit > mean_lp_init + 0.1


@pytest.mark.integration
def test_as_base_dist_in_gaussianization_flow(key):
    k_base, k_flow, k_sample = jr.split(key, 3)
    base = GaussianMixture(k_base, n_components=3, event_shape=(3,))
    flow = gaussianization_flow(k_flow, n_dims=3, n_layers=2, base_dist=base)
    samples = flow.sample(k_sample, (8,))
    log_probs = flow.log_prob(samples)
    assert samples.shape == (8, 3)
    assert log_probs.shape == (8,)
    assert jnp.all(jnp.isfinite(log_probs))


def test_event_shape_mismatch_raises(key):
    k_base, k_flow = jr.split(key)
    base = GaussianMixture(k_base, n_components=2, event_shape=(4,))
    with pytest.raises(ValueError, match=r"base_dist\.shape"):
        gaussianization_flow(k_flow, n_dims=3, n_layers=2, base_dist=base)


def test_conditional_base_dist_raises(key):
    """gaussianization_flow doesn't thread a condition, so reject conditional bases."""

    # Forge a conditional version of GaussianMixture by overriding cond_shape
    # at the class level in a tiny subclass — easier than building a full
    # conditional distribution from scratch.
    class _ConditionalMixture(GaussianMixture):
        cond_shape: tuple[int, ...] | None = (1,)  # type: ignore[assignment]

    conditional = _ConditionalMixture(key, n_components=2, event_shape=(3,))
    assert conditional.cond_shape == (1,)
    with pytest.raises(ValueError, match="Conditional base distributions"):
        gaussianization_flow(
            jr.fold_in(key, 1), n_dims=3, n_layers=2, base_dist=conditional
        )


def test_n_components_must_be_positive(key):
    with pytest.raises(ValueError, match="n_components"):
        GaussianMixture(key, n_components=0, event_shape=(2,))


def test_only_1d_event_shape(key):
    with pytest.raises(ValueError, match="1D event"):
        GaussianMixture(key, n_components=2, event_shape=(2, 3))
