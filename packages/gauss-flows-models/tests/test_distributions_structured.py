"""Tests for StructuredGaussian, the base for any gaussx covariance operator."""

import statistics

import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.stats as jstats
import lineax as lx
import pytest
from flowjax.bijections import Affine
from flowjax.distributions import Transformed
from gauss_flows_models.distributions import StructuredGaussian
from jax.extend import core as jex_core


_PSD = lx.positive_semidefinite_tag


def _spd_operator(key, size: int) -> lx.MatrixLinearOperator:
    """A well-conditioned SPD matrix A Aᵀ / n + I as a PSD-tagged operator."""
    factor = jr.normal(key, (size, size)) / jnp.sqrt(size)
    return lx.MatrixLinearOperator(factor @ factor.T + jnp.eye(size), _PSD)


def _block_tridiag(key, num_blocks: int, block_size: int) -> gaussx_linalg.BlockTriDiag:
    """A diagonally dominant, so positive-definite, block-tridiagonal Σ.

    Diagonal blocks 3 I + S with ‖S‖ small and off-diagonal blocks of entries
    below 0.5 / d keep every Gershgorin disc to the right of zero.
    """
    k_diag, k_sub = jr.split(key)
    noise = jr.uniform(k_diag, (num_blocks, block_size, block_size), maxval=0.2)
    symmetric = 0.5 * (noise + jnp.swapaxes(noise, -1, -2)) / block_size
    diagonal = 3.0 * jnp.eye(block_size) + symmetric
    sub_diagonal = jr.uniform(
        k_sub, (num_blocks - 1, block_size, block_size), maxval=0.5 / block_size
    )
    return gaussx_linalg.BlockTriDiag(diagonal, sub_diagonal)


def _covariance(structure: str, key, size: int) -> lx.AbstractLinearOperator:
    """Σ of the given structure, D = ``size`` (a square number for Kronecker)."""
    side = round(size**0.5)
    k_a, k_b = jr.split(key)
    if structure == "toeplitz":
        # t_k = 0.8^k, an AR(1) correlation
        return gaussx_linalg.Toeplitz(0.8 ** jnp.arange(size, dtype=float))
    if structure == "kronecker":
        return gaussx_linalg.Kronecker(
            _spd_operator(k_a, side), _spd_operator(k_b, side)
        )
    if structure == "kronecker_sum":
        return gaussx_linalg.KroneckerSum(
            _spd_operator(k_a, side), _spd_operator(k_b, side)
        )
    if structure == "block_tridiag":
        return _block_tridiag(key, size // 4, 4)
    raise ValueError(structure)


STRUCTURES = ["toeplitz", "kronecker", "kronecker_sum", "block_tridiag"]


def _assert_sample_covariance_within_se(samples, covariance):
    """Every entry of the sample covariance lies within its standard-error bound.

    For n Gaussian draws, Var(Σ̂ᵢⱼ) ≈ (Σᵢᵢ Σⱼⱼ + Σᵢⱼ²) / n (Isserlis' theorem),
    so each z-score (Σ̂ᵢⱼ − Σᵢⱼ) / SEᵢⱼ is approximately standard normal. The
    D(D + 1)/2 distinct entries are checked together, so the bound is 3
    standard errors at the family-wise level: the two-sided 3σ false-alarm
    probability 0.0027 is Bonferroni-split over the entries (about 5.4 SE for
    D = 256), else one entry in 370 would fail by chance.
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


# --- G-G8: D = 256 against the dense matrix ----------------------------------


@pytest.mark.parametrize("structure", STRUCTURES)
def test_log_prob_matches_dense(key, structure):
    k_cov, k_loc, k_x = jr.split(key, 3)
    covariance = _covariance(structure, k_cov, 256)
    loc = jr.normal(k_loc, (256,))
    dist = StructuredGaussian(loc, covariance)
    xs = loc + jr.normal(k_x, (4, 256))
    actual = eqx.filter_jit(lambda d, x: d.log_prob(x))(dist, xs)
    dense = covariance.as_matrix()
    expected = jax.vmap(jstats.multivariate_normal.logpdf, in_axes=(0, None, None))(
        xs, loc, dense
    )
    assert jnp.allclose(actual, expected, rtol=1e-5)


@pytest.mark.parametrize("structure", STRUCTURES)
def test_sample_covariance_within_standard_errors(key, structure):
    """G-G8: 10⁵ draws give a sample covariance within 3 SE of Σ (family-wise)."""
    k_cov, k_sample = jr.split(key)
    covariance = _covariance(structure, k_cov, 256)
    dist = StructuredGaussian(jnp.zeros(256), covariance)
    samples = eqx.filter_jit(lambda d, k: d.sample(k, (100_000,)))(dist, k_sample)
    assert samples.shape == (100_000, 256)
    _assert_sample_covariance_within_se(samples, covariance.as_matrix())


def test_block_tridiag_fixture_is_positive_definite(key):
    """The block-tridiagonal Σ of the G-G8 tests is a valid covariance."""
    dense = _covariance("block_tridiag", key, 256).as_matrix()
    assert float(jnp.linalg.eigvalsh(dense)[0]) > 0.5


# --- G-G8: no (D, D) array at D = 4096 -----------------------------------------


def _sub_jaxprs(params):
    for value in params.values():
        for item in value if isinstance(value, tuple | list) else (value,):
            if isinstance(item, jex_core.ClosedJaxpr):
                yield item.jaxpr
            elif isinstance(item, jex_core.Jaxpr):
                yield item


def _square_arrays(jaxpr, size: int) -> list[str]:
    """Primitives (with nesting) that hold an array whose last two axes are D × D."""
    found = []
    for var in [*jaxpr.invars, *jaxpr.constvars]:
        if tuple(getattr(var.aval, "shape", ()))[-2:] == (size, size):
            found.append("input")
    for equation in jaxpr.eqns:
        for var in equation.outvars:
            if tuple(getattr(var.aval, "shape", ()))[-2:] == (size, size):
                found.append(str(equation.primitive))
        for sub in _sub_jaxprs(equation.params):
            found += [
                f"{equation.primitive}/{name}" for name in _square_arrays(sub, size)
            ]
    return found


# gaussx v0.8.4 densifies these; StructuredGaussian's docstring lists them.
_DENSE = {
    ("toeplitz", "log_prob"): "no structured Toeplitz solve or logdet in gaussx",
    ("toeplitz", "sample"): "dense square-root fallback branch of the FFT draw",
    ("block_tridiag", "sample"): "dense square-root fallback of the banded draw",
}


@pytest.mark.slow
@pytest.mark.parametrize(
    ("structure", "method"),
    [
        pytest.param(
            structure,
            method,
            marks=(
                pytest.mark.xfail(strict=True, reason=_DENSE[structure, method])
                if (structure, method) in _DENSE
                else ()
            ),
        )
        for structure in STRUCTURES
        for method in ("log_prob", "sample")
    ],
)
def test_no_dense_array_in_jaxpr(key, structure, method):
    """G-G8: the jitted log_prob and sample at D = 4096 hold no (D, D) array."""
    size = 4096
    dist = StructuredGaussian(jnp.zeros(size), _covariance(structure, key, size))
    params, static = eqx.partition(dist, eqx.is_array)

    def log_prob(params, x):
        return eqx.combine(params, static).log_prob(x)

    def sample(params, sample_key):
        return eqx.combine(params, static).sample(sample_key, (2,))

    if method == "log_prob":
        closed = jax.make_jaxpr(log_prob)(params, jnp.zeros(size))
    else:
        closed = jax.make_jaxpr(sample)(params, key)
    assert _square_arrays(closed.jaxpr, size) == []


# --- composition and construction ---------------------------------------------


def test_transformed_change_of_variables(key):
    """y = a + s ⊙ x with x ~ 𝒩(μ, Σ) is 𝒩(a + s ⊙ μ, diag(s) Σ diag(s))."""
    k_cov, k_loc, k_shift, k_scale, k_y = jr.split(key, 5)
    covariance = _covariance("kronecker", k_cov, 16)
    loc = jr.normal(k_loc, (16,))
    shift = jr.normal(k_shift, (16,))
    scale = jnp.exp(0.5 * jr.normal(k_scale, (16,)))
    flow = Transformed(StructuredGaussian(loc, covariance), Affine(shift, scale))
    ys = jr.normal(k_y, (8, 16)) * 2.0
    actual = flow.log_prob(ys)
    pushed_covariance = scale[:, None] * covariance.as_matrix() * scale[None, :]
    expected = jstats.multivariate_normal.logpdf(
        ys, shift + scale * loc, pushed_covariance
    )
    assert jnp.allclose(actual, expected, rtol=1e-5)


def test_covariance_leaves_are_trainable(key):
    """The Toeplitz column is a leaf, so log_prob has a gradient through it."""
    dist = StructuredGaussian(jnp.zeros(8), _covariance("toeplitz", key, 8))
    x = jr.normal(jr.fold_in(key, 1), (8,))
    grads = eqx.filter_grad(lambda d: d.log_prob(x))(dist)
    column_grad = grads.covariance.column
    assert column_grad.shape == (8,)
    assert jnp.all(jnp.isfinite(column_grad))
    assert float(jnp.abs(column_grad).sum()) > 0.0


def test_shape_and_sample(key):
    dist = StructuredGaussian(jnp.ones(16), _covariance("kronecker_sum", key, 16))
    assert dist.shape == (16,)
    assert dist.cond_shape is None
    samples = dist.sample(jr.fold_in(key, 1), (5,))
    assert samples.shape == (5, 16)
    assert jnp.all(jnp.isfinite(samples))


@pytest.mark.slow
@pytest.mark.parametrize("sample_shape", [(), (0,), (3,), (2, 3)])
def test_sample_shapes(key, sample_shape):
    """One sample_mvn call serves every sample_shape, empty ones included."""
    dist = StructuredGaussian(jnp.zeros(16), _covariance("block_tridiag", key, 16))
    samples = dist.sample(jr.fold_in(key, 1), sample_shape)
    assert samples.shape == (*sample_shape, 16)


def test_loc_must_be_1d():
    with pytest.raises(ValueError, match="loc"):
        StructuredGaussian(jnp.zeros((2, 2)), lx.DiagonalLinearOperator(jnp.ones(4)))


def test_covariance_size_must_match_loc():
    with pytest.raises(ValueError, match="covariance"):
        StructuredGaussian(jnp.zeros(3), lx.DiagonalLinearOperator(jnp.ones(4)))


def test_covariance_must_be_square():
    rectangular = lx.MatrixLinearOperator(jnp.ones((3, 4)))
    with pytest.raises(ValueError, match="square"):
        StructuredGaussian(jnp.zeros(3), rectangular)
