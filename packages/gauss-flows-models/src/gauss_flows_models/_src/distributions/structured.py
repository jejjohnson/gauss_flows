"""The structured Gaussian base: 𝒩(μ, Σ) for any lineax or gaussx covariance.

`StructuredGaussian` takes Σ as an operator (Toeplitz, Kronecker, Kronecker
sum, block tridiagonal, low-rank update, …), so a flow's base can carry the
spatial or temporal correlation of a field at the cost of its structure.
"""

from __future__ import annotations

import jax.numpy as jnp
import lineax as lx
from jaxtyping import ArrayLike

from gauss_flows_models._src.distributions.operator_gaussian import (
    AbstractOperatorGaussian,
)


class StructuredGaussian(AbstractOperatorGaussian):
    """𝒩(μ, Σ) for a structured covariance operator whose array leaves are trainable.

        x = μ + L z,   z ~ 𝒩(0, I),   L Lᵀ = Σ,   log p(x) = log 𝒩(x; μ, Σ)

    `gaussx_infer.sample_mvn` chooses the factor L and `gaussx_infer.gaussian_log_prob`
    the solve and the log-determinant, both by the structure of Σ (gaussx
    v0.8.4; measured at D = 4096 by the tests):

    | Covariance Σ | Exact draw | Log-density |
    |---|---|---|
    | `gaussx_linalg.Toeplitz` | O(D log D), by FFT | dense, O(D³) |
    | `gaussx_linalg.Kronecker` | per-factor eigendecompositions | structured |
    | `gaussx_linalg.KroneckerSum` | per-factor eigendecompositions | structured |
    | `gaussx_linalg.BlockTriDiag` | O(B d³); dense inside a flow (below) | O(B d³) |
    | `gaussx_linalg.LowRankUpdate` | base's cost + O(DK) | O(DK²) |

    Two structures still form a D × D array:

    - **Toeplitz log-density.** gaussx has no structured solve or
      log-determinant for a Toeplitz operator, so `log_prob` forms Σ and
      factors it (O(D²) memory, O(D³) time). Its draws are structured, but
      the traced program also holds the dense square root that gaussx falls
      back to when the circulant embedding is not positive.
    - **Block-tridiagonal draws.** gaussx guards the banded-Cholesky draw with
      a fallback to the dense square root of Σ, chosen by whether the draws
      are finite. `sample` draws all events in one `gaussx_infer.sample_mvn` call,
      where the choice is one ``lax.cond`` and the dense branch only sits in
      the compiled program. Inside a flow, though, FlowJax's `Transformed`
      maps `_sample` over one key per event with ``jax.vmap``, which turns the
      choice into a select that computes the dense root (O(D³)) for every
      draw: at D = 256, a hundred draws took about 40 s that way and 10⁵
      draws through `sample` about 3 s. The log-density is structured.

    Keeping Σ positive definite while its leaves are trained is the caller's
    choice of parameterisation (a Toeplitz column from a positive spectrum,
    Kronecker factors from Cholesky factors, …): neither this class nor gaussx
    checks it.

    Args:
        loc: Mean μ, shape ``(D,)``.
        covariance: Covariance Σ, a square D × D lineax operator.

    Raises:
        ValueError: If ``loc`` is not 1-D, or ``covariance`` is not square
            with size ``D``.

    Shape:
        - log_prob: ``(D,)`` → scalar    (batch via vmap / leading axes)
        - sample:   ``(key, sample_shape)`` → ``(*sample_shape, D)``
        - covariance_operator: → the D × D operator Σ

    Examples:
        A stationary daily series, Σ = toeplitz(t) with t_k = 0.8^k:

        >>> import gaussx_infer
        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_models.distributions import StructuredGaussian
        >>> lags = jnp.arange(365.0)
        >>> series_base = StructuredGaussian(
        ...     loc=jnp.zeros(365), covariance=gaussx_linalg.Toeplitz(0.8**lags)
        ... )
        >>> series_base.sample(jr.key(0), (4,)).shape
        (4, 365)

        A separable 2-D field, Σ = A₁ ⊗ A₂ on a 16 × 32 grid:

        >>> import lineax as lx
        >>> psd = lx.positive_semidefinite_tag
        >>> rows = lx.MatrixLinearOperator(jnp.eye(16) + 0.5, psd)
        >>> columns = lx.MatrixLinearOperator(jnp.eye(32) + 0.1, psd)
        >>> field_base = StructuredGaussian(
        ...     loc=jnp.zeros(512), covariance=gaussx_linalg.Kronecker(rows, columns)
        ... )
        >>> field_base.log_prob(jnp.zeros(512)).shape
        ()

        As the base of a FlowJax flow:

        >>> from flowjax.bijections import Affine
        >>> from flowjax.distributions import Transformed
        >>> flow = Transformed(field_base, Affine(loc=1.0, scale=2.0 * jnp.ones(512)))
        >>> flow.sample(jr.key(1), (2,)).shape
        (2, 512)
    """

    covariance: lx.AbstractLinearOperator
    shape: tuple[int, ...]

    def __init__(self, loc: ArrayLike, covariance: lx.AbstractLinearOperator):
        loc = jnp.asarray(loc, dtype=float)
        if loc.ndim != 1:
            raise ValueError(f"loc must be 1-D, got shape {loc.shape}.")
        event_size = loc.shape[0]
        if covariance.in_size() != covariance.out_size():
            raise ValueError(
                "covariance must be square, got "
                f"{covariance.out_size()} x {covariance.in_size()}."
            )
        if covariance.in_size() != event_size:
            raise ValueError(
                f"covariance must be {event_size} x {event_size} to match loc, "
                f"got size {covariance.in_size()}."
            )
        self.loc = loc
        self.covariance = covariance
        self.shape = (event_size,)

    def covariance_operator(self) -> lx.AbstractLinearOperator:
        """The covariance Σ, as given.

        Returns:
            The operator ``covariance``.
        """
        return self.covariance


__all__ = ["StructuredGaussian"]
