"""The low-rank Gaussian base: probabilistic PCA and factor analysis.

`LowRankGaussian` is 𝒩(μ, W Wᵀ + Ψ) with an isotropic or a diagonal noise
covariance Ψ, built as a `gaussx_linalg.LowRankUpdate` so its log-density and its
draws cost O(DK²) rather than O(D³).
"""

from __future__ import annotations

from typing import Literal

import equinox as eqx
import gaussx_linalg
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jaxtyping import ArrayLike, PRNGKeyArray

from gauss_flows_models._src.distributions.operator_gaussian import (
    AbstractOperatorGaussian,
)


NoiseKind = Literal["isotropic", "diagonal"]


class LowRankGaussian(AbstractOperatorGaussian):
    """𝒩(μ, W Wᵀ + Ψ): probabilistic PCA (isotropic Ψ) or factor analysis (diagonal Ψ).

        Σ = W Wᵀ + Ψ,   Ψ = diag(ψ),   ψ = exp(2 log s) + ε,   x = μ + W z + Ψ^½ η

    with the loading W ∈ ℝ^(D×K), K ≤ D, the noise scale s (one scalar for
    ``noise="isotropic"``, so ψ = σ² 1 with σ = s; one per dimension for
    ``noise="diagonal"``), the floor ε, and z ∈ ℝᴷ, η ∈ ℝᴰ standard normal.
    Σ is a `gaussx_linalg.LowRankUpdate` of a diagonal base, so
    `gaussx_infer.gaussian_log_prob` evaluates it by the Woodbury identity and the
    matrix-determinant lemma with the K × K capacitance M = I + Wᵀ Ψ⁻¹ W,

        Σ⁻¹ = Ψ⁻¹ − Ψ⁻¹ W M⁻¹ Wᵀ Ψ⁻¹,   log det Σ = ∑ᵢ log ψᵢ + log det M,

    at O(DK² + K³) cost, and `gaussx_infer.sample_mvn` draws it at O(DK).

    Use as a flow base when the Gaussianized target has approximately
    low-rank correlation in ``D`` dimensions.

    Args:
        key: JAX random key used to initialise ``W``.
        event_shape: Shape of a single sample ``(D,)``. 1-D only.
        rank: Rank ``K`` of the loading ``W`` (``1 ≤ K ≤ D``).
        noise: ``"isotropic"`` (one noise scale, probabilistic PCA) or
            ``"diagonal"`` (one per dimension, factor analysis). Defaults to
            ``"isotropic"``.
        loc: Mean μ. A scalar is broadcast to shape ``(D,)``. Defaults to
            ``0.0``.
        log_noise_scale_init: Initial value of every log s. Defaults to
            ``0.0`` (unit noise variance).
        W_init_scale: Standard deviation of the Gaussian that initialises
            ``W``. Defaults to ``0.1``.
        eps: Floor ε added to the noise variance ψ, so Ψ stays invertible
            when log s drifts very negative in training. Defaults to
            ``1e-12``.

    Raises:
        ValueError: If ``event_shape`` is not 1-D, ``rank`` is outside
            ``[1, D]``, ``noise`` is not one of the two kinds, or ``eps`` is
            negative.

    Shape:
        - log_prob: ``(D,)`` → scalar    (batch via vmap / leading axes)
        - sample:   ``(key, sample_shape)`` → ``(*sample_shape, D)``
        - covariance_operator: → a D × D `gaussx_linalg.LowRankUpdate`
        - covariance: → ``(D, D)``

    Examples:
        Probabilistic PCA, x ~ 𝒩(μ, W Wᵀ + σ² I):

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_models.distributions import LowRankGaussian
        >>> pca_base = LowRankGaussian(jr.key(0), event_shape=(50,), rank=5)
        >>> pca_base.sample(jr.key(1), (8,)).shape
        (8, 50)

        Factor analysis, x ~ 𝒩(μ, W Wᵀ + diag(ψ)):

        >>> fa_base = LowRankGaussian(
        ...     jr.key(1), event_shape=(50,), rank=5, noise="diagonal"
        ... )
        >>> fa_base.log_noise_scale.shape
        (50,)
        >>> fa_base.log_prob(jnp.zeros(50)).shape
        ()

        As the base of a Gaussianization flow:

        >>> from gauss_flows_models.flows import gaussianization_flow
        >>> base = LowRankGaussian(jr.key(2), event_shape=(4,), rank=2)
        >>> flow = gaussianization_flow(jr.key(3), n_dims=4, n_layers=2, base_dist=base)
        >>> flow.sample(jr.key(4), (8,)).shape
        (8, 4)

    References:
        Tipping, M. E. and Bishop, C. M. (1999). Probabilistic principal
        component analysis. *Journal of the Royal Statistical Society:
        Series B*, 61(3), 611–622.
    """

    loc: Array
    W: Array
    log_noise_scale: Array
    shape: tuple[int, ...]
    noise: NoiseKind = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKeyArray,
        event_shape: tuple[int, ...],
        rank: int,
        *,
        noise: NoiseKind = "isotropic",
        loc: ArrayLike = 0.0,
        log_noise_scale_init: float = 0.0,
        W_init_scale: float = 0.1,
        eps: float = 1e-12,
    ):
        if len(event_shape) != 1:
            raise ValueError(
                f"LowRankGaussian only supports 1D event shapes, got {event_shape}."
            )
        event_size = event_shape[0]
        if not 1 <= rank <= event_size:
            raise ValueError(f"rank must be in [1, {event_size}], got {rank}.")
        if noise not in ("isotropic", "diagonal"):
            raise ValueError(f"noise must be 'isotropic' or 'diagonal', got {noise!r}.")
        if eps < 0:
            raise ValueError(f"eps must be non-negative, got {eps}.")
        noise_size = 1 if noise == "isotropic" else event_size
        self.loc = jnp.broadcast_to(jnp.asarray(loc, dtype=float), event_shape)
        self.W = jr.normal(key, (event_size, rank)) * W_init_scale
        self.log_noise_scale = jnp.full((noise_size,), log_noise_scale_init)
        self.shape = event_shape
        self.noise = noise
        self.eps = eps

    def _noise_variance(self) -> Array:
        """The noise variances ψ, shape ``(D,)``, floored at ε."""
        # ψ = exp(2 log s) + ε, broadcast (P,) → (D,)
        variance = jnp.exp(2.0 * self.log_noise_scale) + self.eps
        return jnp.broadcast_to(variance, self.shape)

    def covariance_operator(self) -> gaussx_linalg.LowRankUpdate:
        """The covariance Σ = Ψ + W Wᵀ as a `gaussx_linalg.LowRankUpdate`.

        Returns:
            ``gaussx_linalg.low_rank_plus_diag(ψ, W, psd=True)``.
        """
        # Σ = diag(ψ) + W Wᵀ
        return gaussx_linalg.low_rank_plus_diag(
            self._noise_variance(), self.W, psd=True
        )

    def covariance(self) -> Array:
        """The dense covariance W Wᵀ + Ψ, for tests and small ``D``.

        Returns:
            The ``(D, D)`` matrix Σ.
        """
        return self.covariance_operator().as_matrix()


__all__ = ["LowRankGaussian", "NoiseKind"]
