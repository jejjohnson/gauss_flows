"""The base of the Gaussians whose covariance is a lineax operator.

`AbstractOperatorGaussian` owns the two gaussx calls, the log-density and the
draw, so each subclass only builds its covariance operator Σ.
"""

from __future__ import annotations

import abc
import math
from typing import ClassVar

import gaussx_infer
import lineax as lx
import paramax
from flowjax.distributions import AbstractDistribution
from jax import Array
from jaxtyping import ArrayLike, PRNGKeyArray


class AbstractOperatorGaussian(AbstractDistribution):
    """𝒩(μ, Σ) with Σ a lineax operator that the subclass builds.

        log p(x) = −½ (D log 2π + log det Σ + (x − μ)ᵀ Σ⁻¹ (x − μ)),   x = μ + L z

    with z ~ 𝒩(0, I) and L Lᵀ = Σ. The log-density is
    `gaussx_infer.gaussian_log_prob` and the draw `gaussx_infer.sample_mvn`, so the
    solve, the log-determinant and the factor L are chosen by the structure of Σ
    (a low-rank update, a Kronecker product, a block-tridiagonal band, …).

    The base holds the mean ``loc`` (μ, shape ``(D,)``); a subclass declares
    ``shape`` (``(D,)``) and implements `covariance_operator`. The base is
    unconditional (``cond_shape`` is ``None``).

    Shape:
        - log_prob: ``(D,)`` → scalar    (batch via vmap / leading axes)
        - sample:   ``(key, sample_shape)`` → ``(*sample_shape, D)``

    Examples:
        A subclass needs only the mean, the event shape and Σ:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from gauss_flows_models.distributions import AbstractOperatorGaussian
        >>> class DiagonalGaussian(AbstractOperatorGaussian):
        ...     variance: jnp.ndarray
        ...     shape: tuple[int, ...]
        ...     def covariance_operator(self):
        ...         return lx.DiagonalLinearOperator(self.variance)
        >>> dist = DiagonalGaussian(jnp.zeros(3), jnp.ones(3), (3,))
        >>> round(float(dist.log_prob(jnp.zeros(3))), 4)
        -2.7568
    """

    loc: Array
    cond_shape: ClassVar[None] = None

    @abc.abstractmethod
    def covariance_operator(self) -> lx.AbstractLinearOperator:
        """The covariance Σ as a D × D lineax operator.

        Returns:
            The operator Σ; its structure decides gaussx's solve,
            log-determinant and sampling factor.
        """

    def _log_prob(self, x: Array, condition: Array | None = None) -> Array:
        # log N(x; μ, Σ), solve and log det Σ by the structure of Σ
        return gaussx_infer.gaussian_log_prob(self.loc, self.covariance_operator(), x)

    def sample(
        self,
        key: PRNGKeyArray,
        sample_shape: tuple[int, ...] = (),
        condition: ArrayLike | None = None,
    ) -> Array:
        """Draw ``sample_shape`` events in one `gaussx_infer.sample_mvn` call.

        FlowJax's `sample` maps `_sample` over one key per event with
        ``jax.vmap``; one call with ``num_samples`` instead lets gaussx factor Σ
        once and keeps its structure-or-fallback choices unbatched, so a
        fallback it guards with ``lax.cond`` is not evaluated for every draw.

        Args:
            key: JAX random key.
            sample_shape: Leading shape of the draws. Defaults to ``()``.
            condition: Unused; the distribution is unconditional.

        Returns:
            Draws of shape ``(*sample_shape, D)``.
        """
        self = paramax.unwrap(self)
        num_samples = math.prod(sample_shape)
        # (max(S, 1), D), with S = ∏ sample_shape
        draws = gaussx_infer.sample_mvn(
            self.loc,
            self.covariance_operator(),
            key=key,
            num_samples=max(num_samples, 1),
        )
        # (S, D) → (*sample_shape, D)
        return draws[:num_samples].reshape(*sample_shape, *self.shape)

    def _sample(self, key: PRNGKeyArray, condition: Array | None = None) -> Array:
        # x = μ + L z with L Lᵀ = Σ chosen by structure; (1, D) → (D,)
        draws = gaussx_infer.sample_mvn(self.loc, self.covariance_operator(), key=key)
        return draws[0]


__all__ = ["AbstractOperatorGaussian"]
