"""Trainable Gaussian mixture base distribution.

Natural companion to `MixtureGaussianCDF` (the marginal transform):
provides a joint multi-modal base for Gaussianization pipelines on targets
that are multi-modal or fat-tailed.
"""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.stats as jstats
import lineax as lx
import paramax
from flowjax.distributions import AbstractDistribution
from gauss_flows_maps.reparam import (
    AbstractReparametrisation,
    CholeskyFactor,
    Reparametrised,
    Simplex,
)
from jax import Array
from jax.scipy.special import logsumexp
from jaxtyping import ArrayLike, PRNGKeyArray


class _Stacked(eqx.Module):
    """Apply a reparametrisation to each of K stacked raw vectors.

    ``__call__`` maps ``(K, ...)`` to ``(K, ...)`` by vmapping the map's
    ``forward`` over the leading axis. It holds only the map, whose fields are
    static, so two mixtures built alike have equal pytree structures.
    """

    reparam: AbstractReparametrisation

    def __call__(self, u: Array) -> Array:
        return jax.vmap(self.reparam.forward)(u)

    def leaf(self, values: Array) -> paramax.Parameterize:
        """Store K constrained values as one leaf of their K raw pre-images.

        Each value goes through the map's own ``parameter``, so it is checked
        like a single one is.
        """
        leaves = [self.reparam.parameter(value) for value in values]
        raw = jnp.stack([leaf.args[0] for leaf in leaves])
        return paramax.Parameterize(self, raw)


def _scale_leaf(values: Array, *, diagonal: bool) -> paramax.Parameterize:
    """The ``scale_tril`` leaf of K scales ``(K, D)`` or factors ``(K, D, D)``."""
    exp = Reparametrised("exp")
    if diagonal:
        return _Stacked(exp).leaf(values)
    return _Stacked(CholeskyFactor(dim=values.shape[-1], diagonal=exp)).leaf(values)


def _weights_leaf(weights: Array) -> paramax.Parameterize | paramax.NonTrainable:
    """The ``weights`` leaf of K weights on the simplex; constant for K = 1."""
    if weights.shape[0] == 1:
        # a simplex of one point has nothing to train
        return paramax.NonTrainable(jnp.ones((1,)))
    return Simplex(size=weights.shape[0]).parameter(weights)


class GaussianMixture(AbstractDistribution):
    """Trainable multivariate Gaussian-mixture base distribution.

    Parameterises a ``K``-component mixture of ``D``-dimensional Gaussians
    with trainable component means, scales, and weights. The density is
    ``p(x) = ∑ₖ wₖ · N(x; locₖ, Σₖ)`` with mixing weights ``w`` on the open
    simplex. Two covariance parameterisations are supported: a diagonal one
    (one scale per component per dim) and a full-covariance one (a
    per-component lower-triangular Cholesky factor ``Σₖ = Lₖ Lₖᵀ``).

    Both are stored as `paramax.Parameterize` leaves of the maps in
    `gauss_flows_maps.reparam`, and ``paramax.unwrap`` turns each into its
    constrained value:

    - ``weights``: a `Simplex` leaf, ``w = softmax([u, 0])`` with ``u`` of
      shape ``(K − 1,)``, so the weights have exactly ``K − 1`` degrees of
      freedom. With ``K = 1`` there is nothing to train and ``weights`` is the
      constant ``[1]``.
    - ``scale_tril``, full covariance: a `CholeskyFactor` leaf with an ``exp``
      diagonal, ``(K, D, D)`` unwrapped from ``(K, D(D + 1)/2)`` raw values.
    - ``scale_tril``, diagonal: a ``Reparametrised("exp")`` leaf, the ``(K, D)``
      scales unwrapped from their ``(K, D)`` logarithms.

    Use as a flow base when the Gaussianized target is multi-modal or
    fat-tailed — the natural companion to `MixtureGaussianCDF`,
    the per-dimension marginal transform.

    To start from fitted means, covariances and weights, use `from_fitted`,
    which stores each through the map's ``parameter`` (so it is checked and
    inverted): for ``diagonal=False``, pass the Cholesky factors of the fitted
    covariances (``jnp.linalg.cholesky``), and for ``diagonal=True`` the
    fitted standard deviations.

    Args:
        key: JAX random key used to initialise the component means.
        n_components: Number of mixture components ``K``.
        event_shape: Shape of a single sample ``(D,)``. 1-D only.
        diagonal: If ``True`` (default), diagonal covariance. If ``False``,
            full covariance via a per-component lower-triangular Cholesky
            factor. Defaults to ``True``.
        loc_init_scale: Std of the Gaussian used to initialise component
            means. Defaults to ``1.0``.
        log_scale_init: Logarithm of the initial scale (resp. of the initial
            Cholesky diagonal for ``diagonal=False``). Defaults to ``0.0``
            (unit scale at init).

    Note:
        The event shape is stored as ``self.shape`` per the flowjax
        distribution contract; mixing weights are uniform at init.

    Shape:
        - log_prob: ``(D,)`` → scalar    (batch via vmap / leading axes)
        - sample:   ``(key, sample_shape)`` → ``(*sample_shape, D)``

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_models.distributions import GaussianMixture
        >>> dist = GaussianMixture(jr.key(0), n_components=3, event_shape=(2,))
        >>> dist.sample(jr.key(1), (8,)).shape
        (8, 2)
        >>> dist.log_prob(jnp.zeros(2)).shape
        ()
    """

    n_components: int = eqx.field(static=True)
    diagonal: bool = eqx.field(static=True)
    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None
    loc: Array
    # paramax.Parameterize leaves (see Reparametrised.parameter) that unwrap to
    # the component scales or Cholesky factors and to the weights; annotated
    # Array as flowjax does for its own leaves
    scale_tril: Array
    weights: Array

    def __init__(
        self,
        key: PRNGKeyArray,
        n_components: int,
        event_shape: tuple[int, ...],
        *,
        diagonal: bool = True,
        loc_init_scale: float = 1.0,
        log_scale_init: float = 0.0,
    ):
        if n_components <= 0:
            raise ValueError(f"n_components must be positive, got {n_components}.")
        if len(event_shape) != 1:
            raise ValueError("GaussianMixture only supports 1D event shapes.")
        d = event_shape[0]
        k = n_components
        self.n_components = k
        self.diagonal = diagonal
        self.shape = event_shape
        self.loc = jr.normal(key, (k, d)) * loc_init_scale
        # scale = exp(log_scale_init): the diagonal of every factor, or all scales
        scale = jnp.exp(jnp.asarray(log_scale_init))
        if diagonal:
            # (K, D) scales
            initial = jnp.full((k, d), scale)
        else:
            # (K, D, D) factors scale · I
            initial = jnp.broadcast_to(scale * jnp.eye(d), (k, d, d))
        self.scale_tril = _scale_leaf(initial, diagonal=diagonal)
        self.weights = _weights_leaf(jnp.full((k,), 1.0 / k))

    @classmethod
    def from_fitted(
        cls,
        loc: ArrayLike,
        scale_tril: ArrayLike,
        weights: ArrayLike,
        *,
        diagonal: bool = True,
    ) -> GaussianMixture:
        """Build a mixture that starts at fitted means, scales and weights.

        Args:
            loc: Component means, ``(K, D)``.
            scale_tril: For ``diagonal=True``, the component standard
                deviations ``(K, D)``, strictly positive. For
                ``diagonal=False``, the lower-triangular Cholesky factors
                ``(K, D, D)`` of the covariances, with a positive diagonal.
            weights: Mixing weights ``(K,)``, positive and summing to 1.
            diagonal: Whether the covariances are diagonal.

        Returns:
            A `GaussianMixture` whose unwrapped ``scale_tril`` and ``weights``
            are the given values.

        Raises:
            ValueError: When a value lies outside its set (the maps check it).

        Examples:
            >>> import jax.numpy as jnp
            >>> from gauss_flows_models.distributions import GaussianMixture
            >>> covariances = jnp.stack([jnp.eye(2), 2.0 * jnp.eye(2)])
            >>> dist = GaussianMixture.from_fitted(
            ...     jnp.zeros((2, 2)),
            ...     jnp.linalg.cholesky(covariances),
            ...     jnp.array([0.3, 0.7]),
            ...     diagonal=False,
            ... )
            >>> dist.log_prob(jnp.zeros(2)).shape
            ()
        """
        loc = jnp.asarray(loc)
        k, d = loc.shape
        dist = cls(jr.key(0), k, (d,), diagonal=diagonal)
        scale_leaf = _scale_leaf(jnp.asarray(scale_tril), diagonal=diagonal)
        weights_leaf = _weights_leaf(jnp.asarray(weights))
        return eqx.tree_at(
            lambda m: (m.loc, m.scale_tril, m.weights),
            dist,
            (loc, scale_leaf, weights_leaf),
        )

    def _log_prob(self, x: Array, condition: Array | None = None) -> Array:
        # wₖ, unwrapped by flowjax's log_prob
        log_weights = jnp.log(self.weights)
        if self.diagonal:
            scales = self.scale_tril
            # jstats.norm.logpdf broadcasts (D,) vs (K, D) -> (K, D); sum last axis.
            log_pdfs = jnp.sum(
                jstats.norm.logpdf(x[None, :], self.loc, scales), axis=-1
            )
        else:
            L = self.scale_tril

            def _component_logpdf(loc_k: Array, L_k: Array) -> Array:
                # Σₖ = Lₖ Lₖᵀ, tagged PSD so gaussx factors it once
                covariance = lx.MatrixLinearOperator(
                    L_k @ L_k.T, lx.positive_semidefinite_tag
                )
                # log N(x; μₖ, Σₖ)
                return gaussx_infer.gaussian_log_prob(loc_k, covariance, x)

            # (K, D), (K, D, D) → (K,)
            log_pdfs = jax.vmap(_component_logpdf)(self.loc, L)
        return logsumexp(log_weights + log_pdfs)

    def _sample(self, key: PRNGKeyArray, condition: Array | None = None) -> Array:
        k_comp, k_normal = jr.split(key)
        component = jr.choice(k_comp, self.n_components, p=self.weights)
        z = jr.normal(k_normal, self.shape)
        if self.diagonal:
            return self.loc[component] + self.scale_tril[component] * z
        return self.loc[component] + self.scale_tril[component] @ z
