"""Context-amortised affine modulation around any bijection (FiLM-style)."""

from __future__ import annotations

from collections.abc import Callable

import jax.nn as jnn
import jax.numpy as jnp
from flowjax.bijections import AbstractBijection
from jax import Array
from jaxtyping import ArrayLike, PRNGKeyArray

from gauss_flows_maps._src.conditioners import (
    AffineModulation,
    _flow_modulation,
    _FlowScaleMap,
)


class Conditioner(AbstractBijection):
    """Wrap an unconditional bijection with a context-amortised affine modulation.

    For an unconditional bijection `f` and a context `c`, the layer computes

        y = γ(c) ⊙ f(x) + β(c),   log |det ∂y/∂x| = log |det ∂f/∂x| + Σᵢ log γᵢ(c),

    where `(γ, log γ, β) = modulation.modulation(c)` come from the shared
    `AffineModulation` of `gauss_flows_maps.conditioning`. Its readout starts at
    zero weight and bias `(0, r₀)`, so `γ = 1` and `β = 0` for every `c` and the
    layer starts as `f` itself.

    Use this for transforms that cannot take a condition (rotations,
    normalisations, fixed orthogonal layers). Coupling layers and other transforms
    that take a condition natively get `cond_dim` directly instead.

    Args:
        key: PRNG key for the modulation's init; unused with a pre-built
            `modulation`.
        inner: Any bijection whose `cond_shape` is `None`, with a 1-D shape.
        cond_dim: Context size `K`.
        nn_width: Width of the modulation's trunk.
        nn_depth: Number of trunk layers; `0` reads `γ` and `β` linearly from `c`.
        activation: Activation after each trunk layer.
        readout_scale: Factor on the readout's default weight; the default `0`
            makes the layer exactly `f` at init for every `c`.
        scale_map: The positive scale map `σ` of `AffineModulation`, a map of
            `gauss_flows_maps.reparam` or one of `"exp"` (default, `γ = eʳ`),
            `"softplus"` and `"one_plus_tanh"`.
        modulation: A pre-built `AffineModulation` from `K` inputs to
            `inner.shape[0]` features; it replaces the arguments from `nn_width`
            to `scale_map`.

    Raises:
        ValueError: If `inner` is conditional or not 1-D, if `cond_dim` is not
            positive, if `scale_map` is `"identity"`, or if `modulation` has the
            wrong sizes.

    Shape:
        `transform_and_log_det`: `x` `(D,)` and `condition` `(K,)` to `y` `(D,)`
        and a scalar log-determinant; `inverse_and_log_det` the same in reverse.

    Examples:
        At init the layer equals its inner bijection for every context:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_maps.conditioning import Conditioner
        >>> from gauss_flows_maps.bijections import OrthogonalRotation
        >>> rot = OrthogonalRotation(shape=(4,))
        >>> bij = Conditioner(jr.key(1), inner=rot, cond_dim=2)
        >>> x = jr.normal(jr.key(2), (4,))
        >>> y, log_det = bij.transform_and_log_det(x, jnp.array([0.5, -0.5]))
        >>> bool(jnp.allclose(y, rot.transform(x)))
        True

        Round trip with a small non-zero readout and a bounded scale:

        >>> bij = Conditioner(
        ...     jr.key(1), inner=rot, cond_dim=2, readout_scale=1e-2,
        ...     scale_map="one_plus_tanh",
        ... )
        >>> y, log_det = bij.transform_and_log_det(x, jnp.array([0.5, -0.5]))
        >>> x_rec, log_det_inv = bij.inverse_and_log_det(y, jnp.array([0.5, -0.5]))
        >>> bool(jnp.allclose(x, x_rec, atol=1e-5))
        True
    """

    shape: tuple[int, ...]
    cond_shape: tuple[int, ...]
    inner: AbstractBijection
    modulation: AffineModulation

    def __init__(
        self,
        key: PRNGKeyArray,
        *,
        inner: AbstractBijection,
        cond_dim: int,
        nn_width: int = 64,
        nn_depth: int = 2,
        activation: Callable[[Array], Array] = jnn.tanh,
        readout_scale: float = 0.0,
        scale_map: _FlowScaleMap = "exp",
        modulation: AffineModulation | None = None,
    ):
        if inner.cond_shape is not None:
            raise ValueError(
                "Conditioner wraps strictly unconditional bijections "
                f"(inner.cond_shape must be None); got "
                f"inner.cond_shape={inner.cond_shape}. For transforms that "
                "natively accept a condition, pass cond_dim directly rather "
                "than wrapping in Conditioner."
            )
        if len(inner.shape) != 1:
            raise ValueError(
                "Conditioner only supports 1D inner event shapes; got "
                f"inner.shape={inner.shape}."
            )
        if cond_dim < 1:
            raise ValueError(f"cond_dim must be a positive int; got {cond_dim}.")

        self.shape = inner.shape
        self.cond_shape = (cond_dim,)
        self.inner = inner
        self.modulation = _flow_modulation(
            key,
            num_features=inner.shape[0],
            cond_dim=cond_dim,
            nn_width=nn_width,
            nn_depth=nn_depth,
            activation=activation,
            readout_scale=readout_scale,
            scale_map=scale_map,
            modulation=modulation,
        )

    def transform_and_log_det(
        self,
        x: ArrayLike,
        condition: ArrayLike,
    ) -> tuple[Array, Array]:
        x = jnp.asarray(x)
        y_inner, log_det_inner = self.inner.transform_and_log_det(x)
        context = jnp.asarray(condition, dtype=x.dtype)
        gamma, log_gamma, beta = self.modulation.modulation(context)
        # y = gamma ⊙ f(x) + β
        y = gamma * y_inner + beta
        # log |det ∂y/∂x| = log |det ∂f/∂x| + Σ log gamma
        return y, log_det_inner + jnp.sum(log_gamma)

    def inverse_and_log_det(
        self,
        y: ArrayLike,
        condition: ArrayLike,
    ) -> tuple[Array, Array]:
        y = jnp.asarray(y)
        context = jnp.asarray(condition, dtype=y.dtype)
        gamma, log_gamma, beta = self.modulation.modulation(context)
        # f(x) = (y - β) / gamma
        y_inner = (y - beta) / gamma
        x, log_det_inner_inv = self.inner.inverse_and_log_det(y_inner)
        return x, log_det_inner_inv - jnp.sum(log_gamma)


__all__ = ["Conditioner"]
