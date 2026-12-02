"""Diagonal Gaussian base distribution amortised by the shared affine modulation."""

from __future__ import annotations

from collections.abc import Callable

import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
from flowjax.distributions import AbstractDistribution
from gauss_flows_maps._src.conditioners import (
    AffineModulation,
    _flow_modulation,
    _FlowScaleMap,
)
from jax import Array
from jaxtyping import PRNGKeyArray


_LOG_2PI = jnp.log(2.0 * jnp.pi)


class ConditionalDiagGaussian(AbstractDistribution):
    """Diagonal Gaussian whose location and scale are an affine modulation of noise.

    A draw is standard normal noise modulated by the context `c`,

        x = β(c) + γ(c) ⊙ ε,   ε ~ 𝒩(0, I),

    so by change of variables

        log p(x | c) = Σᵢ [log 𝒩((xᵢ − βᵢ(c)) / γᵢ(c); 0, 1) − log γᵢ(c)],

    where `(γ, log γ, β) = modulation.modulation(c)` come from the shared
    `gauss_flows_maps.conditioning.AffineModulation`. Its readout starts at zero
    weight and bias `(0, r₀)`, so `γ = 1` and `β = 0` for every `c` and the
    distribution starts as `𝒩(0, I)`.

    Args:
        key: PRNG key for the modulation's init; unused with a pre-built
            `modulation`.
        event_shape: Single-event shape `(D,)`. 1-D only.
        cond_dim: Context size `K`.
        nn_width: Width of the modulation's trunk.
        nn_depth: Number of trunk layers; `0` reads `γ` and `β` linearly from `c`.
        activation: Activation after each trunk layer.
        readout_scale: Factor on the readout's default weight; the default `0`
            makes the distribution exactly `𝒩(0, I)` at init for every `c`.
        scale_map: The positive scale map `σ` of `AffineModulation`, a map of
            `gauss_flows_maps.reparam` or one of `"exp"` (default, `γ = eʳ`),
            `"softplus"` and `"one_plus_tanh"`.
        modulation: A pre-built `AffineModulation` from `K` inputs to `D`
            features; it replaces the arguments from `nn_width` to `scale_map`.

    Raises:
        ValueError: If `event_shape` is not 1-D with a positive size, if
            `cond_dim` is not positive, if `scale_map` is `"identity"`, or if
            `modulation` has the wrong sizes.

    Shape:
        `sample`: `condition` `(K,)` to `x` `(D,)`.
        `log_prob`: `x` `(D,)` and `condition` `(K,)` to a scalar.

    Examples:
        At init the log-density is the standard normal's for every context:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from flowjax.distributions import StandardNormal
        >>> from gauss_flows_models.distributions import ConditionalDiagGaussian
        >>> base = ConditionalDiagGaussian(jr.key(0), event_shape=(3,), cond_dim=2)
        >>> cond = jnp.array([0.5, -0.5])
        >>> x = base.sample(jr.key(1), condition=cond)
        >>> x.shape
        (3,)
        >>> bool(jnp.allclose(base.log_prob(x, cond), StandardNormal((3,)).log_prob(x)))
        True

        A batch of contexts, with a bounded scale and a linear readout:

        >>> base = ConditionalDiagGaussian(
        ...     jr.key(0), event_shape=(3,), cond_dim=2, nn_depth=0,
        ...     scale_map="one_plus_tanh",
        ... )
        >>> base.log_prob(jnp.zeros((5, 3)), condition=jnp.ones((5, 2))).shape
        (5,)
    """

    shape: tuple[int, ...]
    cond_shape: tuple[int, ...]
    modulation: AffineModulation

    def __init__(
        self,
        key: PRNGKeyArray,
        *,
        event_shape: tuple[int, ...],
        cond_dim: int,
        nn_width: int = 64,
        nn_depth: int = 2,
        activation: Callable[[Array], Array] = jnn.tanh,
        readout_scale: float = 0.0,
        scale_map: _FlowScaleMap = "exp",
        modulation: AffineModulation | None = None,
    ):
        if len(event_shape) != 1:
            raise ValueError(
                "ConditionalDiagGaussian only supports 1D event shapes; "
                f"got {event_shape}."
            )
        if event_shape[0] < 1:
            raise ValueError(
                f"event_shape must have a positive dimension; got {event_shape}."
            )
        if cond_dim < 1:
            raise ValueError(f"cond_dim must be a positive int; got {cond_dim}.")

        self.shape = event_shape
        self.cond_shape = (cond_dim,)
        self.modulation = _flow_modulation(
            key,
            num_features=event_shape[0],
            cond_dim=cond_dim,
            nn_width=nn_width,
            nn_depth=nn_depth,
            activation=activation,
            readout_scale=readout_scale,
            scale_map=scale_map,
            modulation=modulation,
        )

    def _sample(self, key: PRNGKeyArray, condition: Array) -> Array:
        gamma, _log_gamma, beta = self.modulation.modulation(condition)
        noise = jr.normal(key, self.shape, dtype=beta.dtype)
        # x = β + gamma ⊙ ε
        return beta + gamma * noise

    def _log_prob(self, x: Array, condition: Array) -> Array:
        gamma, log_gamma, beta = self.modulation.modulation(condition)
        # ε = (x - β) / gamma
        noise = (x - beta) / gamma
        # log p = Σ [-½ (ε² + log 2π) - log gamma]
        return jnp.sum(-0.5 * (noise * noise + _LOG_2PI) - log_gamma)


__all__ = ["ConditionalDiagGaussian"]
