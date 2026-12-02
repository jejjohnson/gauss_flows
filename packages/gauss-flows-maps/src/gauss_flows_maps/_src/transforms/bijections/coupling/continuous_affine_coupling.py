"""Continuous-time affine coupling layer."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax.nn as jnn
import jax.numpy as jnp
import jax.random as jr
from flowjax.bijections import AbstractBijection
from jax import Array
from jaxtyping import ArrayLike, PRNGKeyArray

from gauss_flows_maps._src.conditioners import (
    AffineModulation,
    _flow_modulation,
    _FlowScaleMap,
)
from gauss_flows_maps._src.conditioning import (
    time_control_cond_shape,
    unpack_time_control,
)
from gauss_flows_maps._src.nn import TimeFourier


_TimeGate = Callable[[ArrayLike], Array]


class ContinuousAffineCoupling(AbstractBijection):
    """Time-gated affine coupling with optional control conditioning.

    For an input split into passive and active halves, this layer computes

    ``y_active = x_active · exp(g(t) · log γ(x_passive, c)) + g(t) · β(x_passive, c)``

    where ``(γ, log γ, β)`` come from the shared
    `gauss_flows_maps.conditioning.AffineModulation` applied to
    ``[x_passive, c]``, and ``g(0) = 0`` by construction, so the whole bijection
    is exactly the identity at ``t = 0``. The modulation's readout starts at zero
    weight and bias ``(0, r₀)``, so ``log γ = 0`` and ``β = 0`` for every input
    and the layer also starts as the identity at every ``t``.

    A single layer leaves the passive half ``x[:dim // 2]`` untouched. To
    transform every dimension, stack multiple layers with alternating masks
    (e.g. via ``flowjax.bijections.Chain`` combined with ``Flip`` / ``Permute``).

    Args:
        key: PRNG key for the modulation and the default time gate.
        shape: Event shape ``(dim,)``.
        control_dim: Size of the optional control vector ``c``.
        nn_width: Width of the modulation's trunk.
        nn_depth: Number of trunk layers; ``0`` reads ``γ`` and ``β`` linearly
            from ``[x_passive, c]``.
        activation: Activation after each trunk layer.
        readout_scale: Factor on the readout's default weight; the default ``0``
            makes the layer exactly the identity at init.
        scale_map: The positive scale map ``σ`` of `AffineModulation`, a map of
            `gauss_flows_maps.reparam` or one of ``"exp"`` (default),
            ``"softplus"`` and ``"one_plus_tanh"``.
        modulation: A pre-built `AffineModulation` from
            ``dim // 2 + control_dim`` inputs to ``dim - dim // 2`` features; it
            replaces the arguments from ``nn_width`` to ``scale_map``.
        time_net: Optional pre-built gate ``g`` with ``g(0) = 0``. Any
            ``equinox.Module`` with a scalar-in / scalar-out ``__call__`` works
            — see `gauss_flows.TimeFourier`, `gauss_flows.TimeTanh`,
            `gauss_flows.TimeIdentity`. When ``None``, a
            `gauss_flows.TimeFourier` gate is built with
            ``embedding_dim=time_embedding_dim``.
        time_embedding_dim: Number of Fourier features used by the default
            `gauss_flows.TimeFourier` gate. Ignored when ``time_net`` is
            provided.

    Raises:
        ValueError: If ``shape`` is not 1D, ``dim < 2``, ``control_dim`` is
            negative, ``scale_map`` is ``"identity"``, or ``modulation`` has the
            wrong sizes.

    Shape:
        - transform_and_log_det: (dim,) → (dim,), scalar log_det
        - inverse_and_log_det:   (dim,) → (dim,), scalar log_det
        (always takes a ``condition`` of shape ``(1 + control_dim,)`` packed as
        ``[t, c]`` via `gauss_flows.pack_time_control`)

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_maps.bijections import ContinuousAffineCoupling
        >>> from gauss_flows_maps.conditioning import pack_time_control
        >>> bij = ContinuousAffineCoupling(jr.key(0), shape=(4,), control_dim=2)
        >>> x = jr.normal(jr.key(1), (4,))
        >>> condition = pack_time_control(0.5, jnp.array([1.0, -1.0]))
        >>> y, log_det = bij.transform_and_log_det(x, condition)
        >>> x_rec, log_det_inv = bij.inverse_and_log_det(y, condition)
        >>> assert jnp.allclose(x, x_rec)
        >>> assert jnp.allclose(log_det + log_det_inv, 0.0)
    """

    shape: tuple[int, ...]
    cond_shape: tuple[int, ...]
    control_dim: int = eqx.field(static=True)
    untransformed_dim: int = eqx.field(static=True)
    modulation: AffineModulation
    time_net: _TimeGate

    def __init__(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        *,
        control_dim: int = 0,
        nn_width: int = 64,
        nn_depth: int = 2,
        activation: Callable[[Array], Array] = jnn.relu,
        readout_scale: float = 0.0,
        scale_map: _FlowScaleMap = "exp",
        modulation: AffineModulation | None = None,
        time_net: _TimeGate | None = None,
        time_embedding_dim: int = 16,
    ):
        if len(shape) != 1:
            raise ValueError("ContinuousAffineCoupling only supports 1D inputs.")
        if shape[0] < 2:
            raise ValueError("ContinuousAffineCoupling requires at least 2 dimensions.")
        if control_dim < 0:
            raise ValueError(f"control_dim must be non-negative; got {control_dim}.")

        dim = shape[0]
        transformed_dim = dim - dim // 2
        self.shape = shape
        self.cond_shape = time_control_cond_shape(control_dim)
        self.control_dim = control_dim
        self.untransformed_dim = dim // 2

        key_nn, key_time = jr.split(key)
        self.modulation = _flow_modulation(
            key_nn,
            num_features=transformed_dim,
            cond_dim=self.untransformed_dim + control_dim,
            nn_width=nn_width,
            nn_depth=nn_depth,
            activation=activation,
            readout_scale=readout_scale,
            scale_map=scale_map,
            modulation=modulation,
        )
        self.time_net = (
            TimeFourier(key_time, embedding_dim=time_embedding_dim)
            if time_net is None
            else time_net
        )

    def _gated_active_params(
        self,
        passive: Array,
        condition: ArrayLike | None,
        *,
        dtype,
    ) -> tuple[Array, Array]:
        if condition is None:
            raise ValueError(
                "ContinuousAffineCoupling requires a packed condition. "
                "Use pack_time_control(t, control)."
            )

        condition = jnp.asarray(condition, dtype=dtype)
        t, control = unpack_time_control(condition, self.control_dim)
        gate = jnp.asarray(self.time_net(t), dtype=dtype)

        nn_input = passive if control is None else jnp.concatenate((passive, control))
        _gamma, log_gamma, beta = self.modulation.modulation(nn_input)
        # (shift, log-scale) = g(t) · (β, log gamma)
        return gate * beta, gate * log_gamma

    def transform_and_log_det(
        self,
        x: ArrayLike,
        condition: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Forward map ``x → y`` and its scalar log-determinant.

        Args:
            x: Single event of shape ``(dim,)``.
            condition: Packed ``[t, c]`` of shape ``(1 + control_dim,)`` (build
                it with `gauss_flows.pack_time_control`). Required.

        Returns:
            Tuple ``(y, log_det)`` with ``y`` of shape ``(dim,)`` and a scalar
            ``log_det``.

        Raises:
            ValueError: If ``condition`` is ``None``.
        """
        x = jnp.asarray(x)
        passive = x[: self.untransformed_dim]
        active = x[self.untransformed_dim :]
        shift, log_scale = self._gated_active_params(passive, condition, dtype=x.dtype)
        active_y = active * jnp.exp(log_scale) + shift
        y = jnp.concatenate((passive, active_y))
        log_det = jnp.sum(log_scale)
        return y, log_det

    def inverse_and_log_det(
        self,
        y: ArrayLike,
        condition: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Inverse map ``y → x`` and its scalar log-determinant.

        Args:
            y: Single event of shape ``(dim,)``.
            condition: Packed ``[t, c]`` of shape ``(1 + control_dim,)`` (build
                it with `gauss_flows.pack_time_control`). Required.

        Returns:
            Tuple ``(x, log_det)`` with ``x`` of shape ``(dim,)`` and a scalar
            ``log_det``.

        Raises:
            ValueError: If ``condition`` is ``None``.
        """
        y = jnp.asarray(y)
        passive = y[: self.untransformed_dim]
        active_y = y[self.untransformed_dim :]
        shift, log_scale = self._gated_active_params(passive, condition, dtype=y.dtype)
        active_x = (active_y - shift) * jnp.exp(-log_scale)
        x = jnp.concatenate((passive, active_x))
        log_det = -jnp.sum(log_scale)
        return x, log_det


__all__ = ["ContinuousAffineCoupling"]
