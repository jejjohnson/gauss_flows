"""Closed-form linear neural flow via a matrix exponential."""

from __future__ import annotations

from collections.abc import Callable

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.random as jr
from flowjax.bijections import AbstractBijection
from jax import Array
from jaxtyping import ArrayLike, PRNGKeyArray

from gauss_flows_maps._src.conditioning import (
    time_control_cond_shape,
    unpack_time_control,
)
from gauss_flows_maps._src.nn import TimeIdentity


_TimeGate = Callable[[ArrayLike], Array]

# exp(A) x in steps of a Taylor polynomial of this degree. Its backward error is
# below float64 rounding while the 1-norm of one step's matrix is at most the
# bound (Al-Mohy and Higham 2011, Table 3.1, m = 30).
_TAYLOR_DEGREE = 30
_STEP_NORM = 3.5
_MAX_STEPS = 4096


def _expm_action(W: Array, t: Array, x: Array) -> Array:
    """``exp(t W) x`` from products with ``W`` only, never forming the exponential.

    Args:
        W: Square matrix, shape ``(D, D)``.
        t: Scalar time.
        x: Vector, shape ``(D,)``.

    Returns:
        ``exp(t W) x``, shape ``(D,)``; NaN beyond ``_MAX_STEPS`` steps.
    """
    x = x.astype(jnp.result_type(W, t, x))
    norm = jax.lax.stop_gradient(jnp.abs(t) * jnp.max(jnp.sum(jnp.abs(W), axis=0)))
    num_steps = jnp.maximum(jnp.ceil(norm / _STEP_NORM), 1.0)
    step = t / num_steps

    @jax.checkpoint
    def taylor(v: Array) -> Array:
        def body(carry, k):
            term, total = carry
            term = (step / k) * (W @ term)  # (step W)^k v / k!
            return (term, total + term), None

        degrees = jnp.arange(1, _TAYLOR_DEGREE + 1, dtype=v.dtype)
        (_, total), _ = jax.lax.scan(body, (v, v), degrees)
        return total

    # reverse mode through a data-dependent number of steps, with recomputation
    _, y = eqxi.while_loop(
        lambda state: state[0] < num_steps,
        lambda state: (state[0] + 1.0, taylor(state[1])),
        (jnp.zeros_like(num_steps), x),
        max_steps=_MAX_STEPS,
        kind="bounded",
        base=16,
    )
    return y * jnp.where(num_steps <= _MAX_STEPS, 1.0, jnp.nan)


class MatrixExponential(AbstractBijection):
    """Closed-form linear neural flow parameterised by ``exp(W · t)``.

    Computes

    ``y = exp(W · t) · x + h(t) · b``

    with exact log-determinant

    ``log |det ∂y/∂x| = t · tr(W)``.

    The map is exactly the identity at ``t = 0`` because ``exp(0) = I`` and the
    default time gate satisfies ``h(0) = 0``.

    Only products with ``W`` are taken, so a batch with a different ``t`` per
    row needs no ``(dim, dim)`` matrix per row. The number of products grows
    with ``|t|`` times the 1-norm of ``W``; above 14,336 the result is NaN.

    Args:
        key: PRNG key for parameter initialisation.
        shape: Event shape ``(dim,)``.
        w_init_scale: Standard deviation used to initialise ``W`` and ``b``.
        use_bias: If ``False``, drop the ``h(t) · b`` term.
        time_bias_net: Optional scalar time gate ``h`` with ``h(0) = 0``.
            Defaults to `gauss_flows.TimeIdentity` when ``use_bias=True``.

    Shape:
        - Input ``x``: ``(dim,)``
        - Condition: packed time ``(1,)`` from `gauss_flows.pack_time_control`
        - Output ``y``: ``(dim,)``
        - ``log_det``: scalar ``()``

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_maps.bijections import MatrixExponential
        >>> from gauss_flows_maps.conditioning import pack_time_control
        >>> bij = MatrixExponential(jr.key(0), shape=(3,))
        >>> x = jnp.array([1.0, -1.0, 0.5])
        >>> y, log_det = bij.transform_and_log_det(x, pack_time_control(0.25))
        >>> x_rec, log_det_inv = bij.inverse_and_log_det(y, pack_time_control(0.25))
        >>> assert jnp.allclose(x, x_rec)
        >>> assert jnp.allclose(log_det + log_det_inv, 0.0)
    """

    shape: tuple[int, ...]
    cond_shape: tuple[int, ...]
    W: Array
    b: Array | None
    time_bias_net: _TimeGate | None

    def __init__(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        *,
        w_init_scale: float = 1e-2,
        use_bias: bool = True,
        time_bias_net: _TimeGate | None = None,
    ):
        if len(shape) != 1:
            raise ValueError("MatrixExponential only supports 1D inputs.")
        if not use_bias and time_bias_net is not None:
            raise ValueError(
                "time_bias_net was provided but use_bias=False; the gate would "
                "be ignored. Pass use_bias=True or leave time_bias_net=None."
            )

        n_dims = shape[0]
        key_w, key_b = jr.split(key) if use_bias else (key, None)
        self.shape = shape
        self.cond_shape = time_control_cond_shape(0)
        self.W = jr.normal(key_w, (n_dims, n_dims)) * w_init_scale
        self.b = jr.normal(key_b, (n_dims,)) * w_init_scale if use_bias else None
        self.time_bias_net = (
            TimeIdentity() if use_bias and time_bias_net is None else time_bias_net
        )

    @staticmethod
    def _unpack_scalar_time(condition: ArrayLike, *, dtype) -> Array:
        t, _ = unpack_time_control(jnp.asarray(condition, dtype=dtype), control_dim=0)
        if t.shape != (1,):
            raise ValueError(
                "MatrixExponential expects a single-example packed condition "
                "with shape (1,); got t.shape="
                f"{t.shape}. For batched conditions wrap the call in jax.vmap."
            )
        return t[0]

    def transform_and_log_det(
        self,
        x: ArrayLike,
        condition: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        if condition is None:
            raise ValueError(
                "MatrixExponential requires a packed time condition. "
                "Use pack_time_control(t)."
            )

        x = jnp.asarray(x)
        t_scalar = self._unpack_scalar_time(condition, dtype=x.dtype)
        y = _expm_action(self.W, t_scalar, x)
        if self.b is not None and self.time_bias_net is not None:
            y = y + jnp.asarray(self.time_bias_net(t_scalar), dtype=x.dtype) * self.b
        log_det = t_scalar * jnp.trace(self.W)
        return y, log_det

    def inverse_and_log_det(
        self,
        y: ArrayLike,
        condition: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        if condition is None:
            raise ValueError(
                "MatrixExponential requires a packed time condition. "
                "Use pack_time_control(t)."
            )

        y = jnp.asarray(y)
        t_scalar = self._unpack_scalar_time(condition, dtype=y.dtype)
        y_shifted = y
        if self.b is not None and self.time_bias_net is not None:
            gate = jnp.asarray(self.time_bias_net(t_scalar), dtype=y.dtype)
            y_shifted = y_shifted - gate * self.b
        x = _expm_action(self.W, -t_scalar, y_shifted)
        log_det = -t_scalar * jnp.trace(self.W)
        return x, log_det


__all__ = ["MatrixExponential"]
