"""An elementwise bijection x ↦ g(x) from a reparametrisation map g."""

# ruff: noqa: RUF003

from __future__ import annotations

from typing import ClassVar

import jax.numpy as jnp
from flowjax.bijections import AbstractBijection
from jaxtyping import ArrayLike

from gauss_flows_maps._src.reparam import (
    AbstractReparametrisation,
    Composed,
    Reparametrised,
)


class Elementwise(AbstractBijection):
    """The bijection x ↦ y = g(x), elementwise, for a reparametrisation map g.

        y = g(x),   x = g⁻¹(y),   log |det ∂y/∂x| = Σᵢ log g′(xᵢ)

    g is an elementwise map of `gauss_flows_maps.reparam` (`Reparametrised`
    or `Composed`), which supplies the forward map, its inverse and the
    stable log-derivative: log g′(x) is x for exp, −softplus(−x) for softplus
    and log(b − a) − softplus(x) − softplus(−x) for the sigmoid map on
    (a, b). These stay finite for |x| ≤ 100 in float32. The image of g is its
    set, so ``inverse_and_log_det`` returns NaN for a y outside it.

    Args:
        map: The elementwise reparametrisation g.
        shape: Event shape; g is applied to every entry.

    Raises:
        ValueError: When ``map`` is not an elementwise reparametrisation (a
            `CholeskyFactor` or a `Simplex` mixes entries).

    Shape:
        - transform_and_log_det: ``shape`` → ``shape``, scalar log_det
        - inverse_and_log_det:   ``shape`` → ``shape``, scalar log_det

    Examples:
        The positive part y = softplus(x) of a 4-vector, and its log-Jacobian:

        >>> import jax.numpy as jnp
        >>> from gauss_flows_maps.bijections import Elementwise
        >>> from gauss_flows_maps.reparam import Reparametrised
        >>> positive_part = Elementwise(Reparametrised("softplus"), shape=(4,))
        >>> y, log_det = positive_part.transform_and_log_det(jnp.zeros(4))
        >>> bool(jnp.allclose(y, jnp.log(2.0)))
        True
        >>> bool(jnp.allclose(log_det, 4 * jnp.log(0.5)))
        True

        A bijection onto (0, 1), inside a flow:

        >>> from gauss_flows_maps.reparam import Composed
        >>> unit = Elementwise(Reparametrised("sigmoid", lower=0.0, upper=1.0), (3,))
        >>> x, _ = unit.inverse_and_log_det(jnp.full(3, 0.5))
        >>> bool(jnp.allclose(x, 0.0))
        True
    """

    map: AbstractReparametrisation
    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None

    def __check_init__(self) -> None:
        if not isinstance(self.map, Reparametrised | Composed):
            msg = (
                "'map' must be an elementwise reparametrisation (Reparametrised "
                f"or Composed), got {type(self.map).__name__}"
            )
            raise ValueError(msg)

    def transform_and_log_det(self, x: ArrayLike, condition=None):
        x = jnp.asarray(x)
        # y = g(x)
        y = self.map.forward(x)
        # log |det ∂y/∂x| = Σᵢ log g′(xᵢ)
        log_det = jnp.sum(self.map.log_derivative(x))
        return y, log_det

    def inverse_and_log_det(self, y: ArrayLike, condition=None):
        y = jnp.asarray(y)
        # x = g⁻¹(y)
        x = self.map.inverse(y)
        # log |det ∂x/∂y| = −Σᵢ log g′(xᵢ)
        log_det = -jnp.sum(self.map.log_derivative(x))
        return x, log_det


__all__ = ["Elementwise"]
