"""The contract of a reparametrisation x = g(u), and the paramax leaf it builds."""

from __future__ import annotations

import abc

import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike


class AbstractReparametrisation(eqx.Module):
    """A bijection x = g(u) from an unconstrained u ∈ ℝᵐ onto a constrained set.

        x = g(u),   u = g⁻¹(x),   log |det J_g(u)| = log |det ∂x/∂u|

    A model keeps the unconstrained u as its trainable leaf and sees the
    constrained x only through `forward`, so a gradient step on u can never
    leave the set. `parameter` builds that leaf from an initial value x₀:
    ``paramax.Parameterize(self.forward, self.inverse(x₀))``, which
    ``paramax.unwrap`` turns back into x₀.

    A subclass implements `forward`, `inverse` and `log_det_jacobian`, and
    states its set by overriding `_validate`, which `parameter` calls before
    it inverts the value. A subclass holds only static fields and other
    reparametrisations, so that two equal maps give `parameter` leaves with
    equal pytree structures (``jax.tree.structure``) and models built from
    them can be stacked with ``jax.tree.map``.

    Raises:
        ValueError: From `parameter`, when the value lies outside the set.

    Examples:
        >>> import jax.numpy as jnp
        >>> import paramax
        >>> from gauss_flows_maps.reparam import Reparametrised
        >>> viscosity = Reparametrised("softplus").parameter(1e-4)
        >>> bool(jnp.isclose(paramax.unwrap(viscosity), 1e-4))
        True
    """

    @abc.abstractmethod
    def forward(self, u: Array) -> Array:
        """Map the unconstrained u to the constrained x = g(u)."""

    @abc.abstractmethod
    def inverse(self, x: Array) -> Array:
        """Map the constrained x back to u = g⁻¹(x)."""

    @abc.abstractmethod
    def log_det_jacobian(self, u: Array) -> Array:
        """Return log |det J_g(u)|, a scalar, for one u."""

    def _validate(self, x: Array) -> None:
        """Raise `ValueError` unless x is in the set; by default, unless finite."""
        # all() of the positive predicate, so that a NaN fails it
        if not bool(jnp.all(jnp.isfinite(x))):
            msg = f"value must be finite, got {x!r}"
            raise ValueError(msg)

    def parameter(self, value: ArrayLike) -> paramax.Parameterize:
        """Store a constrained value x₀ as its unconstrained pre-image u₀ = g⁻¹(x₀).

            leaf = Parameterize(g, u₀),   paramax.unwrap(leaf) = g(u₀) = x₀

        The value is checked eagerly, so call this when the model is built,
        not inside a transformed function. An integer value is cast to the
        default floating dtype.

        Args:
            value: The initial constrained value x₀, inside the set.

        Returns:
            A ``paramax.Parameterize`` whose function is this map's `forward`
            and whose argument is u₀; it unwraps to x₀.

        Raises:
            ValueError: When x₀ is not finite or lies outside the set (each
                subclass's `_validate` says which set).

        Shape:
            ``value``: the shape of x (the codomain of `forward`). The stored
            u₀ has the shape `inverse` returns for it.

        Examples:
            >>> import jax
            >>> import paramax
            >>> from gauss_flows_maps.reparam import Reparametrised
            >>> rate = Reparametrised("exp")
            >>> leaf = rate.parameter(2.0)
            >>> float(paramax.unwrap(leaf))
            2.0
            >>> other = rate.parameter(5.0)
            >>> jax.tree.structure(leaf) == jax.tree.structure(other)
            True
        """
        x = jnp.asarray(value)
        if not jnp.issubdtype(x.dtype, jnp.floating):
            x = x.astype(jnp.result_type(float))
        self._validate(x)
        # u₀ = g⁻¹(x₀)
        u = self.inverse(x)
        return paramax.Parameterize(self.forward, u)
