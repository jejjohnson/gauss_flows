"""Structured reparametrisations: a Cholesky factor and the weights of a simplex."""

# ruff: noqa: RUF003

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from gauss_flows_maps._src.reparam._base import AbstractReparametrisation
from gauss_flows_maps._src.reparam._elementwise import Reparametrised


class CholeskyFactor(AbstractReparametrisation):
    """A lower-triangular L with a positive diagonal, from u ∈ ℝ^(D(D+1)/2).

        Lᵢⱼ = h(uᵢᵢ) for i = j,   Lᵢⱼ = uᵢⱼ for i > j,   Lᵢⱼ = 0 for i < j

    u lists the lower triangle row by row (the order of
    ``numpy.tril_indices(D)``) and h is ``diagonal``, softplus by default.
    The map from u to L's free entries has a diagonal Jacobian, so

        log |det J(u)| = Σᵢ log h′(uᵢᵢ)

    and L Lᵀ is a covariance matrix with a unique factor.

    Attributes:
        dim: D, the size of L.
        diagonal: The map h onto a positive diagonal; its ``lower`` must be
            None or at least 0.

    Raises:
        ValueError: When ``dim`` is below 1 or ``diagonal`` can reach zero or
            below; from `parameter`, when the value is not a finite (D, D)
            lower-triangular matrix with a diagonal in h's set.

    Shape:
        `forward`: (D(D+1)/2,) → (D, D). `inverse`: (D, D) → (D(D+1)/2,).
        `log_det_jacobian`: (D(D+1)/2,) → ().

    Examples:
        >>> import jax.numpy as jnp
        >>> import paramax
        >>> from gauss_flows_maps.reparam import CholeskyFactor
        >>> chol = CholeskyFactor(dim=4).parameter(jnp.eye(4))
        >>> paramax.unwrap(chol).shape
        (4, 4)
        >>> bool(jnp.allclose(paramax.unwrap(chol), jnp.eye(4)))
        True

        Any u gives a valid factor:

        >>> factor = CholeskyFactor(dim=2).forward(jnp.array([-5.0, 0.3, 2.0]))
        >>> bool(jnp.all(jnp.diag(factor) > 0.0)), float(factor[0, 1])
        (True, 0.0)
    """

    dim: int = eqx.field(static=True)
    diagonal: Reparametrised = Reparametrised("softplus")

    def __check_init__(self) -> None:
        if self.dim < 1:
            msg = f"'dim' must be at least 1, got {self.dim!r}"
            raise ValueError(msg)
        lower = self.diagonal.lower
        if lower is not None and lower < 0.0:
            msg = (
                "'diagonal' must map onto positive values (its lower bound None "
                f"or at least 0), got lower={lower!r}"
            )
            raise ValueError(msg)

    def _indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # rows and columns of the lower triangle, row by row, and the
        # positions in u of the diagonal entries
        rows, cols = np.tril_indices(self.dim)
        on_diagonal = np.flatnonzero(rows == cols)
        return rows, cols, on_diagonal

    def forward(self, u: Array) -> Array:
        """Map u to the lower-triangular L with diagonal h(uᵢᵢ)."""
        rows, cols, on_diagonal = self._indices()
        # h(uᵢᵢ) on the diagonal, uᵢⱼ below it
        diagonal = self.diagonal.forward(u[on_diagonal])
        entries = u.at[on_diagonal].set(diagonal)
        # u: (D(D+1)/2,) -> L: (D, D)
        factor = jnp.zeros((self.dim, self.dim), dtype=entries.dtype)
        return factor.at[rows, cols].set(entries)

    def inverse(self, x: Array) -> Array:
        """Map L back to u, with h⁻¹ on the diagonal; the upper triangle is ignored."""
        rows, cols, on_diagonal = self._indices()
        # L: (D, D) -> its lower triangle: (D(D+1)/2,)
        entries = x[rows, cols]
        # uᵢᵢ = h⁻¹(Lᵢᵢ)
        diagonal = self.diagonal.inverse(entries[on_diagonal])
        return entries.at[on_diagonal].set(diagonal)

    def log_det_jacobian(self, u: Array) -> Array:
        """Return log |det J(u)| = Σᵢ log h′(uᵢᵢ), a scalar."""
        _, _, on_diagonal = self._indices()
        return self.diagonal.log_det_jacobian(u[on_diagonal])

    def _validate(self, x: Array) -> None:
        """Raise `ValueError` unless x is a finite lower-triangular (D, D) factor."""
        if x.shape != (self.dim, self.dim):
            msg = f"value must have shape {(self.dim, self.dim)}, got {x.shape}"
            raise ValueError(msg)
        if not bool(jnp.all(jnp.isfinite(x))):
            msg = f"value must be finite, got {x!r}"
            raise ValueError(msg)
        # the strict upper triangle must be exactly zero, or unwrapping would
        # not give the value back
        if not bool(jnp.all(jnp.triu(x, k=1) == 0.0)):
            msg = f"value must be lower-triangular, got {x!r}"
            raise ValueError(msg)
        self.diagonal._validate(jnp.diagonal(x))


class Simplex(AbstractReparametrisation):
    """Weights on the open simplex, w = softmax([u, 0]) from u ∈ ℝ^(K−1).

        wₖ = eᵘᵏ / (1 + Σⱼ eᵘʲ) for k < K,   w_K = 1 / (1 + Σⱼ eᵘʲ)
        uₖ = log wₖ − log w_K

    The additive logistic map (Aitchison, 1986) is a bijection from ℝ^(K−1)
    onto the open simplex. On the first K − 1 weights its Jacobian is
    diag(w) − w wᵀ, whose determinant is Πₖ₌₁ᴷ wₖ, so

        log |det J(u)| = Σₖ₌₁ᴷ log wₖ

    Attributes:
        size: K, the number of weights; at least 2.

    Raises:
        ValueError: When ``size`` is below 2; from `parameter`, when the value
            is not a (K,) vector of finite positive weights summing to 1
            (within √ε of its dtype).

    Shape:
        `forward`: (K − 1,) → (K,). `inverse`: (K,) → (K − 1,).
        `log_det_jacobian`: (K − 1,) → ().

    Examples:
        >>> import jax.numpy as jnp
        >>> import paramax
        >>> from gauss_flows_maps.reparam import Simplex
        >>> weights = Simplex(size=3).parameter(jnp.full(3, 1 / 3))
        >>> bool(jnp.allclose(paramax.unwrap(weights), 1 / 3))
        True
        >>> float(Simplex(size=3).forward(jnp.array([2.0, -1.0])).sum())
        1.0

    References:
        Aitchison, J. (1986). *The Statistical Analysis of Compositional
        Data*. Chapman and Hall.
    """

    size: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        if self.size < 2:
            msg = f"'size' must be at least 2, got {self.size!r}"
            raise ValueError(msg)

    def _logits(self, u: Array) -> Array:
        # [u, 0]: (K − 1,) -> (K,)
        reference = jnp.zeros((1,), dtype=u.dtype)
        return jnp.concatenate([u, reference])

    def forward(self, u: Array) -> Array:
        """Map u to the weights w = softmax([u, 0])."""
        return jax.nn.softmax(self._logits(u))

    def inverse(self, x: Array) -> Array:
        """Map the weights back to uₖ = log wₖ − log w_K."""
        log_weights = jnp.log(x)
        # uₖ = log wₖ − log w_K, for k < K
        return log_weights[:-1] - log_weights[-1]

    def log_det_jacobian(self, u: Array) -> Array:
        """Return log |det J(u)| = Σₖ log wₖ, a scalar."""
        # log wₖ = log softmax([u, 0])ₖ
        log_weights = jax.nn.log_softmax(self._logits(u))
        return jnp.sum(log_weights)

    def _validate(self, x: Array) -> None:
        """Raise `ValueError` unless x holds K finite positive weights summing to 1."""
        if x.shape != (self.size,):
            msg = f"value must have shape {(self.size,)}, got {x.shape}"
            raise ValueError(msg)
        if not bool(jnp.all(jnp.isfinite(x) & (x > 0.0))):
            msg = f"value must hold finite, strictly positive weights, got {x!r}"
            raise ValueError(msg)
        # √ε of the dtype: room for the rounding of weights normalised by
        # the caller, far below a real mistake
        tolerance = float(np.sqrt(jnp.finfo(x.dtype).eps))
        if not abs(float(jnp.sum(x)) - 1.0) <= tolerance:
            total = float(jnp.sum(x))
            msg = f"value must sum to 1 (within {tolerance:.1e}), got {total!r}"
            raise ValueError(msg)
