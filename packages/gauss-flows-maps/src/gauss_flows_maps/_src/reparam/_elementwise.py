"""Elementwise reparametrisations: exp, softplus and sigmoid, and their compositions.

`Reparametrised` is argminax's map of the same name (constructor, `forward`,
`inverse`, `derivative` and validation), without its Laplace push-forward and
sampling, which stay in argminax, and with `log_value` and `log_derivative`.
"""

# ruff: noqa: RUF003

from __future__ import annotations

import math
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from gauss_flows_maps._src.reparam._base import AbstractReparametrisation


_TRANSFORMS = ("exp", "softplus", "sigmoid")
# Below this u, log softplus(u) = u − eᵘ/2 + O(e²ᵘ) to well under float64's
# resolution, and softplus(u) itself is about to lose digits to underflow.
_LOG_SOFTPLUS_TAIL = -20.0


@jax.custom_jvp
def _sigmoid(u: Array) -> Array:
    """σ(u), whose derivative is σ(u) σ(−u) rather than σ(u)(1 − σ(u))."""
    return jax.nn.sigmoid(u)


@_sigmoid.defjvp
def _sigmoid_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
    # σ′(u) = σ(u) σ(−u): the form 1 − σ(u) cancels to zero for large u, so
    # JAX's own rule loses every digit of the slope there
    (u,) = primals
    (du,) = tangents
    value = jax.nn.sigmoid(u)
    slope = value * jax.nn.sigmoid(-u)
    return value, slope * du


def _log_softplus(u: Array) -> Array:
    """log softplus(u), finite for every finite u."""
    tail = u < _LOG_SOFTPLUS_TAIL
    # keep each branch finite where it is not used, so that neither one's
    # gradient is NaN there
    body_u = jnp.where(tail, 0.0, u)
    tail_u = jnp.where(tail, u, _LOG_SOFTPLUS_TAIL)
    # log log(1 + eᵘ) = u − eᵘ/2 + O(e²ᵘ) in the tail
    tail_value = tail_u - 0.5 * jnp.exp(tail_u)
    body_value = jnp.log(jax.nn.softplus(body_u))
    return jnp.where(tail, tail_value, body_value)


class Reparametrised(AbstractReparametrisation):
    """An elementwise map x = g(u) onto (a, ∞) or (a, b).

        exp:       x = a + eᵘ
        softplus:  x = a + log(1 + eᵘ)
        sigmoid:   x = a + (b − a) σ(u),   σ(u) = 1/(1 + e⁻ᵘ)

    a is ``lower`` (0 when None, for ``exp`` and ``softplus``) and b is
    ``upper``, which only ``sigmoid`` takes. Each coordinate is mapped on
    its own, so the Jacobian is diagonal and log |det J_g(u)| = Σᵢ log g′(uᵢ):

        map        log g′(u)                             g⁻¹(x)
        exp        u                                     log(x − a)
        softplus   −softplus(−u)                         y + log(−expm1(−y)), y = x − a
        sigmoid    log(b − a) − softplus(u) − softplus(−u)   logit((x − a)/(b − a))

    1 + tanh u equals 2σ(2u), so a ``1 + tanh`` scale is ``sigmoid`` on
    (0, 2) of 2u. Every form above is evaluated without overflow or
    cancellation, so `log_value`, `log_derivative` and `log_det_jacobian`
    stay finite far into either tail.

    Attributes:
        transform: ``"exp"``, ``"softplus"`` or ``"sigmoid"``.
        lower: The lower bound a; must be finite.
        upper: The upper bound b (``sigmoid`` only); must be finite.

    Raises:
        ValueError: For an unknown transform, a bound that is not finite, an
            ``upper`` bound with ``exp`` or ``softplus``, or a ``sigmoid``
            without ``lower < upper``.

    Shape:
        Every method maps an array of any shape elementwise and returns the
        same shape, except `log_det_jacobian`, which returns a scalar.

    Examples:
        A positive viscosity that starts at 10⁻⁴ and trains in u:

        >>> import jax.numpy as jnp
        >>> import paramax
        >>> from gauss_flows_maps.reparam import Reparametrised
        >>> viscosity = Reparametrised("softplus").parameter(1e-4)
        >>> bool(jnp.isclose(paramax.unwrap(viscosity), 1e-4))
        True

        A bounded fraction, and the log of its Jacobian:

        >>> fraction = Reparametrised("sigmoid", lower=0.0, upper=1.0)
        >>> float(fraction.forward(jnp.zeros(())))
        0.5
        >>> log_det = fraction.log_det_jacobian(jnp.zeros(2))
        >>> bool(jnp.isclose(log_det, 2 * jnp.log(0.25)))
        True
    """

    transform: Literal["exp", "softplus", "sigmoid"] = eqx.field(static=True)
    lower: float | None = eqx.field(static=True, default=None)
    upper: float | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        if self.transform not in _TRANSFORMS:
            msg = f"'transform' must be one of {_TRANSFORMS}, got {self.transform!r}"
            raise ValueError(msg)
        for name, bound in (("lower", self.lower), ("upper", self.upper)):
            if bound is not None and not math.isfinite(bound):
                msg = (
                    f"'{name}' must be finite, got {bound!r}; a semi-infinite "
                    "interval is 'exp' or 'softplus' with a finite 'lower'"
                )
                raise ValueError(msg)
        if self.transform == "sigmoid":
            if self.lower is None or self.upper is None or not self.lower < self.upper:
                msg = (
                    "'lower' and 'upper' must both be given, with lower < upper, "
                    f"for 'sigmoid', got lower={self.lower!r}, upper={self.upper!r}"
                )
                raise ValueError(msg)
        elif self.upper is not None:
            msg = (
                f"'upper' must be None for {self.transform!r}, which bounds from "
                f"below only, got {self.upper!r}"
            )
            raise ValueError(msg)

    def _offset(self) -> float:
        return 0.0 if self.lower is None else self.lower

    def _width(self) -> float:
        assert self.upper is not None
        return self.upper - self._offset()

    def forward(self, u: Array) -> Array:
        """Map the unconstrained u to the bounded x = g(u)."""
        offset = self._offset()
        if self.transform == "exp":
            # exp(u)
            growth = jnp.exp(u)
            # x = a + exp(u)
            return offset + growth
        if self.transform == "softplus":
            # log(1 + exp(u))
            growth = jax.nn.softplus(u)
            # x = a + log(1 + exp(u))
            return offset + growth
        # b − a
        width = self._width()
        # σ(u)
        fraction = _sigmoid(u)
        # x = a + (b − a) σ(u)
        return offset + width * fraction

    def inverse(self, x: Array) -> Array:
        """Map the bounded x back to u = g⁻¹(x)."""
        offset = self._offset()
        # x − a
        shifted = x - offset
        if self.transform == "exp":
            # u = log(x − a)
            return jnp.log(shifted)
        if self.transform == "softplus":
            # 1 − exp(−(x − a)), by expm1 so it keeps its digits near the bound
            complement = -jnp.expm1(-shifted)
            # u = log(exp(x − a) − 1) = (x − a) + log(1 − exp(−(x − a))), stable
            # far from the bound
            return shifted + jnp.log(complement)
        # b − a
        width = self._width()
        # the fraction (x − a)/(b − a)
        fraction = shifted / width
        # log((x − a)/(b − a))
        log_fraction = jnp.log(fraction)
        # log(1 − (x − a)/(b − a))
        log_complement = jnp.log1p(-fraction)
        # u = logit((x − a)/(b − a))
        return log_fraction - log_complement

    def derivative(self, u: Array) -> Array:
        """Return g′(u), the diagonal of the Jacobian J_g = ∂x/∂u."""
        if self.transform == "exp":
            # g′(u) = exp(u)
            return jnp.exp(u)
        if self.transform == "softplus":
            # g′(u) = σ(u)
            return jax.nn.sigmoid(u)
        # b − a
        width = self._width()
        # σ(u) and 1 − σ(u) = σ(−u), without cancellation for large u
        probability = jax.nn.sigmoid(u)
        complement = jax.nn.sigmoid(-u)
        # g′(u) = (b − a) σ(u) σ(−u)
        return width * probability * complement

    def log_value(self, u: Array) -> Array:
        """Return log g(u), elementwise, for a map used as a scale.

            exp:       log(a + eᵘ) = logaddexp(log a, u)
            softplus:  log(a + softplus(u))
            sigmoid:   log(a (1 − σ(u)) + b σ(u))
                       = logaddexp(log a − softplus(u), log b − softplus(−u))

        With a = 0 these are u, log softplus(u) and log b − softplus(−u),
        each finite for every finite u. With a < 0, g(u) can be negative and
        log g(u) is then NaN.
        """
        offset = self._offset()
        if offset < 0.0:
            # log g(u), defined only where g(u) > 0
            return jnp.log(self.forward(u))
        if self.transform == "exp":
            if offset == 0.0:
                # log eᵘ = u
                return jnp.asarray(u)
            # log(a + eᵘ)
            return jnp.logaddexp(math.log(offset), u)
        if self.transform == "softplus":
            if offset == 0.0:
                # log softplus(u)
                return _log_softplus(u)
            # log(a + softplus(u)), with a + softplus(u) ≥ a > 0
            return jnp.log(offset + jax.nn.softplus(u))
        assert self.upper is not None
        # log σ(u) = −softplus(−u)
        log_fraction = -jax.nn.softplus(-u)
        if offset == 0.0:
            # log b σ(u)
            return math.log(self.upper) + log_fraction
        # log(1 − σ(u)) = −softplus(u)
        log_complement = -jax.nn.softplus(u)
        # log(a (1 − σ(u)) + b σ(u))
        return jnp.logaddexp(
            math.log(offset) + log_complement, math.log(self.upper) + log_fraction
        )

    def log_derivative(self, u: Array) -> Array:
        """Return log g′(u), elementwise.

        exp:       log g′(u) = u
        softplus:  log g′(u) = log σ(u) = −softplus(−u)
        sigmoid:   log g′(u) = log(b − a) − softplus(u) − softplus(−u)
        """
        if self.transform == "exp":
            # log eᵘ = u
            return jnp.asarray(u)
        if self.transform == "softplus":
            # log σ(u) = −softplus(−u)
            return -jax.nn.softplus(-u)
        # log σ(u) + log(1 − σ(u)) = −softplus(−u) − softplus(u)
        log_slope = -jax.nn.softplus(u) - jax.nn.softplus(-u)
        # log(b − a) + log σ(u)(1 − σ(u))
        return math.log(self._width()) + log_slope

    def log_det_jacobian(self, u: Array) -> Array:
        """Return log |det J_g(u)| = Σᵢ log g′(uᵢ), a scalar."""
        return jnp.sum(self.log_derivative(u))

    def _validate(self, x: Array) -> None:
        """Raise `ValueError` unless every entry of x is finite and in bounds."""
        offset = self._offset()
        if self.transform != "sigmoid":
            # all() of the positive predicate, so that a NaN fails it; +inf is
            # above the bound but has no finite pre-image
            if bool(jnp.all(jnp.isfinite(x) & (x > offset))):
                return
            if self.lower is None:
                msg = (
                    f"value must be strictly positive and finite for "
                    f"{self.transform!r}, got {x!r}"
                )
            else:
                msg = (
                    f"value must be finite and strictly above lower={self.lower!r} "
                    f"for {self.transform!r}, got {x!r}"
                )
            raise ValueError(msg)
        assert self.upper is not None
        # b − a in the dtype that will compute it: finite bounds can still
        # give a span that overflows, which unwraps to NaN
        span = jnp.asarray(self.upper, x.dtype) - jnp.asarray(offset, x.dtype)
        if not bool(jnp.isfinite(span)):
            msg = (
                f"the span upper - lower = {self.upper!r} - {offset!r} overflows "
                f"{x.dtype.name}; narrow the bounds or use a wider dtype for the value"
            )
            raise ValueError(msg)
        inside = jnp.isfinite(x) & (x > offset) & (x < self.upper)
        if not bool(jnp.all(inside)):
            msg = (
                f"value must lie strictly inside ({offset!r}, {self.upper!r}), "
                f"got {x!r}"
            )
            raise ValueError(msg)


class Composed(AbstractReparametrisation):
    """The composition x = g₂(g₁(u)) of two elementwise maps.

        x = g₂(g₁(u)),   u = g₁⁻¹(g₂⁻¹(x)),
        log g′(u) = log g₂′(g₁(u)) + log g₁′(u)

    g₂ is ``outer`` and g₁ is ``inner``; a value is in the set when it is in
    g₂'s and its g₂⁻¹ is in g₁'s. ``exp`` after ``sigmoid`` on (−3, 3) is a
    bounded log-scale, γ = exp(−3 + 6σ(u)) = exp(3 tanh(u/2)), which keeps
    a multiplicative scale inside (e⁻³, e³).

    Attributes:
        outer: The map g₂ applied last.
        inner: The map g₁ applied first.

    Raises:
        ValueError: From `parameter`, when the value lies outside the set.

    Shape:
        Every method maps an array of any shape elementwise and returns the
        same shape, except `log_det_jacobian`, which returns a scalar.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gauss_flows_maps.reparam import Composed, Reparametrised
        >>> bounded_scale = Composed(
        ...     outer=Reparametrised("exp"),
        ...     inner=Reparametrised("sigmoid", lower=-3.0, upper=3.0),
        ... )
        >>> u = jnp.array([-2.0, 0.0, 2.0])
        >>> bool(jnp.allclose(bounded_scale.forward(u), jnp.exp(3 * jnp.tanh(u / 2))))
        True
        >>> bool(jnp.allclose(bounded_scale.log_value(u), 3 * jnp.tanh(u / 2)))
        True
    """

    outer: Reparametrised
    inner: Reparametrised

    def forward(self, u: Array) -> Array:
        """Map u to x = g₂(g₁(u))."""
        # v = g₁(u)
        middle = self.inner.forward(u)
        # x = g₂(v)
        return self.outer.forward(middle)

    def inverse(self, x: Array) -> Array:
        """Map x back to u = g₁⁻¹(g₂⁻¹(x))."""
        # v = g₂⁻¹(x)
        middle = self.outer.inverse(x)
        # u = g₁⁻¹(v)
        return self.inner.inverse(middle)

    def derivative(self, u: Array) -> Array:
        """Return g′(u) = g₂′(g₁(u)) g₁′(u), elementwise."""
        # v = g₁(u)
        middle = self.inner.forward(u)
        # g₂′(v) g₁′(u)
        return self.outer.derivative(middle) * self.inner.derivative(u)

    def log_value(self, u: Array) -> Array:
        """Return log g(u) = log g₂(g₁(u)), elementwise."""
        # v = g₁(u)
        middle = self.inner.forward(u)
        # log g₂(v)
        return self.outer.log_value(middle)

    def log_derivative(self, u: Array) -> Array:
        """Return log g′(u) = log g₂′(g₁(u)) + log g₁′(u), elementwise."""
        # v = g₁(u)
        middle = self.inner.forward(u)
        # log g₂′(v) + log g₁′(u)
        return self.outer.log_derivative(middle) + self.inner.log_derivative(u)

    def log_det_jacobian(self, u: Array) -> Array:
        """Return log |det J_g(u)| = Σᵢ log g′(uᵢ), a scalar."""
        return jnp.sum(self.log_derivative(u))

    def _validate(self, x: Array) -> None:
        """Raise `ValueError` unless x is in g₂'s set and g₂⁻¹(x) in g₁'s."""
        self.outer._validate(x)
        self.inner._validate(self.outer.inverse(x))
