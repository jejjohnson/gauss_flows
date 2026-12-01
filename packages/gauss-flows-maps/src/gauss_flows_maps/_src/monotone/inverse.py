"""The bracketed inverse of an elementwise increasing function.

f is an elementwise increasing function of a scalar x, τ a target value and
f⁻¹(τ) the root of f(x) − τ on a bracket [x_lo, x_hi]. The first use is a
quantile: f is a CDF F, τ ∈ [0, 1] a quantile level and F⁻¹(τ) the quantile.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
from jaxtyping import Array, ArrayLike, Float

from gauss_flows_maps._src.monotone.chandrupatla import Chandrupatla


def monotone_inverse(
    fn: Callable[[Float[Array, ...]], Float[Array, ...]],
    target: Float[ArrayLike, ...],
    lower: Float[ArrayLike, ...],
    upper: Float[ArrayLike, ...],
    *,
    solver: optx.AbstractRootFinder | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_steps: int = 64,
    throw: bool = False,
) -> Float[Array, ...]:
    """Invert an elementwise increasing function by bracketed root finding.

        f⁻¹(τ) = x   such that   f(x) − τ = 0,   x ∈ [x_lo, x_hi]

    f is increasing, so f(x) − τ changes sign once on any bracket with
    f(x_lo) ≤ τ ≤ f(x_hi), and a bracketing method needs neither derivatives
    nor a good initial guess. The first use is a quantile: the CDF of a
    mixture or an ensemble, F_mix(y) = (1/E) ∑_e F_e(y), has no closed-form
    inverse even when every F_e does, and its quantile F_mix⁻¹(τ) is the
    root of F_mix(y) − τ. The monotone transformer of a normalizing flow is
    another.

    **Gradients** go through `optimistix.ImplicitAdjoint`. For a root x_τ
    of f(x; θ) − τ, with derivative f′ = ∂f/∂x (the density p when f is a
    CDF),

        ∂x_τ/∂θ = −∂_θ f(x_τ; θ) / f′(x_τ; θ),   ∂x_τ/∂τ = 1 / f′(x_τ; θ)

    evaluated with one Jacobian-vector product (the Jacobian is tagged
    diagonal). Parameters θ closed over by ``fn`` are differentiated too.
    The brackets are not.

    Algorithm:
        1. Promote τ and the bracket to one floating dtype and broadcast
           them to the output shape.
        2. With ``throw``, check f(x_lo) − τ ≤ 0 ≤ f(x_hi) − τ and a finite
           bracket for every entry.
        3. Find the root of x ↦ f(x) − τ with the solver (`Chandrupatla` by
           default) from the bracket midpoint, through
           `optimistix.root_find` with the implicit adjoint and a diagonal
           Jacobian tag.

    Args:
        fn: Elementwise increasing function f, mapping an array to an array
            of the same shape. It must be strictly increasing where it
            crosses τ: on a flat segment at level τ the solver returns some
            point of the segment, not the generalized inverse
            inf{x : f(x) ≥ τ}. Gaussian-mixture CDFs always qualify.
        target: Target values τ, e.g. quantile levels in [0, 1] when ``fn``
            is a CDF.
        lower: Finite lower bracket x_lo, with f(x_lo) ≤ τ.
        upper: Finite upper bracket x_hi, with f(x_hi) ≥ τ. Infinite
            brackets are rejected; for a Gaussian mixture, means ± 40
            standard deviations bracket every level.
        solver: An optimistix root finder that takes
            ``options=dict(lower=..., upper=...)``. Defaults to
            ``Chandrupatla(rtol=rtol, atol=atol)``. `optimistix.Bisection`
            also fits, for scalar problems only.
        rtol: Relative tolerance on the root (default solver only).
        atol: Absolute tolerance on the root (default solver only).
        max_steps: Maximum number of solver iterations.
        throw: If ``True``, raise when a target is not bracketed
            (f(x_lo) ≤ τ ≤ f(x_hi) fails, including a NaN endpoint value, an
            infinite endpoint or a reversed bracket) or the solver does not
            converge. If ``False``, an unbracketed target returns the
            bracket endpoint whose value is closer to τ (its gradient is
            then meaningless), and a non-converged one the best estimate so
            far.

    Returns:
        The roots f⁻¹(τ), with the broadcast shape of ``target``, ``lower``
        and ``upper``.

    Raises:
        equinox.EquinoxRuntimeError: With ``throw=True``, when a target is
            not bracketed by finite endpoints or the solver does not
            converge.

    Shape:
        ``target``, ``lower`` and ``upper`` broadcast together (NumPy rules)
        to the output shape, and ``fn`` is called on arrays of that shape.
        It must act **elementwise**: entry ``i`` of its output may depend
        only on entry ``i`` of its input, e.g. a scalar CDF, or a per-point
        mixture CDF with a trailing level axis. With ``Q`` targets of shape
        ``(Q,)`` and a batch of brackets, give the brackets a trailing axis,
        ``(*batch, 1)``, to get ``(*batch, Q)``.

    References:
        Chandrupatla, T. R. (1997). A new hybrid quadratic/bisection
        algorithm for finding the zero of a nonlinear function without
        using derivatives. *Advances in Engineering Software* 28(3),
        145-149.

    Examples:
        The median and 97.5% quantile of a two-member Gaussian mixture:

        >>> import jax.numpy as jnp
        >>> from jax.scipy.stats import norm
        >>> from gauss_flows_maps.monotone import monotone_inverse
        >>> cdf = lambda y: 0.5 * (norm.cdf(y + 1.0) + norm.cdf(y - 1.0))
        >>> y = monotone_inverse(cdf, jnp.array([0.5, 0.975]), -10.0, 10.0)
        >>> [round(float(v), 3) for v in y]
        [0.0, 2.646]

        A batch of brackets with a trailing axis gives one row per bracket:

        >>> lower = jnp.full((3, 1), -10.0)
        >>> monotone_inverse(cdf, jnp.array([0.1, 0.9]), lower, 10.0).shape
        (3, 2)

        An unbracketed target returns the endpoint closer to τ:

        >>> float(monotone_inverse(cdf, 0.999, -10.0, 1.0))
        1.0
    """
    target = jnp.asarray(target)
    dtype = jnp.result_type(target, lower, upper, float)
    target = target.astype(dtype)
    shape = jnp.broadcast_shapes(target.shape, jnp.shape(lower), jnp.shape(upper))
    lower = jnp.broadcast_to(jnp.asarray(lower, dtype), shape)
    upper = jnp.broadcast_to(jnp.asarray(upper, dtype), shape)
    if solver is None:
        solver = Chandrupatla(rtol=rtol, atol=atol)

    def residual_fn(
        x: Float[Array, ...], level: Float[Array, ...]
    ) -> Float[Array, ...]:
        # f(x) - τ
        return fn(x) - level

    if throw:
        # f(x_lo) - τ
        lower_residual = residual_fn(lower, target)
        # f(x_hi) - τ
        upper_residual = residual_fn(upper, target)
        # Directed checks: they also reject NaN endpoint values and a
        # reversed bracket, which a sign-product test would let through.
        # f(x_lo) - τ ≤ 0 ≤ f(x_hi) - τ, with x_lo and x_hi finite
        bracketed = (
            (lower_residual <= 0)
            & (upper_residual >= 0)
            & jnp.isfinite(lower)
            & jnp.isfinite(upper)
        )
        lower = eqx.error_if(
            lower,
            ~jnp.all(bracketed),
            "monotone_inverse: some targets are not bracketed by finite "
            "endpoints, i.e. fn(lower) <= target <= fn(upper) fails or a "
            "bracket is infinite.",
        )
    # (x_lo + x_hi) / 2, halved first: no overflow for wide finite brackets
    midpoint = 0.5 * lower + 0.5 * upper
    solution = optx.root_find(
        residual_fn,
        solver,
        midpoint,
        args=jnp.broadcast_to(target, shape),
        options=dict(lower=lower, upper=upper),
        max_steps=max_steps,
        adjoint=optx.ImplicitAdjoint(),
        throw=throw,
        tags=frozenset({lx.diagonal_tag}),
    )
    return solution.value
