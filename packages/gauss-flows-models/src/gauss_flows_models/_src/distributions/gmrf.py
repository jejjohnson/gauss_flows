"""A flow base over gaussx's Gaussian Markov random fields.

`GMRFBase` wraps any of gaussx's `GaussianMRF`, `IntrinsicGMRF`, `BYM2GMRF` and
`ConstrainedGMRF`, so a flow over a gridded field can start from a Matérn or
AR(1) field defined by its precision. `GaussianFieldLike` is the `Protocol`
that says what the wrapper uses of them.
"""

from typing import ClassVar, Protocol, runtime_checkable

import gaussx_infer
from flowjax.distributions import AbstractDistribution
from jax import Array
from jaxtyping import PRNGKeyArray


@runtime_checkable
class GaussianFieldLike(Protocol):
    """What `GMRFBase` uses of a Gaussian field.

    The three members are an event shape, `log_prob` and `sample`.

    gaussx's `GaussianMRF`, `IntrinsicGMRF`, `BYM2GMRF` and `ConstrainedGMRF`
    all fit; they share no base class, so the wrapper types them structurally.

    Shape:
        - event_shape: ``(N,)``
        - log_prob: ``(*sample, N)`` → ``(*sample,)``
        - sample: ``(key, sample_shape)`` → ``(*sample_shape, N)``

    Examples:
        >>> import gaussx_infer
        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> from gauss_flows_models.distributions import GaussianFieldLike
        >>> precision = gaussx_linalg.spde_precision_grid(
        ...     (4, 4), kappa=0.5, tau=1.0, alpha=2
        ... )
        >>> field = gaussx_infer.GaussianMRF(jnp.zeros(16), precision)
        >>> isinstance(field, GaussianFieldLike)
        True
    """

    @property
    def event_shape(self) -> tuple[int]:
        """The event shape ``(N,)``."""
        ...

    def log_prob(self, value: Array) -> Array:
        """The log-density of each point."""
        ...

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        """Draws of shape ``sample_shape + (N,)``."""
        ...


class GMRFBase(AbstractDistribution):
    """A flow base over a gaussx Gaussian Markov random field.

    The base is the field x ~ 𝒩(μ, Λ⁻¹) with a sparse or structured precision Λ,

        log p(x) = ½ log det Λ − ½ (x − μ)ᵀ Λ (x − μ) − ½ N log 2π,

    and both `log_prob` and `sample` are the wrapped field's, so they use
    whatever structure its precision has (a sparse or dense factorisation,
    per-factor eigenvalues for a Kronecker-structured Λ such as
    `gaussx_linalg.spde_precision_grid`, or matrix-free perturbation-optimisation).
    The field's array leaves (μ, and the arrays inside its precision such as κ
    and τ) are trainable like any other flow parameter. An intrinsic field is
    improper, so it is a valid base only on its constrained subspace:
    `IntrinsicGMRF` (and `BYM2GMRF`, its subclass) with ``constraint="none"``
    is refused.

    Args:
        field: A gaussx `GaussianMRF`, `IntrinsicGMRF`, `BYM2GMRF` or
            `ConstrainedGMRF`, or any object with an ``event_shape``,
            ``log_prob`` and ``sample`` (see `GaussianFieldLike`).

    Raises:
        ValueError: If ``field`` is an `IntrinsicGMRF` or `BYM2GMRF` with
            ``constraint="none"``, which has no proper density.
        ValueError: If ``field.event_shape`` is not one-dimensional.

    Shape:
        - log_prob: ``(N,)`` → scalar    (batch via vmap / leading axes)
        - sample:   ``(key, sample_shape)`` → ``(*sample_shape, N)``

    Examples:
        A Matérn field on a 16 × 16 grid (α = 2, κ = 0.2 per cell, τ = 1) as the
        base of a flow over the flattened grid:

        >>> import gaussx_infer
        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_models.distributions import GMRFBase
        >>> precision = gaussx_linalg.spde_precision_grid(
        ...     (16, 16), kappa=0.2, tau=1.0, alpha=2
        ... )
        >>> base = GMRFBase(gaussx_infer.GaussianMRF(jnp.zeros(16 * 16), precision))
        >>> base.sample(jr.key(0), (3,)).shape
        (3, 256)
        >>> base.log_prob(jnp.zeros(256)).shape
        ()

        Inside a flow, through FlowJax's `Transformed`:

        >>> from flowjax.bijections import Affine
        >>> from flowjax.distributions import Transformed
        >>> flow = Transformed(base, Affine(jnp.zeros(256), 2.0 * jnp.ones(256)))
        >>> flow.log_prob(jnp.zeros(256)).shape
        ()

    References:
        Lindgren, Rue and Lindström 2011, *An explicit link between Gaussian
        fields and Gaussian Markov random fields: the stochastic partial
        differential equation approach*, JRSS B 73(4), 423–498.
    """

    field: GaussianFieldLike
    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None

    def __init__(self, field: GaussianFieldLike):
        if isinstance(field, gaussx_infer.IntrinsicGMRF) and field.constraint == "none":
            raise ValueError(
                f"{type(field).__name__} with constraint='none' is improper and has "
                "no density to use as a base: pass constraint='soft' or 'hard', "
                "which restrict the field to a proper subspace."
            )
        event_shape = tuple(field.event_shape)
        if len(event_shape) != 1:
            raise ValueError(
                f"field.event_shape must be one-dimensional (N,), got {event_shape}."
            )
        self.field = field
        self.shape = event_shape

    def _log_prob(self, x: Array, condition: Array | None = None) -> Array:
        return self.field.log_prob(x)

    def _sample(self, key: PRNGKeyArray, condition: Array | None = None) -> Array:
        return self.field.sample(key)


__all__ = ["GMRFBase", "GaussianFieldLike"]
