"""Deep sigmoid coupling layer — single-layer DSF (Huang et al. 2018 NAF §3.2)."""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import optimistix as optx
import paramax
from flowjax.bijections import AbstractBijection, Coupling
from jax import Array
from jax.nn import sigmoid
from jaxtyping import ArrayLike, PRNGKeyArray

from gauss_flows_maps._src.conditioners import zero_readout
from gauss_flows_maps._src.reparam import Reparametrised


# a = 1e-4 + softplus(u), the positive constraint of the transformer's leaves
_POSITIVE = Reparametrised("softplus", lower=1e-4)


class _DeepSigmoidTransformer(AbstractBijection):
    """Monotone single-layer sigmoidal transformer for a single dimension.

    Implements the per-dim transformer

        y     = base_scale·x + bias + Σᵢ amplitudesᵢ · σ(slopesᵢ·x + shiftsᵢ)
        dy/dx = base_scale + Σᵢ amplitudesᵢ · slopesᵢ · σ(·) · (1 − σ(·))

    with ``base_scale``, ``amplitudes``, ``slopes`` constrained strictly
    positive via `paramax.Parameterize` leaves of
    `gauss_flows_maps.reparam.Reparametrised` (``1e-4 + softplus(u)``, each
    started at 1; mirrors the flowjax convention in ``RQSpline``, ``StudentT``,
    etc.).
    ``dy/dx > 0`` everywhere → strictly monotone, hence invertible. Matches
    the *single-layer* sigmoid flow of Huang et al. (2018) NAF, §3.2; it
    is **not** the stacked DDSF ("deep dense sigmoid flow") variant from
    the same paper. Single-layer DSF has limited expressiveness for
    multi-modal targets and the loss surface tends to have a strong
    attractor at the affine local minimum (see PR #45).

    The inverse solves ``y = _forward(x)`` via `optimistix.root_find`
    with `optimistix.Bisection` — this gives ``expand_if_necessary``
    bracket growth and proper convergence handling, replacing the previous
    hand-rolled fori_loop bisection.
    """

    n_components: int = eqx.field(static=True)
    shape: tuple[int, ...]
    cond_shape: ClassVar[None] = None
    bias: Array
    # base_scale, amplitudes, slopes are stored as paramax.Parameterize leaves
    # (Reparametrised.parameter) in __init__ and unwrapped to plain Array at runtime via
    # ``paramax.unwrap(self)``. We annotate them as ``Array`` for the type
    # checker (matching their runtime behaviour in _forward); flowjax uses
    # the same pragmatic convention.
    base_scale: Array
    amplitudes: Array
    slopes: Array
    shifts: Array

    def __init__(self, n_components: int):
        # The parent ``Coupling`` rebuilds this transformer at every forward
        # pass from these values plus the conditioner's output. The
        # conditioner's readout starts at zero, so these values are the
        # transformer every input sees at init (not the identity map).
        self.n_components = n_components
        self.shape = ()
        self.bias = jnp.array(0.0)
        # a = 1e-4 + softplus(u), started at a = 1
        self.base_scale = _POSITIVE.parameter(1.0)
        self.amplitudes = _POSITIVE.parameter(jnp.ones((n_components,)))
        self.slopes = _POSITIVE.parameter(jnp.ones((n_components,)))
        self.shifts = jnp.zeros((n_components,))

    def _forward(self, x: Array):
        """Evaluate y and dy/dx. Assumes ``self`` is already paramax-unwrapped."""
        # x: scalar -> y: scalar, dy/dx: scalar.
        preactivations = self.slopes * x + self.shifts  # (n_components,)
        sig = sigmoid(preactivations)  # (n_components,)
        y = self.base_scale * x + self.bias + jnp.sum(self.amplitudes * sig, axis=-1)
        dy_dx = self.base_scale + jnp.sum(
            self.amplitudes * self.slopes * sig * (1.0 - sig), axis=-1
        )
        return y, dy_dx

    def transform_and_log_det(self, x: ArrayLike, condition=None):
        self = paramax.unwrap(self)
        y, dy_dx = self._forward(jnp.asarray(x))
        log_det = jnp.log(dy_dx)
        return y, log_det

    def inverse_and_log_det(self, y: ArrayLike, condition=None):
        # Solve y = self._forward(x) for x via optimistix Bisection. This
        # delegates bracket expansion + convergence checks to the library,
        # replacing the prior hand-rolled fori_loop bisection.
        self = paramax.unwrap(self)
        y = jnp.asarray(y)
        # Affine-approx seed: y ≈ base_scale·x + bias + 0.5·Σ amplitudes.
        approx_center = (
            y - self.bias - 0.5 * jnp.sum(self.amplitudes)
        ) / self.base_scale

        def fn(x, args_y):
            # fn(x) = f(x) - y_target; root where f(x) == y_target.
            return self._forward(x)[0] - args_y

        solver = optx.Bisection(rtol=1e-6, atol=1e-6, expand_if_necessary=True)  # ty: ignore[missing-argument]
        sol = optx.root_find(
            fn,
            solver,
            y0=approx_center,
            args=y,
            options={"lower": approx_center - 1.0, "upper": approx_center + 1.0},
            max_steps=100,
            throw=False,
        )
        x = sol.value
        _, dy_dx = self._forward(x)
        log_det = -jnp.log(dy_dx)
        return x, log_det


class DeepSigmoidCoupling(AbstractBijection):
    """Coupling layer with a monotone single-layer sigmoidal transformer.

    Replaces ``AffineCoupling``'s affine transformer with the
    `_DeepSigmoidTransformer` — a per-dim monotone function
    parametrised by ``n_components`` sigmoid units (single-layer DSF, Huang
    et al. 2018 NAF §3.2). The transformer is *strictly more expressive*
    than affine in the function-class sense: it has nonzero second derivative
    where Affine has zero, and can in principle approximate any smooth
    monotone CDF.

    In practice, single-layer DSF inherits the optimisation difficulties
    Huang et al. flagged: the loss surface around the conditioner's default
    initialisation is dominated by an affine-equivalent basin, and SGD often
    fails to escape it on multi-modal / heavy-tailed targets within a few
    hundred steps. For challenging targets, prefer ``RQSplineCoupling`` (see
    flowjax) or stacked DSF chains.

    Args:
        key: JAX random key for conditioner MLP initialisation.
        shape: Event shape ``(n_dims,)``.
        n_components: Number of sigmoid units in the per-dim transformer.
            More components → more capacity, more parameters per dim.
            Defaults to 8.
        cond_dim: If not ``None``, the layer expects a 1-D ``condition`` of
            shape ``(cond_dim,)`` at call time, concatenated onto the inner
            MLP's input. Defaults to ``None``.
        nn_width: Hidden layer width of the conditioner MLP. Defaults to 64.
        nn_depth: Depth of the conditioner MLP. Defaults to 2.

    Raises:
        ValueError: If ``shape`` is not 1D, or ``cond_dim`` is a non-positive int.

    Shape:
        - transform_and_log_det: (n_dims,) → (n_dims,), scalar log_det
        - inverse_and_log_det:   (n_dims,) → (n_dims,), scalar log_det
        (with ``cond_dim`` set, also takes a ``condition`` of shape ``(cond_dim,)``;
        the coupling splits into ``n_dims // 2`` kept + transformed halves, and
        ``log_det`` sums ``log(dy/dx)`` over the transformed dims)

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from gauss_flows_maps.bijections import DeepSigmoidCoupling
        >>> coupling = DeepSigmoidCoupling(
        ...     key=jr.key(0), shape=(4,), n_components=8, nn_width=32, nn_depth=2,
        ... )
        >>> x = jr.normal(jr.key(1), (4,))
        >>> y, log_det = coupling.transform_and_log_det(x)
        >>> y.shape
        (4,)
        >>> x_rec, log_det_inv = coupling.inverse_and_log_det(y)
        >>> bool(jnp.allclose(x, x_rec, atol=1e-4))
        True
    """

    shape: tuple[int, ...]
    cond_shape: tuple[int, ...] | None
    _coupling: AbstractBijection

    def __init__(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        n_components: int = 8,
        *,
        cond_dim: int | None = None,
        nn_width: int = 64,
        nn_depth: int = 2,
    ):
        if len(shape) != 1:
            raise ValueError("DeepSigmoidCoupling only supports 1D inputs.")
        if cond_dim is not None and cond_dim < 1:
            raise ValueError(
                f"cond_dim must be a positive int or None; got {cond_dim}."
            )
        n_dims = shape[0]
        self.shape = shape
        self.cond_shape = None if cond_dim is None else (cond_dim,)

        transformer = _DeepSigmoidTransformer(n_components=n_components)
        coupling = Coupling(
            key=key,
            transformer=transformer,
            untransformed_dim=n_dims // 2,
            dim=n_dims,
            cond_dim=cond_dim,
            nn_width=nn_width,
            nn_depth=nn_depth,
        )
        # A zero readout gives every input the transformer's initial parameters
        self._coupling = eqx.tree_at(
            lambda c: c.conditioner, coupling, zero_readout(coupling.conditioner)
        )

    def transform_and_log_det(
        self, x: ArrayLike, condition: ArrayLike | None = None
    ) -> tuple[Array, Array]:
        """Forward map ``x → y`` and its scalar log-determinant.

        Args:
            x: Single event of shape ``(n_dims,)``.
            condition: Context of shape ``(cond_dim,)`` when the layer is
                conditional; ignored (dropped) when ``cond_dim=None``.

        Returns:
            Tuple ``(y, log_det)`` with ``y`` of shape ``(n_dims,)`` and a
            scalar ``log_det``.
        """
        if self.cond_shape is None:
            condition = None
        return self._coupling.transform_and_log_det(jnp.asarray(x), condition)

    def inverse_and_log_det(
        self, y: ArrayLike, condition: ArrayLike | None = None
    ) -> tuple[Array, Array]:
        """Inverse map ``y → x`` and its scalar log-determinant.

        Args:
            y: Single event of shape ``(n_dims,)``.
            condition: Context of shape ``(cond_dim,)`` when the layer is
                conditional; ignored (dropped) when ``cond_dim=None``.

        Returns:
            Tuple ``(x, log_det)`` with ``x`` of shape ``(n_dims,)`` and a
            scalar ``log_det``.
        """
        if self.cond_shape is None:
            condition = None
        return self._coupling.inverse_and_log_det(jnp.asarray(y), condition)


__all__ = ["DeepSigmoidCoupling"]
