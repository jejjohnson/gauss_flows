"""ODE helpers for continuous-time bijections: FFJORD's adaptive diffrax solve.

The solve stays here rather than in integrix (audited in gauss_flows#176).
integrix's adjoint specs do not fit one adaptive solve:
`integrix.adjoint.to_diffrax_adjoint` refuses `Truncated` (truncation belongs
to an outer rollout) and does not resolve `Checkpointed`, which integrix maps
to ``diffrax.RecursiveCheckpointAdjoint(checkpoints=⌈N / k⌉)`` only inside
`integrix.march.run`, where the step count N is known; FFJORD's
``PIDController`` solve has no N. `integrix.march.run` takes constant steps
only, and `integrix.march.DiffraxForwardModel` passes no ``args``, so neither
carries FFJORD's packed condition. What does fit, passing a diffrax adjoint
through, needs no integrix. integrix v0.0.13 also pins gaussx v0.6.12, which
conflicts with the gaussx v0.8.4 that FFJORD's divergence uses.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import diffrax
import jax
import jax.numpy as jnp
from jax import Array


_AdjointName = Literal["recursive_checkpoint", "backsolve", "direct"]
_SolverName = Literal["dopri5", "tsit5", "heun"]


def solve_augmented_dynamics(
    augmented_vector_field: Callable[
        [Array, tuple[Array, Array], Array | None], tuple[Array, Array]
    ],
    *,
    x0: Array,
    condition: Array | None,
    t0: float,
    t1: float,
    solver: _SolverName,
    adjoint: _AdjointName,
    rtol: float,
    atol: float,
) -> tuple[Array, Array]:
    """Solve the augmented state ``(x, log_det)`` over ``[t0, t1]``."""
    if t0 == t1:
        return x0, jnp.zeros((), dtype=x0.dtype)

    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(augmented_vector_field),
        solver=_resolve_solver(solver),
        t0=t0,
        t1=t1,
        dt0=_initial_step_size(t0, t1),
        y0=(x0, jnp.zeros((), dtype=x0.dtype)),
        args=condition,
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=_resolve_stepsize_controller(solver, rtol=rtol, atol=atol),
        adjoint=_resolve_adjoint(adjoint),
    )
    # SaveAt(t1=True) stores a length-1 trajectory per leaf, so [-1] extracts
    # the terminal state from each of (x_traj, log_det_traj).
    x_final, log_det_final = jax.tree_util.tree_map(lambda leaf: leaf[-1], solution.ys)
    return x_final, log_det_final


def _initial_step_size(t0: float, t1: float) -> float:
    span = t1 - t0
    # Start with a modest fraction of the interval so adaptive solvers have a
    # stable first guess without exposing another FFJORD hyperparameter.
    return span / 64.0


def _resolve_solver(solver: _SolverName):
    if solver == "tsit5":
        return diffrax.Tsit5()
    if solver == "dopri5":
        return diffrax.Dopri5()
    if solver == "heun":
        return diffrax.Heun()
    raise ValueError("solver must be 'dopri5', 'tsit5', or 'heun'.")


def _resolve_adjoint(adjoint: _AdjointName):
    if adjoint == "recursive_checkpoint":
        return diffrax.RecursiveCheckpointAdjoint()
    if adjoint == "backsolve":
        return diffrax.BacksolveAdjoint()
    if adjoint == "direct":
        return diffrax.DirectAdjoint()
    raise ValueError(
        "adjoint must be 'recursive_checkpoint', 'backsolve', or 'direct'."
    )


def _resolve_stepsize_controller(
    solver: _SolverName,
    *,
    rtol: float,
    atol: float,
):
    del solver  # PIDController works for every solver we expose (incl. Heun).
    return diffrax.PIDController(rtol=rtol, atol=atol)


__all__ = ["solve_augmented_dynamics"]
