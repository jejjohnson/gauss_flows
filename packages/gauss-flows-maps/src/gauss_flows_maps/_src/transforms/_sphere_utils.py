"""Utilities for spherical transforms on ``S^d ⊂ ℝ^{d+1}``."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def _safe_normalize(x: Array) -> Array:
    # Promote integer inputs to float so ``jnp.finfo(...).tiny`` works and
    # so the returned unit vector is a proper floating array regardless of
    # how the caller typed their input.
    x = jnp.asarray(x)
    x = x.astype(jnp.result_type(x.dtype, float))
    norm = jnp.maximum(jnp.linalg.norm(x), jnp.finfo(x.dtype).tiny)
    return x / norm


def tangent_basis(x: Array) -> Array:
    """Return an orthonormal basis of the tangent space ``Tₓ Sᵈ``.

    Uses a Householder reflection that maps ``x`` to ``±e₁`` and then takes
    columns ``2..d+1`` of that orthogonal matrix.

    Args:
        x: A point in ``ℝ^{d+1}`` (normalised internally to the sphere),
            shape ``(d+1,)``.

    Returns:
        Tangent basis ``E`` of shape ``(d+1, d)`` with ``Eᵀ E = I`` and
        ``xᵀ E = 0``.

    Shape:
        Input: ``(d+1,)``.
        Output: ``(d+1, d)`` with ``Eᵀ E = I`` and ``xᵀ E = 0``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gauss_flows_maps.sphere import tangent_basis
        >>> x = jnp.array([0.0, 0.0, 1.0])
        >>> tangent_basis(x).shape
        (3, 2)
    """

    x_unit = _safe_normalize(x)
    d_plus_1 = x_unit.shape[0]
    e1 = jnp.eye(d_plus_1, dtype=x_unit.dtype)[:, 0]
    sign = jnp.where(x_unit[0] >= 0, 1.0, -1.0).astype(x_unit.dtype)
    v = x_unit + sign * e1
    v_norm2 = jnp.maximum(jnp.dot(v, v), jnp.finfo(x_unit.dtype).tiny)
    householder = (
        jnp.eye(d_plus_1, dtype=x_unit.dtype) - 2.0 * jnp.outer(v, v) / v_norm2
    )
    return householder[:, 1:]


def expmap_sphere(
    x: Array,
    v: Array,
) -> Array:
    """Map a tangent vector at ``x`` to the sphere via the exponential map.

    ``expmap(x, v) = x·cos(‖v‖) + v·sin(‖v‖) / ‖v‖`` with the ``sin(r) / r``
    factor evaluated via ``sinc`` for stability at ``r → 0``. The component
    of ``v`` along ``x`` is removed first, so ``v`` need not be exactly
    tangent.

    Args:
        x: Base point in ``ℝ^{d+1}`` (normalised internally), shape ``(d+1,)``.
        v: Tangent vector at ``x``, shape ``(d+1,)``.

    Returns:
        The point ``expmap(x, v)`` on the sphere, shape ``(d+1,)``.

    Shape:
        ``x`` and ``v`` are single events of shape ``(d+1,)``.
        Returns a single point on the sphere with shape ``(d+1,)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gauss_flows_maps.sphere import expmap_sphere
        >>> x = jnp.array([0.0, 0.0, 1.0])
        >>> v = jnp.array([0.1, 0.0, 0.0])
        >>> expmap_sphere(x, v).shape
        (3,)
    """

    x_unit = _safe_normalize(x)
    v_tangent = v - x_unit * jnp.dot(x_unit, v)
    radius = jnp.linalg.norm(v_tangent)
    scale = jnp.sinc(radius / jnp.pi)
    y = jnp.cos(radius) * x_unit + scale * v_tangent
    return _safe_normalize(y)


def logmap_sphere(
    x: Array,
    y: Array,
) -> Array:
    """Return the tangent vector at ``x`` whose exp-map reaches ``y``.

    Inverse of `expmap_sphere`: ``expmap(x, logmap(x, y)) ≈ y``. The
    log map is not uniquely defined when ``y`` is antipodal to ``x``; this
    implementation returns ``π · e`` for a deterministic tangent direction
    ``e`` obtained from `tangent_basis`, which at least satisfies
    ``‖logmap‖ == π`` (the geodesic distance to the antipode) and is
    continuous under perturbations of ``x``.

    Args:
        x: Base point on the sphere in ``ℝ^{d+1}`` (normalised internally),
            shape ``(d+1,)``.
        y: Target point on the sphere, shape ``(d+1,)``.

    Returns:
        The tangent vector in ``Tₓ Sᵈ`` reaching ``y``, shape ``(d+1,)``.

    Shape:
        ``x`` and ``y`` are single points on the sphere with shape ``(d+1,)``.
        Returns a tangent vector in ``Tₓ Sᵈ`` with shape ``(d+1,)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gauss_flows_maps.sphere import expmap_sphere, logmap_sphere
        >>> x = jnp.array([0.0, 0.0, 1.0])
        >>> v = jnp.array([0.1, 0.0, 0.0])
        >>> y = expmap_sphere(x, v)
        >>> logmap_sphere(x, y).shape
        (3,)
    """

    x_unit = _safe_normalize(x)
    y_unit = _safe_normalize(y)
    cosine = jnp.clip(jnp.dot(x_unit, y_unit), -1.0, 1.0)
    tangent = y_unit - cosine * x_unit
    tangent_sq = jnp.sum(tangent * tangent)
    # Double-where on ``tangent_sq`` so ``jnp.sqrt`` and the division have
    # finite gradients even at ``y == x`` (where ``tangent == 0``). The
    # ``arctan2`` form avoids the ``arccos`` boundary singularity at
    # ``cosine == ±1`` (whose derivative is ``-∞``) which would otherwise leak
    # NaN via ``0 · ∞`` in the inactive branch of the ``where``.
    eps_sq = jnp.asarray(
        jnp.finfo(tangent.dtype).eps ** 2,
        dtype=tangent.dtype,
    )
    is_nonzero = tangent_sq > eps_sq
    safe_tangent_sq = jnp.where(is_nonzero, tangent_sq, 1.0)
    safe_norm = jnp.sqrt(safe_tangent_sq)
    angle = jnp.arctan2(safe_norm, cosine)
    scale = jnp.where(is_nonzero, angle / safe_norm, 1.0)
    generic = scale * tangent

    # Antipodal fallback fires only at the true singularity ``y == -x``
    # (tangent exactly zero with ``cosine < 0``). Near-antipodal points with
    # ``cosine`` close to but not exactly ``-1`` still have a well-defined
    # shortest-geodesic tangent that the generic branch computes correctly;
    # triggering the fallback on those would snap them to an arbitrary
    # π-length direction and break ``expmap(x, logmap(x, y)) ≈ y``.
    is_antipodal = (~is_nonzero) & (cosine < 0.0)
    antipodal_direction = jnp.pi * tangent_basis(x_unit)[:, 0]
    return jnp.where(is_antipodal, antipodal_direction, generic)


__all__ = ["expmap_sphere", "logmap_sphere", "tangent_basis"]
