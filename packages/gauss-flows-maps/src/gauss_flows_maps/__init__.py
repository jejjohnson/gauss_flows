"""Invertible and conditioned maps for normalizing flows.

Bijections, surjections, conditioning, monotone inverses, maps on the sphere and
reparametrisations. A Core-layer package: among the stack's libraries it imports only
functax. Every public name is reached through its module, e.g.
``from gauss_flows_maps.bijections import AffineCoupling``.
"""

from __future__ import annotations

from gauss_flows_maps import (
    bijections,
    conditioning,
    monotone,
    reparam,
    sphere,
    surjections,
)


__version__ = "0.2.1"  # x-release-please-version

__all__ = ["bijections", "conditioning", "monotone", "reparam", "sphere", "surjections"]
