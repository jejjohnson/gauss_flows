"""Invertible and conditioned maps for normalizing flows.

Bijections, surjections, conditioning, monotone inverses and maps on the sphere. A
Core-layer package: among the stack's libraries it imports only functax. Every public
name is reached through its module, e.g.
``from gauss_flows_maps.bijections import AffineCoupling``.
"""

from __future__ import annotations

from gauss_flows_maps import bijections, conditioning, monotone, sphere, surjections


__version__ = "0.2.0"  # x-release-please-version

__all__ = ["bijections", "conditioning", "monotone", "sphere", "surjections"]
