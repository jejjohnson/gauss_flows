"""Normalizing-flow models built on gauss_flows_maps.

Flows, filters, base distributions, fitting and information-theoretic measures.
Every public name is reached through its module, e.g.
``from gauss_flows_models.flows import gaussianization_flow``.
"""

from __future__ import annotations

from gauss_flows_models import distributions, filters, flows, inference, info_theory


__version__ = "0.3.2"  # x-release-please-version

__all__ = ["distributions", "filters", "flows", "inference", "info_theory"]
