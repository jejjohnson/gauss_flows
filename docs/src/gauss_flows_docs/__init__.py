"""Shared helpers for the gauss_flows tutorials.

This package lives in the docs workspace (``docs/pyproject.toml``) and is never
published or imported by ``gauss_flows_maps`` or ``gauss_flows_models``. Every
notebook imports from it so the figures look the same across the curriculum.
"""

from __future__ import annotations

from gauss_flows_docs import environment, plotting


__all__ = ["environment", "plotting"]
