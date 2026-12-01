"""Inference utilities: training loops.

- `.train` wraps ``flowjax.train.fit_to_data`` with Gaussianization defaults.

The NumPyro bridges (a flow as a NumPyro distribution, a flow-based SVI guide and
a NumPyro distribution as a flow base) live in ``pyrox_flows``.
"""

from gauss_flows_models._src.inference.train import fit_gaussianization_flow


__all__ = ["fit_gaussianization_flow"]
