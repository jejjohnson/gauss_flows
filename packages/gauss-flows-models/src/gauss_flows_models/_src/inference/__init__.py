"""Inference utilities: training loops.

- `.train` holds the loss, `negative_log_likelihood`, and the loop around it,
  `fit_gaussianization_flow`.

The NumPyro bridges (a flow as a NumPyro distribution, a flow-based SVI guide and
a NumPyro distribution as a flow base) live in ``pyrox_flows``.
"""

from gauss_flows_models._src.inference.train import (
    fit_gaussianization_flow,
    negative_log_likelihood,
)


__all__ = ["fit_gaussianization_flow", "negative_log_likelihood"]
