"""One look for every tutorial figure.

Colours are matplotlib's default cycle, so a figure that uses none of these
helpers still matches: data in ``C0``, the latent (Gaussianized) side in ``C1``
and the standard-normal reference as a black dashed line.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes


#: colour of the standard-normal reference curve φ(z)
REF_COLOR = "k"
#: colour of anything in data space x
DATA_COLOR = "C0"
#: colour of anything in latent space z
LATENT_COLOR = "C1"

#: keyword arguments for a scatter of samples
SCATTER_KW: dict[str, Any] = {"s": 10, "alpha": 0.4, "edgecolors": "none"}
#: keyword arguments for the φ(z) reference curve
GAUSS_KW: dict[str, Any] = {"color": REF_COLOR, "lw": 1.5, "ls": "--"}


def style_ax(ax: Axes) -> None:
    """Give an axis a light major and minor grid.

    Args:
        ax: The axis to style, changed in place.
    """
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.1)
    ax.minorticks_on()


def standard_normal_pdf(z: np.ndarray) -> np.ndarray:
    """Standard-normal density for overlay curves.

    φ(z) = (2π)^(-1/2) exp(-z² / 2)

    Args:
        z: Points to evaluate at, any shape.

    Returns:
        φ(z), the same shape as ``z``.
    """
    z = np.asarray(z)
    return np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
