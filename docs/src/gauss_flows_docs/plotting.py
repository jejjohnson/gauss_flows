"""One look for every tutorial figure.

Colours are matplotlib's default cycle, so a figure that uses none of these
helpers still matches: data in ``C0``, the latent (Gaussianized) side in ``C1``
and the standard-normal reference as a black dashed line. ``use_compact_figures``
keeps the executed notebooks small by storing each figure as a palette PNG.
"""

from __future__ import annotations

import io
from functools import partial
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image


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


def compact_png(fig: Figure, *, colors: int = 256, dpi: int = 100) -> bytes:
    """Render a figure as a palette PNG, about a third of the size of matplotlib's.

    A plot uses few distinct colours, so mapping it onto an adaptive palette of
    ``colors`` entries (median cut, no dithering) keeps lines, text and colour
    maps visually unchanged while the stored image shrinks severalfold.

    Args:
        fig: The figure to render.
        colors: Palette size, at most 256.
        dpi: Resolution; at 100 a ``figsize=(12, 5)`` figure is 1200 pixels wide.

    Returns:
        The PNG file as bytes.
    """
    rendered = io.BytesIO()
    fig.savefig(rendered, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    rgb = Image.open(rendered).convert("RGB")
    palette = rgb.quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    compact = io.BytesIO()
    palette.save(compact, format="PNG", optimize=True)
    return compact.getvalue()


def use_compact_figures(*, colors: int = 256, dpi: int = 100) -> None:
    """Make IPython store every matplotlib figure as a ``compact_png``.

    Call once, in the notebook's setup cell; ``plt.show()`` then emits the
    palette PNG. Does nothing outside IPython.

    Args:
        colors: Palette size, at most 256.
        dpi: Resolution of the stored image.
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return
    ipython = get_ipython()
    if ipython is None:
        return
    # The inline backend is activated lazily, at the first figure, and activating
    # it re-registers its own PNG formatter; activate it now so ours stays.
    ipython.run_line_magic("matplotlib", "inline")
    png_formatter = ipython.display_formatter.formatters["image/png"]
    png_formatter.for_type(Figure, partial(compact_png, colors=colors, dpi=dpi))
