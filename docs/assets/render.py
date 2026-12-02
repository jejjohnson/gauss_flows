"""Render the gauss_flows README assets: the three icons and the logo.

Every output is a plain SVG written next to this file. The icons share the
stack's tile (a 120-unit rounded square, r = 26, white glyph), each in its own
gradient, and each package gets its own glyph:

    gauss_flows         banana contours sent to circles by a flow
    gauss-flows-maps    a square sent to a parallelogram, |det J|
    gauss-flows-models  a bell curve and its samples

The banana is computed, not drawn: its contours are the circles beside it under
one map that stretches, bends and tilts them, so the two shapes are the same
contours before and after the flow. The logo (the repository icon and the
wordmark) comes in a light and a dark variant for GitHub's ``<picture>`` /
``prefers-color-scheme`` switch. The docs' schematics are drawn in geostack.

Run from the repo root:

    uv run python docs/assets/render.py
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from cyclopts import App
from loguru import logger


OUT = Path(__file__).resolve().parent
app = App(help="Write the gauss_flows icons and logo as SVGs.")

SANS = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
W = "#FFFFFF"

# One gradient per icon, from the top-left corner to the bottom-right one.
GRADIENT = {
    "icon": ("#14B8A6", "#4338CA"),
    "icon-maps": ("#38BDF8", "#0F766E"),
    "icon-models": ("#A78BFA", "#4338CA"),
}
TEXT = {"light": "#1F2937", "dark": "#E5E7EB"}
ACCENT = {"light": "#0F766E", "dark": "#5EEAD4"}

# The latent contours u² + v² = r²: (radius, stroke width, stroke opacity).
CONTOURS = [(2.6, 2.4, 0.4), (1.7, 2.6, 0.65), (0.8, 3.2, 0.95)]


# ---------------------------------------------------------------- shapes


def _path(points: list[tuple[float, float]], close: bool = False) -> str:
    """An SVG path through the points, closed when asked."""
    body = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return body + (" Z" if close else "")


def _contour(warp: Callable[[float, float], tuple[float, float]], radius: float) -> str:
    """The image under ``warp`` of the latent circle of this radius."""
    angles = [2 * math.pi * i / 90 for i in range(90)]
    points = [warp(radius * math.cos(a), radius * math.sin(a)) for a in angles]
    return _path(points, close=True)


def _contours(warp: Callable[[float, float], tuple[float, float]]) -> str:
    """The three latent contours under ``warp``, the outer one lightly filled."""
    out = ""
    for idx, (radius, width, opacity) in enumerate(CONTOURS):
        fill = f'fill="{W}" fill-opacity="0.18"' if idx == 0 else 'fill="none"'
        out += (
            f'<path d="{_contour(warp, radius)}" {fill} stroke="{W}" '
            f'stroke-width="{width}" stroke-opacity="{opacity}" '
            f'stroke-linejoin="round"/>'
        )
    return out


def _banana(u: float, v: float) -> tuple[float, float]:
    """The data side: stretch along u, squeeze along v, bend the arms, tilt.

    x = (a u, b v + c (u² − r̄²/2)), with r̄ the outer radius so the shape is
    centred, then rotated by 28° and moved to (38, 72); screen y grows downwards.
    """
    scale, bend, tilt = 7.2, 0.42, math.radians(-28.0)
    x = 1.25 * scale * u
    y = 0.62 * scale * v + bend * scale * (u * u - 2.6 * 2.6 / 2)
    rotated_x = x * math.cos(tilt) - y * math.sin(tilt)
    rotated_y = x * math.sin(tilt) + y * math.cos(tilt)
    return 38 + rotated_x, 72 + rotated_y


def _circle(u: float, v: float) -> tuple[float, float]:
    """The latent side: the same circles, at (96, 70)."""
    return 96 + 6.4 * u, 70 + 6.4 * v


def _gauss(x0: float, x1: float, base: float, height: float, mu: float, sd: float):
    """Points of a bell curve of this height over the baseline."""
    xs = [x0 + (x1 - x0) * i / 60 for i in range(61)]
    return [(x, base - height * math.exp(-0.5 * ((x - mu) / sd) ** 2)) for x in xs]


# ---------------------------------------------------------------- glyphs
# Each glyph draws on the 128-unit icon canvas; the tile spans 4..124.


def glyph_flow() -> str:
    """Banana contours, an arrow over them, and the circles they come from."""
    arrow = (
        f'<path d="M50 30 C62 20 74 20 84 30" fill="none" stroke="{W}" '
        f'stroke-width="3.4" stroke-linecap="round"/>'
        f'<path d="M79 31 L86 32 L86 25" fill="none" stroke="{W}" '
        f'stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    return _contours(_banana) + arrow + _contours(_circle)


def glyph_map() -> str:
    """A square sent to a parallelogram, and the volume change |det J|."""
    return (
        f'<rect x="18" y="44" width="34" height="34" rx="3" fill="{W}" '
        f'fill-opacity="0.25" stroke="{W}" stroke-width="3.6"/>'
        f'<path d="M74 34 L110 46 L104 90 L80 78 Z" fill="{W}" fill-opacity="0.25" '
        f'stroke="{W}" stroke-width="3.6" stroke-linejoin="round"/>'
        f'<path d="M56 61 L70 61" stroke="{W}" stroke-width="3.6" '
        f'stroke-linecap="round"/>'
        f'<path d="M65 55 L71 61 L65 67" fill="none" stroke="{W}" stroke-width="3.6" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
        f'<text x="64" y="112" text-anchor="middle" font-family="{SANS}" '
        f'font-size="17" font-weight="700" fill="{W}">|det J|</text>'
    )


def glyph_density() -> str:
    """A bell curve with its samples underneath."""
    bell = _gauss(16, 112, 92, 52, 64, 15)
    dots = "".join(
        f'<circle cx="{x}" cy="106" r="3.6" fill="{W}"/>'
        for x in [38, 50, 57, 62, 66, 71, 78, 90]
    )
    return (
        f'<path d="{_path(bell)} L112 92 L16 92 Z" fill="{W}" fill-opacity="0.25"/>'
        f'<path d="{_path(bell)}" fill="none" stroke="{W}" stroke-width="4.5" '
        f'stroke-linecap="round" stroke-linejoin="round"/>' + dots
    )


GLYPHS = {
    "icon": ("gauss_flows", glyph_flow),
    "icon-maps": ("gauss-flows-maps", glyph_map),
    "icon-models": ("gauss-flows-models", glyph_density),
}


# ---------------------------------------------------------------- files


def tile(gradient_id: str, colours: tuple[str, str], glyph: str) -> str:
    """The rounded square in its gradient, with the glyph on top."""
    start, stop = colours
    return (
        f'<defs><linearGradient id="{gradient_id}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{start}"/><stop offset="1" stop-color="{stop}"/>'
        f"</linearGradient></defs>"
        f'<rect x="4" y="4" width="120" height="120" rx="26" '
        f'fill="url(#{gradient_id})"/>' + glyph
    )


def icon_svg(name: str) -> str:
    """One 128-unit icon."""
    label, glyph = GLYPHS[name]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" '
        f'viewBox="0 0 128 128" role="img" aria-label="{label}">\n'
        f"<title>{label}</title>\n" + tile(name, GRADIENT[name], glyph()) + "\n</svg>\n"
    )


def logo_svg(theme: str) -> str:
    """The repository icon and the wordmark, for a light or a dark page."""
    wordmark = (
        f'<text x="154" y="92" font-family="{SANS}" font-size="64" font-weight="700" '
        f'letter-spacing="-1.5" fill="{TEXT[theme]}">gauss'
        f'<tspan fill="{ACCENT[theme]}">_flows</tspan></text>'
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="620" height="140" '
        'viewBox="0 0 620 140" role="img" aria-label="gauss_flows">\n'
        "<title>gauss_flows</title>\n"
        '<g transform="translate(6 6)">'
        + tile(f"logo-{theme}", GRADIENT["icon"], glyph_flow())
        + "</g>"
        + wordmark
        + "\n</svg>\n"
    )


@app.default
def render() -> None:
    """Write the three icons and the light and dark logos next to this file."""
    for name in GLYPHS:
        path = OUT / f"{name}.svg"
        path.write_text(icon_svg(name))
        logger.info("wrote {}", path.name)
    for theme in ("light", "dark"):
        path = OUT / f"logo-{theme}.svg"
        path.write_text(logo_svg(theme))
        logger.info("wrote {}", path.name)


if __name__ == "__main__":
    app()
