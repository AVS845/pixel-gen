"""The colors a cap and its decoration can be given after generation."""
import colorsys

import numpy as np

from markers import CAP, DETAIL
from palette import PALETTE

# name: (hue in degrees, lightness). Lightness differs so each hue reads as itself.
HUES = {
    # primary
    "red": (0, 0.45), "yellow": (56, 0.50), "blue": (225, 0.48),
    # secondary
    "orange": (30, 0.52), "green": (120, 0.36), "purple": (275, 0.42),
    # tertiary
    "vermilion": (15, 0.48), "amber": (43, 0.50), "chartreuse": (85, 0.43),
    "teal": (180, 0.40), "violet": (250, 0.52), "magenta": (320, 0.48),
}
VARIANTS = {"light": 0.20, "normal": 0.0, "dark": -0.18}
SATURATION = 0.75

COLOR_NAMES = [hue if variant == "normal" else f"{variant} {hue}"
               for hue in HUES for variant in VARIANTS]


def shades(name):
    """Shadow, normal and highlight RGB for a color such as "teal" or "dark red"."""
    *variant, hue_name = name.split()
    hue, lightness = HUES[hue_name]
    lightness += VARIANTS[variant[0] if variant else "normal"]
    levels = [lightness * 0.62, lightness, min(lightness + 0.22, 0.92)]
    return np.array([np.round(np.array(colorsys.hls_to_rgb(hue / 360, level, SATURATION)) * 255)
                     for level in levels], dtype=np.uint8)


def recolored_palette(cap, detail):
    palette = PALETTE.copy()
    palette[CAP] = shades(cap)
    palette[DETAIL] = shades(detail)
    return palette
