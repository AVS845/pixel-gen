"""How a training image's pixels are split into mushroom parts.

Caps are generated red with blue decoration, so hue says which part a pixel is.
"""
import numpy as np
from matplotlib.colors import rgb_to_hsv

# Where each part's shades sit in PALETTE, ordered shadow, normal, highlight
OUTLINE = slice(0, 1)
STEM = slice(1, 4)
CAP = slice(4, 7)
DETAIL = slice(7, 10)


def marker_masks(rgb):
    """Return boolean masks of the red (cap) and blue (decoration) pixels."""
    hsv = rgb_to_hsv(np.asarray(rgb, dtype=np.float64) / 255)
    hue, sat, value = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]

    bright = value > 0.25                                   # darker than this counts as outline
    cap = bright & (sat > 0.3) & ((hue < 18) | (hue > 335))
    detail = bright & (sat > 0.35) & (hue > 190) & (hue < 250)
    return cap, detail
