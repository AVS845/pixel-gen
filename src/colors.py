"""The colors a cap and its decoration can be given after generation."""
import numpy as np

from markers import CAP, DETAIL
from palette import PALETTE

# name: shadow, normal and highlight RGB, measured from the first, natural-colored mushrooms
CAP_COLORS = {
    "red": [(107, 23, 23), (193, 35, 31), (240, 135, 129)],
    "orange": [(187, 65, 23), (232, 119, 35), (247, 180, 98)],
    "yellow": [(195, 116, 37), (245, 201, 68), (251, 233, 163)],
    "brown": [(82, 40, 25), (156, 86, 41), (215, 149, 89)],
    "green": [(36, 73, 47), (76, 165, 72), (129, 199, 89)],
    "blue": [(33, 50, 100), (63, 125, 190), (127, 210, 243)],
    "white": [(142, 127, 118), (235, 230, 228), (255, 255, 255)],
}
TAN = [(145, 119, 94), (186, 154, 132), (209, 189, 169)]

# Stripes are a lighter shade of the cap. Yellow and white have no visible lighter
# shade, so they get darker stripes instead.
STRIPE_COLORS = {
    "red": [(193, 35, 31), (240, 135, 129), (250, 195, 190)],
    "orange": [(232, 119, 35), (247, 180, 98), (252, 215, 160)],
    "yellow": CAP_COLORS["orange"],
    "brown": [(156, 86, 41), (215, 149, 89), (235, 190, 140)],
    "green": [(76, 165, 72), (129, 199, 89), (180, 225, 130)],
    "blue": [(63, 125, 190), (127, 210, 243), (190, 232, 250)],
    "white": TAN,
}
SPOT_PATTERNS = ("small spots", "big spots")


def decoration_shades(cap, pattern):
    """White spots (brown on a white cap), or stripes to match the cap for other patterns."""
    if pattern in SPOT_PATTERNS:
        return CAP_COLORS["brown" if cap == "white" else "white"]
    return STRIPE_COLORS[cap]


def recolored_palette(cap, pattern):
    """The palette with a cap color such as "red", decorated to suit the pattern."""
    palette = PALETTE.copy()
    palette[CAP] = np.array(CAP_COLORS[cap], dtype=np.uint8)
    palette[DETAIL] = np.array(decoration_shades(cap, pattern), dtype=np.uint8)
    return palette
