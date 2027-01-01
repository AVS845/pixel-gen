"""Shows what temperature does: one row per temperature, several samples in each."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from colors import recolored_palette
from generate import generate

TEMPS = [0.3, 0.6, 0.9, 1.2, 1.5]
SAMPLES = 6  # per temperature and label combination
# Detail, shape, stem and the cap color to show it in
COMBOS = [
    ("big spots", "round dome", "bulb", "red"),
    ("vertical stripes", "wide flat", "curved", "blue"),
]
OUT_PATH = Path("generated_imgs/maskgit_temperatures.png")

SCALE = 6
SPRITE = 16 * SCALE
PAD = 8
MARGIN = 64  # left edge, for the temperature labels
HEADER = 24  # top edge, for the label combinations
GAP = 32  # between the two combinations


def to_image(tokens, palette):
    # Token 0 is transparent, so it gets a clear entry ahead of the palette
    rgba = np.zeros((len(palette) + 1, 4), dtype=np.uint8)
    rgba[1:, :3] = palette
    rgba[1:, 3] = 255
    img = Image.fromarray(rgba[tokens.numpy()].reshape(16, 16, 4))
    return img.resize((SPRITE, SPRITE), Image.Resampling.NEAREST)


if __name__ == "__main__":
    torch.manual_seed(0)

    block = SAMPLES * (SPRITE + PAD)
    width = MARGIN + len(COMBOS) * block + (len(COMBOS) - 1) * GAP + PAD
    height = HEADER + len(TEMPS) * (SPRITE + PAD) + PAD
    sheet = Image.new("RGBA", (width, height), (40, 44, 52, 255))
    draw = ImageDraw.Draw(sheet)
    text = (220, 220, 220, 255)

    for c, (detail, shape, stem, cap) in enumerate(COMBOS):
        left = MARGIN + c * (block + GAP)
        draw.text((left, 6), f"{detail}, {shape}, {stem}", fill=text, font_size=14)
        palette = recolored_palette(cap, detail)

        for row, temp in enumerate(TEMPS):
            top = HEADER + row * (SPRITE + PAD)
            draw.text((10, top + SPRITE // 2 - 8), f"{temp}", fill=text, font_size=16)
            for i in range(SAMPLES):
                sprite = to_image(generate(detail, shape, stem, temperature=temp), palette)
                sheet.paste(sprite, (left + i * (SPRITE + PAD), top), mask=sprite)
            print(f"{detail}: temperature {temp} done")

    OUT_PATH.parent.mkdir(exist_ok=True)
    sheet.save(OUT_PATH)
    print(f"Saved {OUT_PATH}")
