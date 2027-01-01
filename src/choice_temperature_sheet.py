"""Shows what choice temperature does: one row per value, several samples in each."""
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from colors import recolored_palette
from dataset import DETAILS, SHAPES, STEMS
from generate import TEMP, generate
from temperature_sheet import COMBOS, GAP, HEADER, MARGIN, PAD, SAMPLES, SPRITE, to_image

CHOICE_TEMPS = [0.0, 1.0, 2.0, 4.5]  # 0 means no noise
MEASURE_SAMPLES = 4  # per label combination, for the difference numbers
OUT_PATH = Path("generated_imgs/maskgit_choice_temperatures.png")


def median_difference(choice_temp):
    """Median number of pixels that differ between two samples with the same labels."""
    differences = []
    for detail in DETAILS:
        for shape in SHAPES:
            for stem in STEMS:
                samples = [
                    generate(detail, shape, stem, temperature=TEMP, choice_temperature=choice_temp)
                    for _ in range(MEASURE_SAMPLES)
                ]
                differences += [(a != b).sum().item() for a, b in combinations(samples, 2)]
    return np.median(differences)


if __name__ == "__main__":
    block = SAMPLES * (SPRITE + PAD)
    width = MARGIN + len(COMBOS) * block + (len(COMBOS) - 1) * GAP + PAD
    height = HEADER + len(CHOICE_TEMPS) * (SPRITE + PAD) + PAD
    sheet = Image.new("RGBA", (width, height), (40, 44, 52, 255))
    draw = ImageDraw.Draw(sheet)
    text = (220, 220, 220, 255)

    for c, (detail, shape, stem, cap) in enumerate(COMBOS):
        left = MARGIN + c * (block + GAP)
        draw.text((left, 6), f"{detail}, {shape}, {stem}", fill=text, font_size=14)
        palette = recolored_palette(cap, detail)

        for row, choice_temp in enumerate(CHOICE_TEMPS):
            top = HEADER + row * (SPRITE + PAD)
            draw.text((10, top + SPRITE // 2 - 8), f"{choice_temp}", fill=text, font_size=16)
            # The same seed in every row, so only the choice temperature changes
            torch.manual_seed(c)
            for i in range(SAMPLES):
                tokens = generate(detail, shape, stem, temperature=TEMP, choice_temperature=choice_temp)
                sprite = to_image(tokens, palette)
                sheet.paste(sprite, (left + i * (SPRITE + PAD), top), mask=sprite)

    OUT_PATH.parent.mkdir(exist_ok=True)
    sheet.save(OUT_PATH)
    print(f"Saved {OUT_PATH}")

    print(f"Median pixels differing (of 256), temperature {TEMP}:")
    for choice_temp in CHOICE_TEMPS:
        torch.manual_seed(0)
        print(f"  choice temperature {choice_temp}: {median_difference(choice_temp)}", flush=True)
