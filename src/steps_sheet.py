"""Shows what the number of sampling steps does: the same mushrooms at each step count."""
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from colors import recolored_palette
from generate import TEMP, generate
from temperature_sheet import PAD, SPRITE, to_image

STEP_COUNTS = [1, 2, 4, 8, 16, 32, 64]
# Detail, shape, stem and the cap color to show it in
ROWS = [
    ("big spots", "round dome", "bulb", "red"),
    ("vertical stripes", "wide flat", "curved", "blue"),
]
OUT_PATH = Path("generated_imgs/maskgit_steps.png")
HEADER = 24  # top edge, for the step counts
CAPTION = 20  # space above each row for its labels


if __name__ == "__main__":
    row_height = CAPTION + SPRITE + PAD
    width = PAD + len(STEP_COUNTS) * (SPRITE + PAD)
    height = HEADER + len(ROWS) * row_height + PAD
    sheet = Image.new("RGBA", (width, height), (40, 44, 52, 255))
    draw = ImageDraw.Draw(sheet)
    text = (220, 220, 220, 255)

    for i, steps in enumerate(STEP_COUNTS):
        left = PAD + i * (SPRITE + PAD)
        label = "1 step" if steps == 1 else f"{steps} steps"
        draw.text((left + SPRITE // 2, 6), label, fill=text, font_size=14, anchor="ma")

    for row, (detail, shape, stem, cap) in enumerate(ROWS):
        top = HEADER + row * row_height
        draw.text((PAD, top), f"{detail}, {shape}, {stem}", fill=text, font_size=14)
        palette = recolored_palette(cap, detail)

        for i, steps in enumerate(STEP_COUNTS):
            # The same seed in every column, so only the step count changes
            torch.manual_seed(0)
            tokens = generate(detail, shape, stem, temperature=TEMP, steps=steps)
            sprite = to_image(tokens, palette)
            sheet.paste(sprite, (PAD + i * (SPRITE + PAD), top + CAPTION), mask=sprite)

    OUT_PATH.parent.mkdir(exist_ok=True)
    sheet.save(OUT_PATH)
    print(f"Saved {OUT_PATH}")
