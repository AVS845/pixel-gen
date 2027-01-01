from pathlib import Path
from contact_sheet import create_sprite_sheet
import torch
from model import SpriteTransformer
from device import get_device
import numpy as np
from palette import PALETTE
from PIL import Image
from colors import CAP_COLORS, recolored_palette
from dataset import DETAILS, SHAPES, STEMS, label_tokens, MASK_TOKEN, LABELS
import math

TEMP = 0.9
CHOICE_TEMP = 1.0
STEPS = 32

OUT_DIR = Path("generated_imgs/mushroom_maskgit")
OUT_NAME = "maskgit_mushroom_contact.png"

device = "cpu"

model = SpriteTransformer().to(device)
model.load_state_dict(torch.load("models/mushroom_maskgit.pt", map_location="cpu"))
model.eval()

def generate(detail, shape, stem, temperature=1.0, steps=STEPS, choice_temperature=CHOICE_TEMP):
    labels = label_tokens({"detail": detail, "shape": shape, "stem": stem})
    mask_block = torch.full((1, 256), MASK_TOKEN, device=device)
    tokens = torch.cat([torch.tensor([labels]), mask_block], dim=1)

    with torch.no_grad():
        for step in range(steps):
            logits = model(tokens)

            logits = logits[:, len(LABELS):]

            probs = torch.softmax(logits / temperature, dim=-1)

            current = tokens[0, len(LABELS):]
            sampled = torch.multinomial(probs.squeeze(0), num_samples=1).squeeze(1)

            mask = current == MASK_TOKEN

            sample = torch.where(mask, sampled, current)

            confidence = probs.squeeze(0)[torch.arange(256), sample]

            noise_scale = choice_temperature * (1 - (step + 1) / steps)
            gumbel = -torch.log(-torch.log(torch.rand(256).clamp_min(1e-9)))
            confidence = torch.log(confidence) + noise_scale * gumbel

            confidence = confidence.masked_fill(~mask, float("inf"))

            n_masked = int(256 * math.cos(math.pi / 2 * (step + 1) / steps))
            lowest = torch.topk(confidence, n_masked, largest=False).indices

            sample[lowest] = MASK_TOKEN
            tokens[0, len(LABELS):] = sample

    return sample.cpu()

def save_image(tokens, palette=PALETTE, filename="generated_imgs/generated.png"):
    pixels = np.zeros((256, 4), dtype=np.uint8)

    for i, token in enumerate(tokens):
        if token > 0:
            pixels[i, :3] = palette[token - 1]
            pixels[i, 3] = 255

    pixels = pixels.reshape(16, 16, 4)

    img = Image.fromarray(pixels)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    img.save(filename)

    # plt.imshow(img)
    # plt.show()

if __name__ == "__main__":
    # One row per decoration, covering every shape and stem
    combos = [(detail, shape, stem) for detail in DETAILS for shape in SHAPES for stem in STEMS]

    type_num = len(SHAPES) * len(STEMS)

    for n, (detail, shape, stem) in enumerate(combos):
        generated = generate(detail, shape, stem, temperature=TEMP)
        cap_color = list(CAP_COLORS)[
            round((n % type_num) * (len(list(CAP_COLORS)) - 1) / (type_num - 1))
        ]

        save_image(generated, recolored_palette(cap_color, detail), filename=str(OUT_DIR / f"{n}.png"))
        print(f"Generated [{n + 1} / {len(combos)}]")

    create_sprite_sheet(
        images=OUT_DIR,
        output_path=f"generated_imgs/{OUT_NAME}",
        cols=len(SHAPES) * len(STEMS),
        scale=8,
        show_filenames=False
    )
