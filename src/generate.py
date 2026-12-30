from pathlib import Path
from contact_sheet import create_sprite_sheet
import torch
from model import SpriteTransformer
from device import get_device
import numpy as np
from palette import PALETTE
from PIL import Image
import matplotlib.pyplot as plt
from dataset import COLORS

IMGS = len(COLORS) ** 2 # Generate a square of all colors
TEMP = 0.8

torch.manual_seed(0)

device = get_device()
print(f"Device: {device}")

model = SpriteTransformer().to(device)
model.load_state_dict(torch.load("models/mushroom_color_model.pt", map_location="cpu"))
model.eval()

def generate(color, temperature=1.0, show_progress=False):
    color_idx = COLORS.index(color)

    tokens = torch.full((1, 1), color_idx + len(PALETTE) + 1, dtype=torch.long, device=device)

    with torch.no_grad():
        for i in range(256):
            logits = model(tokens)

            next_logits = logits[:, -1, :]
            probs = torch.softmax(next_logits / temperature, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat([tokens, next_token], dim=1)

            if show_progress:
                print("\r", "#" * round((float(i + 1) / 256) * 50), end="", flush=True)

        print()

    return tokens[0][1:].cpu()

def save_image(tokens, filename="generated_imgs/generated.png"):
    pixels = np.zeros((256, 4), dtype=np.uint8)

    for i, token in enumerate(tokens):
        if token > 0:
            pixels[i, :3] = PALETTE[token - 1]
            pixels[i, 3] = 255

    pixels = pixels.reshape(16, 16, 4)

    img = Image.fromarray(pixels)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    img.save(filename)

    # plt.imshow(img)
    # plt.show()

for r in range(len(COLORS)):
    for i, color in enumerate(COLORS):
        generated = generate(color, temperature=TEMP, show_progress=True)
        save_image(generated, filename=f"generated_imgs/color_mushroom/{r * len(COLORS) + i}.png")
        print(f"Generated [{r * len(COLORS) + i + 1} / {IMGS}]")

create_sprite_sheet(
    input_dir="generated_imgs/color_mushroom/",
    output_path="generated_imgs/color_mushroom_contact.png",
    cols=len(COLORS),
    scale=8,
    show_filenames=False
)
