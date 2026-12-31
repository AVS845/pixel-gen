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
from dataset import DETAILS
from dataset import TRAIN_DETAILS

REPEATS = 2
IMGS = len(COLORS) * len(TRAIN_DETAILS) * (REPEATS ** 2)
TEMP = 1.0
OUT_NAME = "detail_mushroom_contact.10.png"

torch.manual_seed(0)

device = get_device()
print(f"Device: {device}")

model = SpriteTransformer().to(device)
model.load_state_dict(torch.load("models/mushroom_detail_model.pt", map_location="cpu"))
model.eval()

def generate(color, detail, temperature=1.0, show_progress=False):
    color_idx = COLORS.index(color)
    detail_idx = DETAILS.index(detail)

    tokens = torch.tensor([[color_idx + len(PALETTE) + 1,
                            detail_idx + len(PALETTE) + len(COLORS) + 1]],
                          dtype=torch.long, device=device)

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

    return tokens[0][2:].cpu()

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

n = 0

for detail in TRAIN_DETAILS:
    for _ in range(REPEATS):
        for color in COLORS:
            for _ in range(REPEATS):
                generated = generate(color, detail, temperature=TEMP, show_progress=True)
                save_image(generated, filename=f"generated_imgs/detail_mushroom/{n}.png")
                print(f"Generated [{n + 1} / {IMGS}]")

                n += 1

create_sprite_sheet(
    input_dir="generated_imgs/detail_mushroom/",
    output_path=f"generated_imgs/{OUT_NAME}",
    cols=len(COLORS) * REPEATS,
    scale=8,
    show_filenames=False
)
