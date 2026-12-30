from pathlib import Path
from contact_sheet import create_sprite_sheet
import torch
from model import SpriteTransformer
from device import get_device
import numpy as np
from palette import PALETTE
from PIL import Image
import matplotlib.pyplot as plt

IMGS = 20

device = get_device()
print(f"Device: {device}")

model = SpriteTransformer().to(device)
model.load_state_dict(torch.load("models/mushroom_model.pt", map_location="cpu"))
model.eval()

def generate(show_progress=False):
    tokens = torch.zeros((1, 1), dtype=torch.long, device=device)

    with torch.no_grad():
        for i in range(255):
            logits = model(tokens)

            next_logits = logits[:, -1, :]
            probs = torch.softmax(next_logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat([tokens, next_token], dim=1)

            if show_progress:
                print("\r", "#" * round((float(i + 1) / 255) * 50), end="", flush=True)

        print()

    return tokens[0].cpu()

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

for i in range(IMGS):
    generated = generate(show_progress=True)
    save_image(generated, filename=f"generated_imgs/mushroom/{i}.png")
    print(f"Generated [{i + 1} / {IMGS}]")

create_sprite_sheet(
    input_dir="generated_imgs/mushroom/",
    output_path="generated_imgs/mushroom_contact.png",
    cols=5,
    scale=8,
    show_filenames=False
)
