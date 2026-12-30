from pathlib import Path

import torch
from model import SpriteTransformer
from device import get_device
import numpy as np
from palette import PALETTE
from PIL import Image
import matplotlib.pyplot as plt

device = get_device()
print(f"Device: {device}")

model = SpriteTransformer().to(device)
model.load_state_dict(torch.load("models/sprite_model.pt", map_location="cpu"))
model.eval()

def generate():
    tokens = torch.zeros((1, 1), dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(255):
            logits = model(tokens)

            next_logits = logits[:, -1, :]
            probs = torch.softmax(next_logits, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat([tokens, next_token], dim=1)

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

    plt.imshow(img)
    plt.show()

for _ in range(10):
    generated = generate()
    save_image(generated)
