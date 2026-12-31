import sys

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

sys.path.append("src")
from dataset import convert_image
from palette import PALETTE

image_num = input()

tokens = convert_image(f"images/{image_num}.png")

print("Shape:", tokens.shape)
print("Unique tokens:", np.unique(tokens))

converted = np.zeros((16, 16, 4), dtype=np.uint8)

# Transparent by default
converted[:, :, 3] = 0

for i, color in enumerate(PALETTE):
    converted[tokens == i + 1, :3] = color
    converted[tokens == i + 1, 3] = 255

fig, axes = plt.subplots(1, 2, figsize=(8, 4))

original = Image.open(f"images/{image_num}.png").convert("RGBA")

axes[0].imshow(original)
axes[0].set_title("Original")

axes[1].imshow(converted)
axes[1].set_title("Quantized")

for ax in axes:
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.grid(True, linewidth=0.3)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

plt.tight_layout()
plt.show()