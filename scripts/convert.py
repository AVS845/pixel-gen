import numpy as np
from PIL import Image
from src.palette import PALETTE
import matplotlib.pyplot as plt

def convert_image(path):
    img = Image.open(path).convert("RGBA")
    pixels = np.array(img)

    rgb = pixels[:, :, :3].astype(np.float32)
    alpha = pixels[:, :, 3]

    distances = np.sum(
        (rgb[:, :, None, :] - PALETTE[None, None, :, :]) ** 2,
        axis=-1
    )

    indices = np.argmin(distances, axis=-1) + 1

    indices[alpha < 128] = 0

    return indices.astype(np.uint8)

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