"""Write src/palette.py: the outline, stem, cap and decoration colors.

The outline and stem never change, so they are hardcoded. The cap and decoration
shades are measured from the red and blue marker pixels in the training images.
Run from the repository root.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

sys.path.append("src")
from markers import marker_masks

OUTLINE = [[0, 0, 0]]
STEM = [[205, 169, 129], [248, 235, 206], [255, 252, 242]]     # shadow, normal, highlight

# Collect the opaque pixels from all images
pixels = []
for path in Path("images/mushroom/").glob("*.png"):
    arr = np.array(Image.open(path).convert("RGBA"))
    pixels.append(arr[arr[:, :, 3] >= 128][:, :3])
pixels = np.concatenate(pixels, axis=0)


def shades(mask):
    """Three shades of one part, darkest first."""
    model = KMeans(n_clusters=3, random_state=42, n_init=5).fit(pixels[mask])
    centers = np.round(model.cluster_centers_).astype(int)
    return centers[np.argsort(centers.sum(axis=1))].tolist()


cap, detail = marker_masks(pixels)
groups = [("outline", OUTLINE), ("stem", STEM), ("cap", shades(cap)), ("decoration", shades(detail))]

with open("src/palette.py", "w") as f:
    f.write("# Written by scripts/generate_palette.py\n")
    f.write("import numpy as np\n\n")
    f.write("PALETTE = np.array([\n")
    for name, colors in groups:
        f.write(f"    # {name}\n")
        for color in colors:
            f.write(f"    {color},\n")
    f.write("], dtype=np.uint8)\n")

print("Saved palette to src/palette.py")
