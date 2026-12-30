import numpy as np
from PIL import Image
from pathlib import Path
from sklearn.cluster import MiniBatchKMeans

# How many colors we want
NUM_COLORS = 32

# Collect pixels from all images
pixels = []

for path in Path("images/mushroom/").glob("*.png"):
    img = Image.open(path).convert("RGBA")
    arr = np.array(img)

    # Only include pixels that aren't transparent
    opaque = arr[arr[:, :, 3] >= 128]

    # Keep only RGB
    pixels.append(opaque[:, :3])

# Combine all images into one array
pixels = np.concatenate(pixels, axis=0)

print("Total opaque pixels:", len(pixels))

# Learn the palette
model = MiniBatchKMeans(
    n_clusters=NUM_COLORS,
    random_state=42,
    batch_size=2048,
    n_init=5
)

model.fit(pixels)

# Convert cluster centers to RGB integers
palette = np.clip(
    np.round(model.cluster_centers_),
    0,
    255
).astype(np.uint8)

# Save palette as a Python file
with open("src/palette.py", "w") as f:
    f.write("import numpy as np\n\n")
    f.write("PALETTE = np.array([\n")

    for color in palette:
        f.write(f"    {color.tolist()},\n")

    f.write("], dtype=np.uint8)\n")

print(f"Saved {NUM_COLORS}-color palette to src/palette.py")
