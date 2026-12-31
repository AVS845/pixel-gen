import numpy as np
from PIL import Image
from pathlib import Path
import json

from palette import PALETTE

IMAGE_SIZE = 16
COLORS = ["red", "brown", "orange", "yellow", "blue", "green", "white"]
DETAILS = ["plain", "white spotted", "striped"]
TRAIN_DETAILS = ["plain", "white spotted"] # Striped is left out: too inconsistent


def convert_image(path):
    img = Image.open(path).convert("RGBA")
    pixels = np.array(img)

    # Separate RGB and transparency
    rgb = pixels[:, :, :3].astype(np.float32)
    alpha = pixels[:, :, 3]

    # Find the closest palette color for each pixel
    distances = np.sum(
        (rgb[:, :, None, :] - PALETTE[None, None, :, :]) ** 2,
        axis=-1
    )

    tokens = np.argmin(distances, axis=-1) + 1

    # Reserve token 0 for transparency
    tokens[alpha < 128] = 0

    return tokens.astype(np.uint8)


def load_images(folder="images/mushroom/", label_path="images/mushroom_labels.json"):
    with open(label_path, "r") as f:
        labels_by_name = json.load(f)

    sequences = []
    labels = []

    paths = sorted(Path(folder).glob("*.png"))

    if not paths:
        raise FileNotFoundError(f"No .png files found in {folder}/")

    for path in paths:
        color = labels_by_name[path.name]["color"]
        detail = labels_by_name[path.name]["detail"]

        if detail not in TRAIN_DETAILS:
            continue

        color_idx = COLORS.index(color) + len(PALETTE) + 1 # Offset by palette len + 1 to avoid conflicts
        detail_idx = DETAILS.index(detail) + len(PALETTE) + len(COLORS) + 1

        labels.append((color_idx, detail_idx))

        tokens = convert_image(path)

        if tokens.shape != (IMAGE_SIZE, IMAGE_SIZE):
            height, width = tokens.shape
            raise ValueError(
                f"{path} is {width}x{height}, expected {IMAGE_SIZE}x{IMAGE_SIZE}"
            )

        # Flatten 16x16 into 256 tokens
        sequences.append(tokens.flatten())

    return np.array(sequences, dtype=np.uint8), np.array(labels, dtype=np.uint8)


def split_dataset(data, labels, val_fraction=0.1, seed=42):
    rng = np.random.default_rng(seed)

    # Shuffle image indices
    indices = rng.permutation(len(data))

    val_size = max(1, int(len(data) * val_fraction))

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    return data[train_indices], labels[train_indices], data[val_indices], labels[val_indices]


if __name__ == "__main__":
    data, labels = load_images()

    train_data, train_labels, val_data, val_labels = split_dataset(data, labels)

    # Add left-right mirrored copies. Done after the split so a mirror of a
    # validation image never ends up in training.
    flipped = train_data.reshape(-1, IMAGE_SIZE, IMAGE_SIZE)[:, :, ::-1]
    train_data = np.concatenate([train_data, flipped.reshape(len(train_data), -1)])

    # Double train labels for new images
    train_labels = np.concatenate([train_labels, train_labels])

    print("Total images:", len(data))
    print("Training images:", len(train_data))
    print("Validation images:", len(val_data))
    print("Image sequence shape:", data.shape)
    print("Token range:", data.min(), "-", data.max())

    # Save everything so we don't need to convert images again
    np.savez_compressed(
        "dataset.npz",
        train=train_data,
        train_labels=train_labels,
        val=val_data,
        val_labels=val_labels
    )

    print("Saved dataset.npz")

