import numpy as np
from PIL import Image
from pathlib import Path
import json

from markers import marker_masks, OUTLINE, STEM, CAP, DETAIL
from palette import PALETTE

IMAGE_SIZE = 16
# These match the label names in scripts/generate_dataset.py
DETAILS = ["plain", "small spots", "big spots", "vertical stripes", "bands", "rim"]
SHAPES = ["round dome", "wide flat", "tall pointed"]
STEMS = ["bulb", "tall thin", "curved"]
LABELS = {"detail": DETAILS, "shape": SHAPES, "stem": STEMS}

# Tokens: 0 is transparent, then the palette colors, then one range per label
PIXEL_TOKENS = len(PALETTE) + 1
VOCAB_SIZE = PIXEL_TOKENS + sum(len(values) for values in LABELS.values())
MASK_TOKEN = VOCAB_SIZE


def label_tokens(label):
    tokens = []
    offset = PIXEL_TOKENS
    for name, values in LABELS.items():
        tokens.append(offset + values.index(label[name]))
        offset += len(values)
    return tokens


def convert_image(path):
    img = Image.open(path).convert("RGBA")
    pixels = np.array(img)

    # Separate RGB and transparency
    rgb = pixels[:, :, :3].astype(np.float32)
    alpha = pixels[:, :, 3]

    cap, detail = marker_masks(rgb)
    tokens = np.zeros(alpha.shape, dtype=np.uint8)

    # Each pixel takes the closest shade within its own part. Token 0 is kept for
    # transparency, so palette entry i is token i + 1.
    parts = [(cap, [CAP]), (detail, [DETAIL]), (~cap & ~detail, [OUTLINE, STEM])]
    for mask, groups in parts:
        choices = np.concatenate([np.arange(len(PALETTE))[group] for group in groups])
        distances = np.sum((rgb[mask][:, None, :] - PALETTE[choices][None, :, :]) ** 2, axis=-1)
        tokens[mask] = choices[np.argmin(distances, axis=-1)] + 1

    tokens[alpha < 128] = 0

    return tokens


def load_images(folder="images/mushroom/", label_path="images/mushroom_labels.json"):
    with open(label_path, "r") as f:
        labels_by_name = json.load(f)

    sequences = []
    labels = []

    paths = sorted(Path(folder).glob("*.png"))

    if not paths:
        raise FileNotFoundError(f"No .png files found in {folder}/")

    for path in paths:
        # The generator saves an image just before its label, so one may be missing
        if path.name not in labels_by_name:
            print(f"Skipping {path.name}: no label")
            continue

        labels.append(label_tokens(labels_by_name[path.name]))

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

