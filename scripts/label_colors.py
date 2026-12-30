"""Label each mushroom's cap color with a local Ollama vision model."""
import base64
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from PIL import Image

sys.path.append("src")
from contact_sheet import create_sprite_sheet
from dataset import COLORS

IMAGES = Path("images/mushroom")
LABELS = Path("images/mushroom_labels.json")
SHEETS = Path("images/by_label")
MODEL = "gemma4:e4b"
PROMPT = (
    "This is a pixel art mushroom. What is the main color of its cap (the top part)? "
    "Spots and stripes are decoration: answer with the color behind them. "
    "Answer white only if the cap itself is white."
)


def classify(path):
    # Enlarge the sprite and put it on gray so white caps stay visible
    sprite = Image.open(path).convert("RGBA").resize((256, 256), Image.Resampling.NEAREST)
    image = Image.new("RGBA", sprite.size, (128, 128, 128, 255))
    image.alpha_composite(sprite)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    body = {
        "model": MODEL,
        "prompt": PROMPT,
        "images": [base64.b64encode(buffer.getvalue()).decode()],
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
        # Force the reply to be one of the allowed colors
        "format": {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": COLORS}},
            "required": ["color"],
        },
    }
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(json.load(response)["response"])["color"]


def make_sheets(labels):
    """One contact sheet per color, for checking the labels by eye."""
    if SHEETS.exists():
        shutil.rmtree(SHEETS)

    for color in COLORS:
        folder = SHEETS / color
        folder.mkdir(parents=True)
        for name, label in labels.items():
            # Skip images removed since they were labeled
            if label == color and (IMAGES / name).exists():
                shutil.copy(IMAGES / name, folder / name)
        create_sprite_sheet(folder, SHEETS / f"{color}.png", cols=12, show_filenames=True)


if __name__ == "__main__":
    # Optional argument: only label this many images, for a trial run
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    paths = sorted(IMAGES.glob("*.png"), key=lambda p: int(p.stem))
    todo = [p for p in paths if p.name not in labels][:limit]

    for i, path in enumerate(todo):
        labels[path.name] = classify(path)
        # Save as we go so an interrupted run can resume
        LABELS.write_text(json.dumps(labels, indent=2))
        print(f"[{i + 1} / {len(todo)}] {path.name}: {labels[path.name]}", flush=True)

    make_sheets(labels)
