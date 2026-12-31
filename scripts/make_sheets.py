"""Label each mushroom with a local Ollama vision model.

Only the attributes an image is still missing are asked for, so hand fixes are kept.
"""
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
from dataset import DETAILS

IMAGES = Path("images/mushroom")
LABELS = Path("images/mushroom_labels.json")
SHEETS = Path("images/by_label")
MODEL = "qwen3-vl:8b"
THINK = False

# What to label: the allowed values, and the question that asks for each
CHOICES = {
    "color": COLORS,
    "detail": DETAILS,
}
QUESTIONS = {
    "color": (
        "What is the main color of the cap? Spots and stripes are decoration: answer with "
        "the color behind them. Answer white only if the cap itself is white."
    ),
    "detail": (
        "How is the cap decorated? Answer white spotted if it has separate white dots. Answer "
        "striped only if it has at least two distinct lines in a second color running across "
        "the cap. Otherwise answer plain. The black outline, the darker lower rim, shading and "
        "highlights are not stripes."
    ),
}


def ask_model(path, prompt, choices, think=False):
    """Ask the model to pick one value per key in choices, which maps names to allowed values."""
    # Enlarge the sprite and put it on gray so white caps stay visible
    sprite = Image.open(path).convert("RGBA").resize((256, 256), Image.Resampling.NEAREST)
    image = Image.new("RGBA", sprite.size, (128, 128, 128, 255))
    image.alpha_composite(sprite)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    body = {
        "model": MODEL,
        "prompt": prompt,
        "images": [base64.b64encode(buffer.getvalue()).decode()],
        "stream": False,
        "think": think,
        "options": {"temperature": 0},
    }
    if think:
        # A forced reply format stops the model from thinking, so ask for JSON in words
        body["prompt"] += f" Choices: {json.dumps(choices)} Reply with JSON only."
    else:
        # Force the reply to use only the allowed values
        body["format"] = {
            "type": "object",
            "properties": {k: {"type": "string", "enum": v} for k, v in choices.items()},
            "required": list(choices),
        }
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        result = json.load(response)
    # Some models, such as qwen3-vl, put the answer in the thinking field
    reply = result["response"] or result.get("thinking", "")

    # The reply may be wrapped in a code block, so take only the JSON object
    answer = json.loads(reply[reply.find("{"):reply.rfind("}") + 1])
    for key, values in choices.items():
        if answer.get(key) not in values:
            raise ValueError(f"{path}: unexpected {key} in reply: {reply}")
    return answer


def make_sheets(labels):
    """One contact sheet per value, for checking the labels by eye."""
    if SHEETS.exists():
        shutil.rmtree(SHEETS)

    for attribute, values in CHOICES.items():
        for value in values:
            title = f"{attribute}_{value.replace(' ', '_')}"
            folder = SHEETS / title
            folder.mkdir(parents=True)
            for name, label in labels.items():
                # Skip images removed since they were labeled
                if label.get(attribute) == value and (IMAGES / name).exists():
                    shutil.copy(IMAGES / name, folder / name)
            if any(folder.iterdir()):
                create_sprite_sheet(folder, SHEETS / f"{title}.png", cols=12, show_filenames=True)


def missing_attributes(label):
    return [attribute for attribute in CHOICES if attribute not in label]


if __name__ == "__main__":
    # Optional argument: only label this many images, for a trial run
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
    paths = sorted(IMAGES.glob("*.png"), key=lambda p: int(p.stem))
    todo = [p for p in paths if missing_attributes(labels.get(p.name, {}))][:limit]

    for i, path in enumerate(todo):
        label = labels.setdefault(path.name, {})
        missing = missing_attributes(label)
        prompt = "This is a pixel art mushroom. " + " ".join(QUESTIONS[a] for a in missing)
        label.update(ask_model(path, prompt, {a: CHOICES[a] for a in missing}, think=THINK))
        # Save as we go so an interrupted run can resume
        LABELS.write_text(json.dumps(labels, indent=2))
        print(f"[{i + 1} / {len(todo)}] {path.name}: {label}", flush=True)

    make_sheets(labels)
