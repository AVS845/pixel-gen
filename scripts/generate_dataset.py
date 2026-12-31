from krea_generator import generate_img
import json
import random
from pathlib import Path

OUT_LOCATION = Path("images/mushroom/")
REJECTED = Path("images/rejected/")
LABELS = Path("images/mushroom_labels.json")

CAP_COLOR = ["red", "brown", "orange", "yellow", "blue", "green", "white"]
CAP_SHAPE = ["round dome", "wide flat", "tall pointed", "small button"]
CAP_DETAIL = ["plain", "white spotted", "striped"]
STEM = ["short thick", "tall thin", "curved"]

def pick_labels(rng: random.Random) -> dict:
    return {
        "color": rng.choice(CAP_COLOR),
        "detail": rng.choice(CAP_DETAIL),
        "shape": rng.choice(CAP_SHAPE),
        "stem": rng.choice(STEM),
    }

def make_prompt(labels: dict) -> str:
    return (f"pixel art 16x16 game icon, single mushroom, {labels['shape']} "
            f"{labels['detail']} {labels['color']} cap, {labels['stem']} stem, "
            "black outline, plain magenta background")

def load_labels() -> dict:
    return json.loads(LABELS.read_text()) if LABELS.exists() else {}

def save_label(name: str, label: dict):
    # Reload each time so hand fixes made during a long run are kept
    labels = load_labels()
    labels[name] = label
    # Write to a temporary file first so an interrupted run can't corrupt the labels
    temp = LABELS.with_suffix(".tmp")
    temp.write_text(json.dumps(labels, indent=2))
    temp.replace(LABELS)

images = 1000

OUT_LOCATION.mkdir(parents=True, exist_ok=True)

# Count rejected and labeled images too, so a number is never reused
names = [path.name for path in OUT_LOCATION.glob("*.png")]
names += [path.name for path in REJECTED.glob("*.png")]
names += list(load_labels())

img_nums = []

for name in names:
    try:
        img_nums.append(int(Path(name).stem))
    except ValueError:
        print("Non integer image name encountered, aborting.")
        exit(1)

if len(img_nums) > 0:
    start_idx = max(img_nums) + 1
else:
    start_idx = 0

for i in range(start_idx, start_idx + images):
    labels = pick_labels(random)
    prompt = make_prompt(labels)
    print(f"\nGenerating [{i - start_idx + 1} / {images}]\nprompt: {prompt}\nfilename: {i}.png")
    img = generate_img(prompt)
    img.save(f"{OUT_LOCATION / str(i)}.png")
    save_label(f"{i}.png", labels)
