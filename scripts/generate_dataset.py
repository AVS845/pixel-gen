from krea_generator import generate_img, model
import json
import random
from pathlib import Path

OUT_LOCATION = Path("images/mushroom/")
REJECTED = Path("images/rejected/")
LABELS = Path("images/mushroom_labels.json")

# Every cap is drawn in marker colors (red, with a blue pattern), so code can tell
# the two apart later and the game can pick the real colors
CAP_SHAPE = ["round dome", "wide flat", "tall pointed"]
CAP_DETAIL = {
    "plain": "plain red cap",
    "small spots": "red cap speckled with many tiny blue spots",
    "big spots": "red cap with three large round blue polka dots",
    "vertical stripes": "red cap with blue vertical stripes",
    "bands": "red cap with one thick blue horizontal band across the middle",
    "rim": "red cap with a blue rim",
}
# A "short thick" stem often came out with a Mario-style face, so none is used
STEM = {
    "bulb": "cream stem with a round bulb at the base",
    "tall thin": "tall thin cream stem",
    "curved": "bent cream stem leaning left",
}

# Every combination once, in a fixed shuffled order. Cycling through it keeps the
# dataset balanced even if a run is stopped early, and reusing prompts is faster
# because the image model caches each one.
COMBOS = [{"detail": detail, "shape": shape, "stem": stem}
          for detail in CAP_DETAIL for shape in CAP_SHAPE for stem in STEM]
random.Random(42).shuffle(COMBOS)

def make_prompt(labels: dict) -> str:
    return (f"pixel art 16x16 game icon, single mushroom, {labels['shape']} "
            f"{CAP_DETAIL[labels['detail']]}, {STEM[labels['stem']]}, "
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

# The image model sometimes outputs invalid numbers, which come out as a solid black image
def generate_checked(prompt: str, attempts: int = 3):
    for attempt in range(attempts):
        img = generate_img(prompt)
        if any(high > 0 for _, high in img.convert("RGB").getextrema()):
            return img
        print(f"Black image (attempt {attempt + 1} / {attempts})")
        model.prompt_cache.clear()                  # encoding the prompt again sometimes fixes it
    return None

images = 5000       # total to reach, including ones already made

OUT_LOCATION.mkdir(parents=True, exist_ok=True)

# Rejected and labeled images count as used, so their numbers are never reused.
# Unused numbers get filled, which gives each gap its original combination.
used = [path.name for path in OUT_LOCATION.glob("*.png")]
used += [path.name for path in REJECTED.glob("*.png")]
used += list(load_labels())

try:
    used_nums = {int(Path(name).stem) for name in used}
except ValueError:
    print("Non integer image name encountered, aborting.")
    exit(1)

todo = [i for i in range(images) if i not in used_nums]

for count, i in enumerate(todo, start=1):
    labels = COMBOS[i % len(COMBOS)]
    prompt = make_prompt(labels)
    print(f"\nGenerating [{count} / {len(todo)}]\nprompt: {prompt}\nfilename: {i}.png")
    img = generate_checked(prompt)
    if img is None:
        print(f"Skipping {i}.png")
        continue
    img.save(f"{OUT_LOCATION / str(i)}.png")
    save_label(f"{i}.png", labels)
