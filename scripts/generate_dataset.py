from krea_generator import generate_img
import random
from pathlib import Path

OUT_LOCATION = Path("images/mushroom/")

CAP_COLOR = ["red", "brown", "orange", "yellow", "blue", "green", "white"]
CAP_SHAPE = ["round dome", "wide flat", "tall pointed", "small button"]
CAP_DETAIL = ["plain", "white spotted", "striped"]
STEM = ["short thick", "tall thin", "curved"]

def make_prompt(rng: random.Random) -> str:
    return (f"pixel art 16x16 game icon, single mushroom, {rng.choice(CAP_SHAPE)} "
            f"{rng.choice(CAP_DETAIL)} {rng.choice(CAP_COLOR)} cap, {rng.choice(STEM)} stem, "
            "black outline, plain magenta background")

images = 1000

OUT_LOCATION.mkdir(parents=True, exist_ok=True)

paths = sorted(OUT_LOCATION.glob("*.png"))

img_nums = []

for path in paths:
    try:
        img_nums.append(int(path.stem))
    except ValueError:
        print("Non integer image name encountered, aborting.")
        exit(1)

if len(img_nums) > 0:
    start_idx = max(img_nums) + 1
else:
    start_idx = 0

for i in range(start_idx, start_idx + images):
    prompt = make_prompt(random)
    print(f"\nGenerating [{i - start_idx + 1} / {images}]\nprompt: {prompt}\nfilename: {i}.png")
    img = generate_img(prompt)
    img.save(f"{OUT_LOCATION / str(i)}.png")
