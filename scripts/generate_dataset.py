from krea_generator import generate_img
import random

CAP_COLOR = ["red", "brown", "orange", "yellow", "blue", "green", "white"]
CAP_SHAPE = ["round dome", "wide flat", "tall pointed", "small button"]
CAP_DETAIL = ["plain", "white spotted", "striped"]
STEM = ["short thick", "tall thin", "curved"]

def make_prompt(rng: random.Random) -> str:
    return (f"pixel art 16x16 game icon, single mushroom, {rng.choice(CAP_SHAPE)} "
            f"{rng.choice(CAP_DETAIL)} {rng.choice(CAP_COLOR)} cap, {rng.choice(STEM)} stem, "
            "black outline, plain magenta background")

images = 10

for i in range(images):
    prompt = make_prompt(random)
    print(f"\n[{i + 1} / {images}]\nprompt: {prompt}")
    img = generate_img(prompt)
    img.save(f"images/mushroom/{i}.png")
