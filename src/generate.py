from pathlib import Path
from contact_sheet import create_sprite_sheet
import torch
from model import SpriteTransformer
from device import get_device
import numpy as np
from palette import PALETTE
from PIL import Image
from colors import CAP_COLORS, recolored_palette
from dataset import DETAILS, SHAPES, STEMS, label_tokens

TEMP = 0.5
OUT_DIR = Path("generated_imgs/mushroom_parts")
OUT_NAME = "parts_mushroom_contact.png"

torch.manual_seed(0)

device = "cpu"

model = SpriteTransformer().to(device)
model.load_state_dict(torch.load("models/mushroom_parts_model.pt", map_location="cpu"))
model.eval()

def generate(detail, shape, stem, temperature=1.0, show_progress=False):
    labels = label_tokens({"detail": detail, "shape": shape, "stem": stem})
    tokens = torch.tensor([labels], dtype=torch.long, device=device)

    with torch.no_grad():
        for i in range(256):
            logits = model(tokens)

            next_logits = logits[:, -1, :]
            probs = torch.softmax(next_logits / temperature, dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat([tokens, next_token], dim=1)

            if show_progress:
                print("\r", "#" * round((float(i + 1) / 256) * 50), end="", flush=True)

        print()

    return tokens[0][len(labels):].cpu()

def save_image(tokens, palette=PALETTE, filename="generated_imgs/generated.png"):
    pixels = np.zeros((256, 4), dtype=np.uint8)

    for i, token in enumerate(tokens):
        if token > 0:
            pixels[i, :3] = palette[token - 1]
            pixels[i, 3] = 255

    pixels = pixels.reshape(16, 16, 4)

    img = Image.fromarray(pixels)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    img.save(filename)

    # plt.imshow(img)
    # plt.show()

# One row per decoration, covering every shape and stem
combos = [(detail, shape, stem) for detail in DETAILS for shape in SHAPES for stem in STEMS]

type_num = len(SHAPES) * len(STEMS)

for n, (detail, shape, stem) in enumerate(combos):
    generated = generate(detail, shape, stem, temperature=TEMP, show_progress=True)
    cap_color = list(CAP_COLORS)[
        round((n % type_num) * (len(list(CAP_COLORS)) - 1) / (type_num - 1))
    ]
    
    save_image(generated, recolored_palette(cap_color, detail), filename=str(OUT_DIR / f"{n}.png"))
    print(f"Generated [{n + 1} / {len(combos)}]")

create_sprite_sheet(
    images=OUT_DIR,
    output_path=f"generated_imgs/{OUT_NAME}",
    cols=len(SHAPES) * len(STEMS),
    scale=8,
    show_filenames=False
)
