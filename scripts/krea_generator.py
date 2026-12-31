import numpy as np
from mflux.callbacks.instances.memory_saver import MemorySaver
from mflux.models.common.config import ModelConfig
from mflux.models.krea2 import Krea2
from PIL import Image

model = Krea2(
    model_config=ModelConfig.krea2(),
    model_path="mflux-community/krea-2-turbo-mflux-q4",                 # pre-quantized to 4-bit
    lora_paths=["Angais/Krea-2-PixelArt-16x16:krea-2-pixelart-16x16.safetensors"],
    bake_lora=False,                                                   # baking would upgrade layers to 8-bit
)

memory = MemorySaver(model, keep_transformer=True, keep_text_encoder=True)
model.callbacks.register(memory)

def generate_img(prompt: str, seed: int | None = None, steps: int = 6, size: int = 512):
    img = model.generate_image(
        seed=int(np.random.default_rng().integers(2**32)) if seed is None else seed,
        prompt=prompt,
        num_inference_steps=steps,
        guidance=1.0,                                                       # no CFG
        scheduler="euler",
        height=size,
        width=size,
    ).image

    block = size // 16
    rgb = np.asarray(img.convert("RGB"))[block // 2::block, block // 2::block]  # 16x16, one pixel per block
    r, g, b = np.moveaxis(rgb.astype(int), -1, 0)
    background = np.abs(rgb.astype(int) - [255, 0, 255]).max(-1) <= 90
    fringe = (r - g > 60) & (b - g > 60)                                    # darker magenta left at edges
    alpha = np.where(background | fringe, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")