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

def generate_img(prompt: str):
    img = model.generate_image(
        seed=int(np.random.default_rng().integers(2**32)),
        prompt=prompt,
        num_inference_steps=6,
        guidance=1.0,                                                       # no CFG
        scheduler="euler",
        height=512,
        width=512,
    ).image

    rgb = np.asarray(img.convert("RGB"))[16::32, 16::32]                   # 16x16, one pixel per block
    alpha = np.where(np.abs(rgb.astype(int) - [255, 0, 255]).max(-1) <= 90, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")