import math
from pathlib import Path
from PIL import Image, ImageDraw

def create_sprite_sheet(
    images,  # a folder, or a list of image paths
    output_path="sprite_contact_sheet.png",
    cols=16,
    scale=4,  # 4x scales 16x16 up to 64x64
    padding=8,
    bg_color=(40, 44, 52, 255),  # Dark background makes bright/white icons easy to see
    text_color=(220, 220, 220, 255),
    show_filenames=False
):
    if isinstance(images, (str, Path)):
        images = Path(images).iterdir()

    image_paths = sorted(
        [p for p in map(Path, images) if p.suffix.lower() == ".png"],
        key=lambda p: (len(p.stem), p.stem),  # numeric order: 2 before 10
    )

    if not image_paths:
        print("No PNG files found.")
        return

    num_images = len(image_paths)
    rows = math.ceil(num_images / cols)
    
    sprite_size = 16 * scale
    text_height = 16 if show_filenames else 0

    cell_w = sprite_size + padding
    cell_h = sprite_size + text_height + padding

    canvas_w = cols * cell_w + padding
    canvas_h = rows * cell_h + padding

    # Use RGBA to support transparent PNGs cleanly
    sheet = Image.new("RGBA", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(sheet)

    for idx, img_path in enumerate(image_paths):
        row = idx // cols
        col = idx % cols

        x = padding + col * cell_w
        y = padding + row * cell_h

        try:
            with Image.open(img_path) as img:
                img = img.convert("RGBA")
                
                # Upscale with NEAREST to keep crisp pixel edges
                if scale > 1:
                    img = img.resize((sprite_size, sprite_size), Image.Resampling.NEAREST)

                # Paste using the image's own alpha channel as a transparency mask
                sheet.paste(img, (x, y), mask=img)

            if show_filenames:
                # Strip '.png' to save horizontal space
                label = img_path.stem[:10]
                draw.text((x, y + sprite_size + 2), label, fill=text_color)

        except Exception as e:
            print(f"Skipping {img_path.name}: {e}")

    sheet.save(output_path)
    print(f"Saved {num_images} sprites to {output_path}")

if __name__ == "__main__":
    create_sprite_sheet(
        images="images/mushroom/",
        output_path="images/contact_sheet.png",
        cols=16,
        scale=4,
        show_filenames=True
    )
