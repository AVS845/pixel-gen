# pixel-gen

A from-scratch experiment in generating 16×16 pixel art with a small transformer.

The pipeline makes its own training images, splits each sprite into parts (outline, stem, cap and cap decoration), and trains a model to draw new sprites one pixel at a time. Cap and decoration colors are chosen after the sprite is drawn.

> **Status:** early and experimental. The model now takes three labels (decoration, cap shape and stem) and mostly draws what they ask for.

## Results so far

![54 mushroom sprites, one for each combination of decoration, cap shape and stem](assets/parts_mushroom_contact.png)

One sprite for each of the 54 label combinations, sampled at temperature 0.5 and shown at 8× scale. Each row is a decoration, in this order: plain, small spots, big spots, vertical stripes, bands, rim. The columns are grouped in threes by cap shape (round dome, wide flat, tall pointed), and each group goes through the stems (bulb, tall thin, curved). Cap colors are assigned by column after sampling, so the model did not choose them.

- **Training set:** 808 mushrooms, split into 728 for training (1,456 with mirrored copies) and 80 for validation.
- **Loss:** the best validation loss was 0.2049, at epoch 50 of 50 (training loss 0.1683). It was the last epoch, so more training might lower it further.
- **Not copies:** no sample is identical to a training sprite. Each differs from its closest one in at least 3 of its 256 pixels (median 24.5).
- **Works:** cap shapes are easy to tell apart, small and big spots come out clearly, and outlines are consistent.
- **Needs work:** rims are often hard to see, some stripes are faint, and a requested stem does not always look distinct.

These numbers are not directly comparable with the first version, which used a different palette and no labels.

## Why

The long-term idea is a game where you breed plants and AI draws the new ones.

The first question was much smaller: **can a small model, with no text conditioning, learn to make one kind of thing consistently?** At least partly. The next one was whether it can draw what you ask for, and for these three labels it mostly can. Mushrooms are the test. The pipeline itself is meant to work for any kind of sprite.

## How it works

1. **Generate images.** [Krea 2](https://huggingface.co/mflux-community/krea-2-turbo-mflux-q4) with a [16×16 pixel art LoRA](https://huggingface.co/Angais/Krea-2-PixelArt-16x16) renders mushrooms from prompts. Every cap is drawn in marker colors: red, with blue decoration. Each 512×512 render is sampled down to 16×16, and the magenta background becomes transparency.
2. **Tokenize.** Hue says whether a pixel is cap (red), decoration (blue), or outline and stem (everything else). Each pixel then takes the closest shade within its part, so a sprite becomes 256 tokens.
3. **Train.** A transformer reads three labels (decoration, cap shape and stem), then learns to predict the sprite one pixel at a time, left to right, top to bottom.
4. **Sample.** Ask for a combination of labels and the model draws a new sprite.
5. **Color.** The cap and decoration tokens are swapped for any pair of colors.

### Labels

| Label | Values |
|---|---|
| Decoration | plain, small spots, big spots, vertical stripes, bands, rim |
| Cap shape | round dome, wide flat, tall pointed |
| Stem | bulb, tall thin, curved |

That makes 54 combinations.

### Palette

| Part | Colors |
|---|---|
| Outline | black |
| Stem | shadow, normal, highlight (hardcoded) |
| Cap | shadow, normal, highlight (measured from the red pixels) |
| Decoration | shadow, normal, highlight (measured from the blue pixels) |

With one extra token for transparency, a pixel has 11 possible values.

### Colors

[`src/colors.py`](src/colors.py) defines 7 cap colors measured from the first mushrooms: red, orange, yellow, brown, green, blue and white.

The decoration color follows from the cap color and pattern. Spots are white, or brown on a white cap. Stripes, bands and rims are a lighter shade of the cap, except orange on yellow and tan on white.

The model never sees these. `recolored_palette("red", "big spots")` returns a palette with a red cap and white decoration.

## Model

| | |
|---|---|
| Type | Autoregressive transformer with causal self-attention |
| Vocabulary | 23 (11 pixel values + 12 labels) |
| Sequence length | 3 labels + 256 pixels (16×16) |
| Embedding size | 128 |
| Position encoding | Learned x and y embeddings |
| Blocks | 4 |
| Attention heads | 4, of size 32 |
| MLP hidden size | 512 |
| Training | AdamW, learning rate 3e-4, batch size 32, 50 epochs, cross-entropy loss, weights kept from the epoch with the lowest validation loss |

Position is given as separate x and y embeddings, so the model is told where each pixel sits on the grid rather than only its place in the sequence. The three labels come first and share a position off the grid.

## Getting started

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). Image generation uses [mflux](https://github.com/filipstrand/mflux), which runs on Apple's MLX, so that step needs an Apple Silicon Mac. Training and sampling use CUDA, MPS, or CPU, whichever is available.

Run all commands from the repository root.

```bash
uv sync
```

### 1. Generate images

```bash
uv run python scripts/generate_dataset.py
```

The first run downloads the model weights. The script cycles through all 54 label combinations in a fixed shuffled order, so the set stays balanced if you stop early. It makes images until there are 5000, including ones you have rejected; change `images` in [`scripts/generate_dataset.py`](scripts/generate_dataset.py) to make more or fewer. Running it again resumes where it left off.

Images are saved to `images/mushroom/`, and the labels from each prompt to `images/mushroom_labels.json`. These record what was asked for, which may not be what was drawn.

### 2. Check the images and labels

```bash
uv run python scripts/make_sheets.py
```

This writes one contact sheet per decoration, cap shape and stem to `images/by_label/`. Fix a wrong label by editing that image's entry in `images/mushroom_labels.json`, then run the script again. Move images you don't want to `images/rejected/`, such as ones with faces or leftover background.

### 3. Measure the palette

```bash
uv run python scripts/generate_palette.py
```

This overwrites [`src/palette.py`](src/palette.py) with the cap and decoration shades from your images. A palette is committed, so this step is optional. If you change it, rebuild the dataset and retrain.

### 4. Build the dataset

```bash
uv run python src/dataset.py
```

This writes `dataset.npz`, split 90% training and 10% validation. A left-right mirrored copy of each training image is then added, which doubles the training set. Mirroring happens after the split, so no validation image has its mirror in training.

### 5. Train

```bash
uv run python src/train.py
```

The weights from the best epoch are saved to `models/mushroom_parts_model.pt`.

### 6. Generate sprites

```bash
uv run python src/generate.py
```

This samples one sprite for each of the 54 label combinations, into `generated_imgs/mushroom_parts/`, with cap colors assigned by column, and combines them into `generated_imgs/parts_mushroom_contact.png`. Each run overwrites the last.

To compare an image with its tokenized version, run this and enter the image's path under `images/` without `.png`, such as `mushroom/16`:

```bash
uv run python -m scripts.convert
```

## Project layout

```
scripts/
  krea_generator.py     Image model setup and 16×16 downsampling
  generate_dataset.py   Mushroom prompts for every label combination
  make_sheets.py        Contact sheets for checking labels
  generate_palette.py   Writes the part palette
  convert.py            Previews tokenizing on one image
src/
  dataset.py            Labels, tokenizing and the dataset split
  model.py              The transformer
  train.py              Training loop
  generate.py           Sampling
  contact_sheet.py      Combines sprites into one image
  markers.py            Tells cap and decoration pixels apart
  palette.py            Outline, stem, cap and decoration colors
  colors.py             Colors a cap and decoration can be given
  device.py             Picks CUDA, MPS, or CPU
```
