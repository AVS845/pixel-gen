# pixel-gen

A from-scratch experiment in generating 16×16 pixel art with a small transformer.

The pipeline makes its own training images, splits each sprite into parts (outline, stem, cap and cap decoration), and trains a model to draw new sprites by filling in a blank grid over several steps (the [MaskGIT](https://arxiv.org/abs/2202.04200) approach). Cap and decoration colors are chosen after the sprite is drawn.

> **Status:** early and experimental. The model takes three labels (decoration, cap shape and stem) and mostly draws what they ask for. Sprites with the same labels now differ more than they did, but still look alike.

## Results so far

![54 mushroom sprites, one for each combination of decoration, cap shape and stem](assets/maskgit_mushroom_contact.png)

One sprite for each of the 54 label combinations, sampled at temperature 0.9 and choice temperature 1.0 in 32 steps and shown at 8× scale. Each row is a decoration, in this order: plain, small spots, big spots, vertical stripes, bands, rim. The columns are grouped in threes by cap shape (round dome, wide flat, tall pointed), and each group goes through the stems (bulb, tall thin, curved). Cap colors are assigned by column after sampling, so the model did not choose them.

- **Training set:** 808 mushrooms, split into 728 for training (1,456 with mirrored copies) and 80 for validation.
- **Loss:** the best validation loss was 0.3148, at epoch 135 of 150 (training loss 0.3018). It had levelled off by then.
- **Not copies:** in 216 samples (four per combination), none was identical to a training sprite or its mirror. Each differed from its closest one in at least 4 of its 256 pixels (median 22).
- **Works:** cap shapes are easy to tell apart, big spots and bands come out clearly, and most rims are visible.
- **Needs work:** small spots sometimes come out as short streaks, and some sprites have stray pixels or ragged stems.
- **Variety:** better than before, but still limited. See below.

### Sampling steps

![Two mushrooms sampled with 1, 2, 4, 8, 16, 32 and 64 steps](assets/maskgit_steps.png)

Two label combinations at temperature 0.9 and choice temperature 1.0, with the same random seed in every column. With 1 step, every pixel is guessed at once without seeing any of the others, so spots scatter into noise and the stem can fall apart. By 16 steps both mushrooms are clean.

### Choice temperature

![Six samples at each of four choice temperatures, for two label combinations](assets/maskgit_choice_temperatures.png)

After each step the sampler keeps the pixels the model is most sure of and masks the rest again. Choice temperature adds noise to that choice, as the original MaskGIT does, and the noise shrinks to zero by the last step. Each row is a choice temperature, and 0 means no noise.

Measured over all 54 combinations, with four samples each, at temperature 0.9:

| Choice temperature | Pixels that differ between two samples with the same labels (median, of 256) |
|---|---|
| 0 | 11 |
| 1.0 | 33 |
| 2.0 | 39 |
| 4.5 | 42 |

The sampler uses 1.0. It gives most of the added variety, and higher values leave more stray pixels and ragged edges.

### Temperature

![Six samples at each of five temperatures, for two label combinations](assets/maskgit_temperatures.png)

Each row is a temperature, with six samples for each of two label combinations, at choice temperature 1.0. Temperature sets how random each pixel's value is. It has a much smaller effect on variety than choice temperature does, and high values add stray pixels.

Measured the same way:

| Temperature | Pixels that differ between two samples with the same labels (median, of 256) |
|---|---|
| 0.3 | 32 |
| 0.6 | 30 |
| 0.9 | 33 |
| 1.2 | 35 |
| 1.5 | 40 |

The previous autoregressive version, which drew one pixel at a time, measured 51 at temperature 0.5 and 65 at 0.9. Without choice noise, MaskGIT measured 11 at 0.9. The noise wins back some of that lost variety, but not all of it.

The validation losses of the two versions cannot be compared. This one scores only hidden pixels, which the model guesses from a random subset of the others, while the old one scored every pixel given all the ones before it.

## Why

The long-term idea is a game where you breed plants and AI draws the new ones.

The first question was much smaller: **can a small model, with no text conditioning, learn to make one kind of thing consistently?** At least partly. The next one was whether it can draw what you ask for, and for these three labels it mostly can. The one after that is whether it can do so with real variety, which matters for breeding. Mushrooms are the test. The pipeline itself is meant to work for any kind of sprite.

## How it works

1. **Generate images.** [Krea 2](https://huggingface.co/mflux-community/krea-2-turbo-mflux-q4) with a [16×16 pixel art LoRA](https://huggingface.co/Angais/Krea-2-PixelArt-16x16) renders mushrooms from prompts. Every cap is drawn in marker colors: red, with blue decoration. Each 512×512 render is sampled down to 16×16, and the magenta background becomes transparency.
2. **Tokenize.** Hue says whether a pixel is cap (red), decoration (blue), or outline and stem (everything else). Each pixel then takes the closest shade within its part, so a sprite becomes 256 tokens.
3. **Train.** Some of a sprite's pixels are hidden behind a mask token, and a transformer learns to fill them in, given the three labels (decoration, cap shape and stem) and the pixels still showing. The share hidden is different for every sprite, from almost none to all of them.
4. **Sample.** Ask for a combination of labels. The model starts with all 256 pixels masked, guesses them all, keeps the ones it is most confident about (with some random noise in that choice), and repeats. Fewer pixels stay masked each step, on a cosine schedule, until none are left after 32 steps.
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
| Type | Masked generative transformer (MaskGIT) with bidirectional self-attention |
| Vocabulary | 24 inputs (11 pixel values + 12 labels + mask), 11 outputs (pixel values) |
| Sequence length | 3 labels + 256 pixels (16×16) |
| Embedding size | 128 |
| Position encoding | Learned x and y embeddings |
| Blocks | 4 |
| Attention heads | 4, of size 32 |
| MLP hidden size | 512 |
| Training | AdamW, batch size 32, 150 epochs, cross-entropy loss on masked pixels only |
| Learning rate | 5-epoch warmup to 3e-4, then cosine decay to 3e-6 |
| Masking | Share of pixels hidden is cos(rπ/2), with r drawn uniformly from 0 to 1 |
| Checkpoint | Epoch with the lowest validation loss, using the same validation masks every epoch |
| Sampling | 32 steps, temperature 0.9, choice temperature 1.0 |

Position is given as separate x and y embeddings, so the model is told where each pixel sits on the grid rather than only its place in the sequence. The three labels come first and share a position off the grid.

## Getting started

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). Image generation uses [mflux](https://github.com/filipstrand/mflux), which runs on Apple's MLX, so that step needs an Apple Silicon Mac. Training uses CUDA, MPS, or CPU, whichever is available. Sampling runs on the CPU.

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

The weights from the best epoch are saved to `models/mushroom_maskgit.pt`.

### 6. Generate sprites

```bash
uv run python src/generate.py
```

This samples one sprite for each of the 54 label combinations, into `generated_imgs/mushroom_maskgit/`, with cap colors assigned by column, and combines them into `generated_imgs/maskgit_mushroom_contact.png`. Each run draws different sprites and overwrites the last.

To make the steps, temperature and choice temperature sheets, saved to `generated_imgs/maskgit_steps.png`, `generated_imgs/maskgit_temperatures.png` and `generated_imgs/maskgit_choice_temperatures.png`:

```bash
uv run python src/steps_sheet.py
uv run python src/temperature_sheet.py
uv run python src/choice_temperature_sheet.py
```

The last one also prints the choice temperature differences in the table above.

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
  steps_sheet.py        The same mushrooms at several step counts
  temperature_sheet.py  Samples side by side at several temperatures
  choice_temperature_sheet.py
                        Samples at several choice temperatures
  contact_sheet.py      Combines sprites into one image
  markers.py            Tells cap and decoration pixels apart
  palette.py            Outline, stem, cap and decoration colors
  colors.py             Colors a cap and decoration can be given
  device.py             Picks CUDA, MPS, or CPU
```
