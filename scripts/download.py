from datasets import load_dataset

dataset = load_dataset(
    "Angais/pixel-art-atlas-1.4m",
    split="train",
    streaming=True
)

for i, sample in enumerate(dataset):
    if i >= 10000:
        break

    image = sample["image"]
    image.save(f"images/{i}.png")
