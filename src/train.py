from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import SpriteTransformer
from dataset import LABELS, MASK_TOKEN
from device import get_device
import math

class SpriteDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(np.column_stack((labels, data)), dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

def generate_mask(tokens, generator=None):
    batch_size = tokens.shape[0]

    probs = torch.rand((batch_size, 256), device=device, generator=generator)
    r = torch.rand((batch_size, 1), device=device, generator=generator)
    ratio = torch.cos(r * math.pi / 2)

    mask = probs < ratio

    inputs = tokens.clone()
    
    inputs[:, len(LABELS):][mask] = MASK_TOKEN

    return inputs, mask


# Load saved dataset
data = np.load("dataset.npz")

train_data = data["train"]
train_labels = data["train_labels"]
val_data = data["val"]
val_labels = data["val_labels"]

# Create PyTorch datasets
train_dataset = SpriteDataset(train_data, train_labels)
val_dataset = SpriteDataset(val_data, val_labels)

# Create batch loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

device = get_device()
print(f"Device: {device}")

model = SpriteTransformer().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0003
)

criterion = nn.CrossEntropyLoss()

print(f"Train images: {len(train_loader.dataset)}")
Path("models").mkdir(exist_ok=True)

epochs = 150
warmup_epochs = 5

# The scheduler steps once per batch, so its lengths are counted in batches
warmup_steps = warmup_epochs * len(train_loader)
total_steps = epochs * len(train_loader)

warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor=0.01,
    total_iters=warmup_steps
)

cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=total_steps - warmup_steps,
    eta_min=3e-6
)

scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[warmup, cosine],
    milestones=[warmup_steps]
)

best_val = float("inf")
val_generator = torch.Generator(device=device)

for epoch in range(epochs):
    model.train()

    total_loss = 0

    for tokens in train_loader:
        tokens = tokens.to(device)

        inputs, mask = generate_mask(tokens)
        targets = tokens[:, len(LABELS):]

        targets = targets.masked_fill(~mask, -100)

        logits = model(inputs)
        logits = logits[:, len(LABELS):]
        loss = criterion(logits.transpose(1, 2), targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    model.eval()
    val_loss = 0
    # Reseed so every epoch is validated on the same masks
    val_generator.manual_seed(0)

    with torch.no_grad():
        for tokens in val_loader:
            tokens = tokens.to(device)

            inputs, mask = generate_mask(tokens, val_generator)
            targets = tokens[:, len(LABELS):]

            targets = targets.masked_fill(~mask, -100)

            logits = model(inputs)
            logits = logits[:, len(LABELS):]
            loss = criterion(logits.transpose(1, 2), targets)

            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    if val_loss < best_val:
        torch.save(model.state_dict(), "models/mushroom_maskgit.pt")
        saved = True
        best_val = val_loss
    else:
        saved = False

    print(f"{(epoch + 1):02d} Train: {avg_loss:.4f} Val: {avg_val_loss:.4f} LR: {scheduler.get_last_lr()[0]:.2e}", "saved" if saved else "")
