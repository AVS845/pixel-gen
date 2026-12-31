from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import SpriteTransformer
from dataset import LABELS
from device import get_device

class SpriteDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(np.column_stack((labels, data)), dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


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

epochs = 50

best_val = float("inf")

for epoch in range(epochs):
    model.train()

    total_loss = 0

    for tokens in train_loader:
        tokens = tokens.to(device)
        
        inputs = tokens[:, :-1]
        targets = tokens[:, len(LABELS):]

        logits = model(inputs)
        logits = logits[:, len(LABELS) - 1:]
        loss = criterion(logits.transpose(1, 2), targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for tokens in val_loader:
            tokens = tokens.to(device)

            inputs = tokens[:, :-1]
            targets = tokens[:, len(LABELS):]

            logits = model(inputs)
            logits = logits[:, len(LABELS) - 1:]
            loss = criterion(logits.transpose(1, 2), targets)

            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    if val_loss < best_val:
        torch.save(model.state_dict(), "models/mushroom_parts_model.pt")
        saved = True
        best_val = val_loss
    else:
        saved = False

    print(f"{(epoch + 1):02d} Train: {avg_loss:.4f} Val: {avg_val_loss:.4f}", "saved" if saved else "")
