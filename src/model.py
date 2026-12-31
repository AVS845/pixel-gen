import torch
import torch.nn as nn
from dataset import LABELS, PIXEL_TOKENS, VOCAB_SIZE, IMAGE_SIZE

class SpriteTransformer(nn.Module):
    def __init__(self, blocks=4):
        super().__init__()

        self.token_embedding = nn.Embedding(VOCAB_SIZE, 128)
        self.x_embedding = nn.Embedding(17, 128)
        self.y_embedding = nn.Embedding(17, 128)

        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(blocks)]
        )

        self.output_head = nn.Linear(128, PIXEL_TOKENS)

    def forward(self, tokens):
        token_embeddings = self.token_embedding(tokens)

        # Label tokens come first and sit off the grid, at position 16
        off_grid = torch.full((len(LABELS),), IMAGE_SIZE)
        x = torch.cat([off_grid, torch.arange(16).repeat(16)])[:tokens.shape[1]]
        y = torch.cat([off_grid, torch.arange(16).repeat_interleave(16)])[:tokens.shape[1]]

        device = tokens.device
        x = x.to(device)
        y = y.to(device)

        x_embeddings = self.x_embedding(x)
        y_embeddings = self.y_embedding(y)

        embeddings = token_embeddings + x_embeddings + y_embeddings
        embeddings = self.blocks(embeddings)

        logits = self.output_head(embeddings)

        return logits

class SelfAttention(nn.Module):
    def __init__(self, dim=128, head_dim=32):
        super().__init__()

        self.query = nn.Linear(dim, head_dim)
        self.key = nn.Linear(dim, head_dim)
        self.value = nn.Linear(dim, head_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(256 + len(LABELS), 256 + len(LABELS)))
        )

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1)
        scores = scores / (32 ** 0.5)

        mask = self.mask[:x.shape[1], :x.shape[1]]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = torch.softmax(scores, dim=-1)

        output = weights @ v

        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, dim=128, num_heads=4, head_dim=32):
        super().__init__()

        self.heads = nn.ModuleList(
            SelfAttention(dim, head_dim)
            for _ in range(num_heads)
        )
        self.projection = nn.Linear(num_heads * head_dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        outputs = [head(self.norm(x)) for head in self.heads]
        output = torch.cat(outputs, dim=-1)

        return x + self.projection(output)

class TransformerBlock(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        self.attention = MultiHeadAttention(dim)

        self.norm = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, 512),
            nn.GELU(),
            nn.Linear(512, dim)
        )

    def forward(self, x):
        x = self.attention(x)
        x = self.mlp(self.norm(x)) + x
        return x
