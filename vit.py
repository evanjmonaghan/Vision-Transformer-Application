# This file builds the vision transformer. It cuts an image into patches,
# turns those patches into tokens, and lets the tokens attend to each other.

import torch
from torch import nn


# Extract patches by reading left to right, then top to bottom.
def extract_patches(images: torch.Tensor, patch_size: int) -> torch.Tensor | None:
    if images.ndim != 4:
        return None

    batch, channels, height, width = images.shape
    if patch_size <= 0 or height % patch_size != 0 or width % patch_size != 0:
        return None

    patch_rows = height // patch_size
    patch_cols = width // patch_size
    grid = images.reshape(
        batch,
        channels,
        patch_rows,
        patch_size,
        patch_cols,
        patch_size,
    )
    grid = grid.permute(0, 2, 4, 1, 3, 5)
    return grid.reshape(
        batch,
        patch_rows * patch_cols,
        channels * patch_size**2,
    )


class PatchEmbedding(nn.Module):
    def __init__(self, patch_size: int = 4, channels: int = 3, embed_dim: int = 128):
        super().__init__()
        self.patch_size = patch_size
        self.channels = channels
        self.projection = nn.Linear(
            channels * patch_size**2,
            embed_dim,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor | None:
        if images.ndim != 4 or images.shape[1] != self.channels:
            return None

        patches = extract_patches(images, self.patch_size)
        if patches is None:
            return None

        return self.projection(patches)


class TokenEmbedding(nn.Module):
    def __init__(self, patch_count, embed_dim):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.positions = nn.Parameter(
            torch.empty(1, patch_count + 1, embed_dim)
        )
        nn.init.trunc_normal_(self.positions, std=0.02)

    def forward(self, patches):
        cls = self.cls.expand(patches.shape[0], -1, -1)
        patch_tokens = torch.cat((cls, patches), dim=1)
        return patch_tokens + self.positions


# Self attention compares each token with every token, then combines
# the values according to those normalized scores.
class SelfAttention(nn.Module):
    def __init__(self, embed_dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = embed_dim // heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        qkv = self.qkv(tokens).reshape(
            batch,
            length,
            3,
            self.heads,
            self.head_dim,
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        scores = (query @ key.transpose(-2, -1)) / self.head_dim**0.5
        context = scores.softmax(dim=-1) @ value
        context = context.transpose(1, 2).reshape(batch, length, width)
        return self.output(context)


class EncoderBlock(nn.Module):
    def __init__(self, embed_dim, heads, mlp_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = SelfAttention(embed_dim, heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim),
        )

    def forward(self, tokens):
        tokens = tokens + self.attention(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


# Keep the backbone separate so later heads can reuse it for other tasks.
class ViTBackbone(nn.Module):
    def __init__(
        self,
        image_size=32,
        patch_size=4,
        embed_dim=128,
        heads=4,
        depth=4,
        mlp_dim=512,
    ):
        super().__init__()
        assert image_size > 0 and patch_size > 0
        assert image_size % patch_size == 0
        assert heads > 0 and embed_dim > 0
        assert embed_dim % heads == 0

        self.image_size = image_size
        self.patches = PatchEmbedding(
            patch_size=patch_size,
            embed_dim=embed_dim,
        )
        self.tokens = TokenEmbedding(
            (image_size // patch_size)**2,
            embed_dim,
        )
        self.blocks = nn.Sequential(
            *(
                EncoderBlock(embed_dim, heads, mlp_dim)
                for _ in range(depth)
            )
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, images):
        if images.ndim != 4:
            return None
        if images.shape[-2:] != (self.image_size, self.image_size):
            return None

        patches = self.patches(images)
        if patches is None:
            return None

        return self.norm(self.blocks(self.tokens(patches)))
