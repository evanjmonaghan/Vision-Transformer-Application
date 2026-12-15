# Builds the vision transformer from patches through attention. 

import torch
from torch import nn

# Extract flattened patches from left to right and top to bottom
def extract_patches(images: torch.Tensor, patch_size: int) -> torch.Tensor | None:
    if images.ndim != 4:
        return None

    batch, channels, height, width = images.shape
    if patch_size <= 0 or height % patch_size != 0 or width % patch_size != 0:
        return None

    patch_rows = height // patch_size
    patch_cols = width // patch_size

    # Split spatial axes into patch indices and pixel offsets, then group pixels by patch
    grid = images.reshape(batch, channels, patch_rows, patch_size, patch_cols, patch_size)
    grid = grid.permute(0, 2, 4, 1, 3, 5)
    return grid.reshape(batch, patch_rows * patch_cols, channels * patch_size**2)


# Apply one shared trainable projection to every flattened patch
class PatchEmbedding(nn.Module):
    def __init__(self, patch_size: int = 4, channels: int = 3, embed_dim: int = 128):
        super().__init__()
        self.patch_size = patch_size
        self.channels = channels
        self.projection = nn.Linear(channels * patch_size**2, embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor | None:
        if images.ndim != 4 or images.shape[1] != self.channels:
            return None

        patches = extract_patches(images, self.patch_size)
        if patches is None:
            return None

        return self.projection(patches)


# Add one shared class token and one learned vector for each sequence position
class TokenEmbedding(nn.Module):
    def __init__(self, patch_count, embed_dim):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.positions = nn.Parameter(torch.empty(1, patch_count + 1, embed_dim))
        nn.init.trunc_normal_(self.positions, std=0.02)

    def forward(self, patches):
        cls = self.cls.expand(patches.shape[0], -1, -1)
        return torch.cat((cls, patches), dim=1) + self.positions


# Split the learned projections into heads and normalize scores over keys
class SelfAttention(nn.Module):
    def __init__(self, embed_dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = embed_dim // heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) / self.head_dim**0.5
        context = scores.softmax(dim=-1) @ value
        return self.output(context.transpose(1, 2).reshape(batch, length, width))


# Normalize before each residual branch
class EncoderBlock(nn.Module):
    def __init__(self, embed_dim, heads, mlp_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = SelfAttention(embed_dim, heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, embed_dim))

    def forward(self, tokens):
        tokens = tokens + self.attention(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


# Return the final class and spatial tokens so other heads can reuse the backbone
class ViTBackbone(nn.Module):
    def __init__(self, image_size=32, patch_size=4, embed_dim=128, heads=4, depth=4, mlp_dim=512):
        super().__init__()
        assert image_size > 0 and patch_size > 0 and image_size % patch_size == 0
        assert heads > 0 and embed_dim > 0 and embed_dim % heads == 0
        self.image_size = image_size
        self.patches = PatchEmbedding(patch_size=patch_size, embed_dim=embed_dim)
        self.tokens = TokenEmbedding((image_size // patch_size)**2, embed_dim)
        self.blocks = nn.Sequential(*(EncoderBlock(embed_dim, heads, mlp_dim) for _ in range(depth)))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, images):
        if images.ndim != 4 or images.shape[-2:] != (self.image_size, self.image_size):
            return None
        patches = self.patches(images)
        if patches is None:
            return None
        return self.norm(self.blocks(self.tokens(patches)))
