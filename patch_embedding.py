import torch
from torch import nn

from patch_extraction import extract_patches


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
