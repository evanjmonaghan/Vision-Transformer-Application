import torch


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
