# This checks that patch projection preserves row-major pixel order,
# and that gradients reach both RGB inputs and learned parameters.

import torch

from vit import PatchEmbedding


# Select the first and last pixel of each patch with fixed weights
def test_projection_preserves_patch_order():
    embedding = PatchEmbedding(patch_size=2, channels=1, embed_dim=2)
    with torch.no_grad():
        embedding.projection.weight.copy_(torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 1.]]))
        embedding.projection.bias.zero_()

    images = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    tokens = embedding(images)
    assert tokens is not None
    assert torch.equal(tokens, torch.tensor([[[0., 5.], [2., 7.], [8., 13.], [10., 15.]]]))


def test_rgb_embeddings_and_gradients():
    embedding = PatchEmbedding()
    images = torch.ones(2, 3, 32, 32, requires_grad=True)

    tokens = embedding(images)
    assert tokens is not None
    assert tokens.shape == (2, 64, 128)
    tokens.sum().backward()

    assert images.grad is not None
    for parameter in embedding.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad).item() > 0


def test_invalid_image_dimensions_return_none():
    embedding = PatchEmbedding()

    assert embedding(torch.zeros(3, 32, 32)) is None
    assert embedding(torch.zeros(1, 1, 32, 32)) is None
    assert embedding(torch.zeros(1, 3, 31, 32)) is None
