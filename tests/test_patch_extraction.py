# These checks make sure patch extraction keeps the pixels in row-major order.

import torch

from vit import extract_patches


# Check the actual pixels so a correct shape alone cannot pass
def test_patch_order():
    image = torch.arange(16).reshape(1, 1, 4, 4)
    expected = torch.tensor(
        [[[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]]
    )

    patches = extract_patches(image, 2)
    assert patches is not None
    assert torch.equal(patches, expected)


def test_invalid_inputs_return_none():
    image = torch.zeros(1, 1, 4, 4)

    assert extract_patches(image[0], 2) is None
    assert extract_patches(image, 0) is None
    assert extract_patches(image, 3) is None


def test_rgb_shape_and_gradients():
    images = torch.zeros(2, 3, 32, 32, requires_grad=True)

    patches = extract_patches(images, 4)
    assert patches is not None
    assert patches.shape == (2, 64, 48)

    patches.sum().backward()
    assert images.grad is not None
    assert torch.equal(images.grad, torch.ones_like(images))
