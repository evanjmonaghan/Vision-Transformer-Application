# These tests compare the handwritten attention with PyTorch's reference,
# then check that tokens and gradients still flow through the full backbone.

import pytest
import torch
from torch import nn

from vit import SelfAttention, ViTBackbone


@pytest.mark.parametrize("heads", [1, 4])
def test_attention_matches_reference(heads):
    layer = SelfAttention(16, heads)
    reference = nn.MultiheadAttention(16, heads, batch_first=True, dropout=0)
    with torch.no_grad():
        reference.in_proj_weight.copy_(layer.qkv.weight)
        reference.in_proj_bias.copy_(layer.qkv.bias)
        reference.out_proj.load_state_dict(layer.output.state_dict())
    tokens = torch.randn(2, 5, 16, requires_grad=True)
    expected, weights = reference(tokens, tokens, tokens, average_attn_weights=False)
    actual = layer(tokens)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
    actual.square().mean().backward()
    assert tokens.grad is not None
    assert layer.qkv.weight.grad is not None


def test_backbone_and_token_gradients():
    model = ViTBackbone()
    images = torch.randn(2, 3, 32, 32)
    tokens = model(images)
    assert tokens is not None and tokens.shape == (2, 65, 128)
    tokens[:, 0, 0].sum().backward()
    assert model.tokens.cls.grad.abs().sum() > 0
    assert model.tokens.positions.grad.abs().sum() > 0
    assert model.blocks[0].attention.qkv.weight is not model.blocks[1].attention.qkv.weight
    assert model(torch.zeros(1, 3, 28, 28)) is None


def test_runway_size_backbone_smoke():
    model = ViTBackbone(image_size=224, patch_size=14, embed_dim=192, heads=6, depth=6, mlp_dim=768)
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 257, 192)
