import torch
from torch import nn

from runway_vit import PATCH, RunwayKeypointViT, decode
from vit import SelfAttention, extract_patches


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    with torch.inference_mode():
        custom = SelfAttention(16, 4).eval()
        reference = nn.MultiheadAttention(16, 4, batch_first=True).eval()
        reference.in_proj_weight.copy_(custom.qkv.weight)
        reference.in_proj_bias.copy_(custom.qkv.bias)
        reference.out_proj.load_state_dict(custom.output.state_dict())
        tokens = torch.randn(2, 5, 16)
        actual = custom(tokens)
        expected, _ = reference(tokens, tokens, tokens)
        torch.testing.assert_close(actual, expected)
        print('Matched-weight attention max absolute difference:', (actual - expected).abs().max().item())

        runway = RunwayKeypointViT(320).eval()
        image = torch.rand(1, 3, 320, 320)
        patches = extract_patches(image, PATCH)
        encoded = runway.backbone(image * 2 - 1)
        heatmaps = runway(image)
        points = decode(heatmaps)
        assert patches is not None and patches.shape == (1, 256, 1200)
        assert encoded is not None and encoded.shape == (1, 257, 64)
        assert heatmaps.shape == (1, 4, 80, 80) and points.shape == (1, 4, 2)
        print('Runway shapes (image -> patches -> tokens -> heatmaps -> corners):',
              ' -> '.join(str(tuple(t.shape)) for t in (image, patches, encoded, heatmaps, points)))
        print('Synthetic inputs and randomly initialized models; this only checks the implementation')


if __name__ == '__main__':
    main()
