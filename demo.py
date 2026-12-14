import torch
from torch import nn

from patch_extraction import extract_patches
from runway_vit_improve import RunwayKeypointViT, decode
from vit import SelfAttention, VisionTransformer


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    with torch.inference_mode():
        image = torch.rand(1, 3, 32, 32)
        classifier = VisionTransformer().eval()
        patches = extract_patches(image, 4)
        encoded = classifier.backbone(image)
        logits = classifier(image)
        assert patches is not None and encoded is not None and logits is not None
        print('Classification shapes:', tuple(image.shape), '->', tuple(patches.shape),
              '->', tuple(encoded.shape), '->', tuple(logits.shape))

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
        heatmaps = runway(torch.rand(1, 3, 320, 320))
        points = decode(heatmaps)
        assert heatmaps.shape == (1, 4, 80, 80) and points.shape == (1, 4, 2)
        print('Runway shapes:', tuple(heatmaps.shape), '->', tuple(points.shape))
        print('Synthetic inputs and randomly initialized models; this only checks the implementation')


if __name__ == '__main__':
    main()
