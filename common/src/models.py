"""A-036 · local inference in the original 19-class order. No server required."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .constants import CLASS_NAMES, NUM_CLASSES


class SegFormer(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        spec = SegformerConfig.from_json_file(str(Path(__file__).parent.parent / 'architecture.json'))
        if tuple(spec.id2label[i] for i in range(19)) != CLASS_NAMES:
            raise ValueError('Sai thứ tự lớp SegFormer.')
        self.net = SegformerForSemanticSegmentation(spec)

    def predict_logits(self, images):
        return self.net(pixel_values=images).logits


class SegMAN(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        from ._segman_upstream.decoder import SegMANDecoder
        from ._segman_upstream.encoder import SegMANEncoder_s

        self.backbone = SegMANEncoder_s()
        self.decode_head = SegMANDecoder(
            in_channels=[64, 144, 288, 512], in_index=[0, 1, 2, 3], channels=144,
            feat_proj_dim=288, dropout_ratio=0.1, num_classes=NUM_CLASSES,
            norm_cfg={"type": "SyncBN", "requires_grad": True}, align_corners=False,
        )
        self.size_divisor = model_cfg["size_divisor"]

    def train(self, mode=True):
        super().train(mode)
        # The pooled 1×1 branch cannot estimate batch statistics with one image.
        # Keep its pretrained running statistics, with trainable affine parameters.
        self.decode_head.image_pool[1].norm.eval()
        return self

    def predict_logits(self, images):
        h, w = images.shape[-2:]
        stride = self.size_divisor
        # The last encoder stage needs at least a 7×7 neighborhood (stride 32).
        pad_h, pad_w = max(224 - h, (-h) % stride), max(224 - w, (-w) % stride)
        if pad_h or pad_w:
            images = F.pad(images, (0, pad_w, 0, pad_h))
        logits = self.decode_head(self.backbone(images))
        if pad_h or pad_w:
            logits = F.interpolate(logits.float(), size=images.shape[-2:], mode="bilinear", align_corners=False)
            logits = logits[..., :h, :w]
        return logits

    def backbone_and_head(self):
        return list(self.backbone.parameters()), list(self.decode_head.parameters())


