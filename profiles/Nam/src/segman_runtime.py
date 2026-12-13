"""PyTorch glue for the pinned SegMAN encoder and decoder, without the legacy runner."""

import torch
from torch import nn


class SegMANDecodeHead(nn.Module):
    """Parts of MMSeg's BaseDecodeHead used by SegMANDecoder.forward."""

    def __init__(self, in_channels, in_index, channels, num_classes, dropout_ratio,
                 norm_cfg, align_corners, input_transform, feat_proj_dim):
        super().__init__()
        if input_transform != "multiple_select":
            raise ValueError(f"SegMAN requires multiple_select, received {input_transform}")
        self.in_channels = in_channels
        self.in_index = in_index
        self.conv_cfg = None
        self.norm_cfg = norm_cfg
        self.act_cfg = {"type": "ReLU"}
        self.align_corners = align_corners
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)

    def _transform_inputs(self, inputs):
        return [inputs[index] for index in self.in_index]

    def cls_seg(self, features):
        return self.conv_seg(self.dropout(features))


def cross_scan(features):
    """Row-major, column-major and the reverse of each sequence (upstream Triton layout)."""
    rows = features.flatten(2)
    cols = features.transpose(-1, -2).flatten(2)
    return torch.stack((rows, cols, rows.flip(-1), cols.flip(-1)), dim=1)


def cross_merge(scans):
    """Map the four sequences back to row-major pixel order and sum."""
    batch, _, channels, height, width = scans.shape
    rows, cols, reverse_rows, reverse_cols = scans.flatten(3).unbind(1)
    cols = cols.reshape(batch, channels, width, height).transpose(-1, -2).flatten(2)
    reverse_cols = reverse_cols.flip(-1).reshape(batch, channels, width, height)
    reverse_cols = reverse_cols.transpose(-1, -2).flatten(2)
    return rows + cols + reverse_rows.flip(-1) + reverse_cols
