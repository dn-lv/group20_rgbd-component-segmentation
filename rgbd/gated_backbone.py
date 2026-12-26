"""Validity-aware geometry residual fusion for the existing RGB ResNet.

The inherited RGB parameter names are deliberately unchanged, so RGB
Mask2Former checkpoints load without renaming any pretrained tensors. Geometry
is encoded independently and enters only the returned multiscale features.
"""
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from mmdet.models.backbones import ResNet
from mmdet.registry import MODELS


def _conv_gn(in_channels: int, out_channels: int, stride: int = 1):
    """Small-batch-safe geometry block; no BatchNorm running statistics."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.SiLU(inplace=True),
    )


class _SpatialGate(nn.Module):
    """Learn an RGB/geometry-dependent spatial confidence at one scale."""

    def __init__(self, rgb_channels: int, depth_channels: int):
        super().__init__()
        self.rgb = nn.Conv2d(rgb_channels, 8, 1, bias=False)
        self.geometry = nn.Conv2d(depth_channels, 8, 1, bias=False)
        self.coverage = nn.Conv2d(1, 8, 1, bias=True)
        self.out = nn.Conv2d(8, 1, 1, bias=True)

    def forward(self, rgb, geometry, coverage):
        hidden = self.rgb(rgb) + self.geometry(geometry) + self.coverage(coverage)
        return torch.sigmoid(self.out(F.silu(hidden)))


@MODELS.register_module()
class GeometryGatedResNet(ResNet):
    """RGB ResNet plus a small validity-aware depth pyramid.

    Inputs must be normalized ``[R, G, B, D, validity]``. Depth normalization
    uses training-only statistics. Validity survives synchronized crop, resize,
    and flip as channel five; fractional boundary pixels are treated as invalid
    before deriving local contrast and gradients. The RGB stem remains 3-channel.

    With initial zero residual scales, outputs are exactly the inherited RGB
    backbone outputs. This protects pretrained RGB predictions at initialization.
    The first backward pass learns residual scales, and following passes also
    train the geometry encoder and gates. All-invalid depth always produces
    exactly the RGB backbone outputs, even after the scales have learned.
    """

    def __init__(self,
                 depth: int = 50,
                 in_channels: int = 3,
                 depth_widths: Sequence[int] = (32, 48, 64, 96),
                 max_residual_scale: float = .5,
                 valid_threshold: float = .999,
                 contrast_kernel: int = 17,
                 contrast_gain: float = 4.,
                 gradient_gain: float = 8.,
                 **kwargs):
        if in_channels != 3:
            raise ValueError('GeometryGatedResNet keeps a 3-channel RGB stem')
        if len(depth_widths) != 4 or any(w <= 0 or w % 8 for w in depth_widths):
            raise ValueError('Expected four positive geometry widths divisible by 8')
        if contrast_kernel < 3 or contrast_kernel % 2 != 1:
            raise ValueError('contrast_kernel must be an odd integer >= 3')
        if not 0 < max_residual_scale <= 1 or not 0 < valid_threshold <= 1:
            raise ValueError('Invalid residual scale or validity threshold')
        kwargs.setdefault('frozen_stages', -1)
        kwargs.setdefault('norm_eval', True)
        super().__init__(depth=depth, in_channels=in_channels, **kwargs)
        if (self.num_stages != 4 or tuple(self.out_indices) != (0, 1, 2, 3)
                or tuple(self.strides) != (1, 2, 2, 2)
                or tuple(self.dilations) != (1, 1, 1, 1)):
            raise ValueError('Geometry fusion requires the standard four ResNet scales')

        self.max_residual_scale = float(max_residual_scale)
        self.valid_threshold = float(valid_threshold)
        self.contrast_kernel = int(contrast_kernel)
        self.contrast_gain = float(contrast_gain)
        self.gradient_gain = float(gradient_gain)
        widths = tuple(int(w) for w in depth_widths)
        self.depth_stem = nn.Sequential(_conv_gn(5, 16, stride=2),
                                        _conv_gn(16, widths[0], stride=2))
        self.depth_stages = nn.ModuleList()
        self.depth_projections = nn.ModuleList()
        self.depth_gates = nn.ModuleList()
        previous = widths[0]
        for level, width in enumerate(widths):
            self.depth_stages.append(nn.Sequential(
                _conv_gn(previous, width, stride=1 if level == 0 else 2),
                _conv_gn(width, width)))
            channels = self.base_channels * self.block.expansion * 2**level
            self.depth_projections.append(nn.Sequential(
                nn.Conv2d(width, channels, 1, bias=False),
                nn.GroupNorm(32, channels)))
            self.depth_gates.append(_SpatialGate(channels, width))
            previous = width
        # Inherited Conv/Norm initializers do not touch standalone parameters.
        # No blanket post-load reset is used, so trained scales resume correctly.
        self.fusion_scales = nn.Parameter(torch.zeros(4))

    def geometry_inputs(self, inputs):
        """Derive local geometry after all geometric data augmentation."""
        validity = (inputs[:, 4:5] >= self.valid_threshold).to(inputs.dtype)
        depth = inputs[:, 3:4] * validity
        kernel = self.contrast_kernel
        valid_fraction = F.avg_pool2d(validity, kernel, 1, kernel // 2,
                                     count_include_pad=False)
        local_depth = F.avg_pool2d(depth, kernel, 1, kernel // 2,
                                  count_include_pad=False)
        local_depth = local_depth / valid_fraction.clamp_min(1e-6)
        contrast = ((depth - local_depth) * self.contrast_gain).clamp(-3, 3)
        contrast = contrast * validity
        dx = (depth[:, :, :, 1:] - depth[:, :, :, :-1])
        dx = dx * validity[:, :, :, 1:] * validity[:, :, :, :-1]
        dx = F.pad((dx * self.gradient_gain).clamp(-3, 3), (0, 1, 0, 0))
        dy = (depth[:, :, 1:, :] - depth[:, :, :-1, :])
        dy = dy * validity[:, :, 1:, :] * validity[:, :, :-1, :]
        dy = F.pad((dy * self.gradient_gain).clamp(-3, 3), (0, 0, 0, 1))
        return torch.cat((depth, validity, contrast, dx, dy), dim=1), validity

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != 5:
            raise ValueError('Expected N x 5 x H x W [RGB, depth, validity] input')
        rgb_features = super().forward(inputs[:, :3])
        geometry, validity = self.geometry_inputs(inputs)
        geometry = self.depth_stem(geometry)
        scales = self.max_residual_scale * torch.tanh(self.fusion_scales)
        outputs = []
        for level, rgb in enumerate(rgb_features):
            geometry = self.depth_stages[level](geometry)
            # Standard 1024 inputs align exactly; interpolate odd image sizes.
            aligned = geometry
            if aligned.shape[-2:] != rgb.shape[-2:]:
                aligned = F.interpolate(aligned, size=rgb.shape[-2:],
                                        mode='bilinear', align_corners=False)
            coverage = F.adaptive_avg_pool2d(validity, rgb.shape[-2:])
            gate = self.depth_gates[level](rgb, aligned, coverage)
            residual = self.depth_projections[level](aligned)
            outputs.append(rgb + scales[level] * coverage * gate * residual)
        return tuple(outputs)

    @torch.no_grad()
    def fusion_diagnostics(self):
        """Explicit reporting helper; keep CPU synchronization out of forward."""
        raw = self.fusion_scales.detach().cpu()
        effective = self.max_residual_scale * torch.tanh(raw)
        return dict(raw_scales=raw.tolist(), effective_scales=effective.tolist(),
                    geometry_parameters=sum(p.numel() for n, p in
                                            self.named_parameters()
                                            if n.startswith('depth_')))
