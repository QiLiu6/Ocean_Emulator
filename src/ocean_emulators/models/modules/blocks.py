"""Building blocks of the U-Net."""

import torch
from torch import nn
from torch.nn import functional as F


def pad_globe(x: torch.Tensor, n: int, zonal_mode: str) -> torch.Tensor:
    """Pad n cells: `zonal_mode` (periodic) in longitude, zeros in latitude."""
    x = F.pad(x, (n, n, 0, 0), mode=zonal_mode)
    return F.pad(x, (0, 0, n, n), mode="constant")


class CappedGELU(nn.Module):
    """GELU with a maximum output value."""

    def __init__(self, cap_value: float = 10.0):
        super().__init__()
        self.gelu = nn.GELU()
        self.cap = nn.Buffer(torch.tensor(cap_value, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.gelu(x), max=self.cap)


class AvgPool(nn.Module):
    """2x average pooling."""

    def __init__(self):
        super().__init__()
        self.avgpool = nn.AvgPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avgpool(x)


class ZonallyPeriodicBilinearUpsample(nn.Module):
    """2x bilinear upsampling that is periodic in longitude."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad one column on each side so the interpolation sees across the seam,
        # then crop the padding (2 columns per side after upsampling).
        width = x.shape[-1]
        upsampled = F.interpolate(
            F.pad(x, (1, 1, 0, 0), mode="circular"),
            scale_factor=(2, 2),
            mode="bilinear",
            align_corners=False,
        )
        return upsampled[..., 2 : 2 + 2 * width]


class ConvNeXtBlock(nn.Module):
    """ConvNeXt-style block with dilated convolutions.

    Modified from the HEALPix weather model of
    https://github.com/CognitiveModeling/dlwp-hpx/blob/main/src/dlwp-hpx/dlwp/model/modules/blocks.py
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        upscale_factor: int,
        pad: str,
    ):
        super().__init__()
        assert kernel_size % 2 != 0, "Cannot use even kernel sizes!"
        self.n_pad = dilation * (kernel_size - 1) // 2
        self.pad = pad

        self.skip_module: nn.Module
        if in_channels == out_channels:
            self.skip_module = nn.Identity()
        else:
            self.skip_module = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        hidden = in_channels * upscale_factor
        self.convblock = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size, dilation=dilation),
            nn.BatchNorm2d(hidden),
            CappedGELU(),
            nn.Conv2d(hidden, hidden, kernel_size, dilation=dilation),
            nn.BatchNorm2d(hidden),
            CappedGELU(),
            nn.Conv2d(hidden, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip_module(x)
        for layer in self.convblock:
            if isinstance(layer, nn.Conv2d) and layer.kernel_size[0] != 1:
                x = pad_globe(x, self.n_pad, self.pad)
            x = layer(x)
        return skip + x
