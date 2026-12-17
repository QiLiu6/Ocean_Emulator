from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ocean_emulators.models.modules.blocks import (
    AvgPool,
    ConvNeXtBlock,
    ZonallyPeriodicBilinearUpsample,
)


class UNetBackbone(nn.Module):
    """ConvNeXt U-Net with additive skip connections.

    Args:
        in_channels: Number of input channels.
        ch_width: Channels of each level going down; reversed going up.
        dilation: Dilation of the convolutions at each level.
        kernel_size: Kernel size of the convolutions.
        upscale_factor: Hidden channels / input channels inside each block.
        pad: Padding mode in longitude (latitude is zero-padded).
        activation_checkpointing: Recompute every layer in the backward pass instead
            of storing its activations (slower, much less memory).
    """

    def __init__(
        self,
        in_channels: int,
        ch_width: list[int],
        dilation: list[int],
        kernel_size: int,
        upscale_factor: int,
        pad: str,
        activation_checkpointing: bool,
    ):
        super().__init__()
        assert len(ch_width) == len(dilation), (
            "`ch_width` and `dilation` must have the same length."
        )
        self.out_channels = ch_width[0]
        self.num_levels = len(ch_width)
        self.activation_checkpointing = activation_checkpointing

        def block(a: int, b: int, level_dilation: int) -> ConvNeXtBlock:
            return ConvNeXtBlock(
                in_channels=a,
                out_channels=b,
                kernel_size=kernel_size,
                dilation=level_dilation,
                upscale_factor=upscale_factor,
                pad=pad,
            )

        layers: list[nn.Module] = []
        # Going down
        for (a, b), d in zip(pairwise([in_channels, *ch_width]), dilation, strict=True):
            layers += [block(a, b, d), AvgPool()]
        # Bottom
        layers += [
            block(ch_width[-1], ch_width[-1], dilation[-1]),
            ZonallyPeriodicBilinearUpsample(),
        ]
        # Going up
        for (a, b), d in zip(pairwise(ch_width[::-1]), dilation[:0:-1], strict=True):
            layers += [block(a, b, d), ZonallyPeriodicBilinearUpsample()]
        # Output block; it uses the dilation of the level below, as in the released model
        layers.append(block(ch_width[0], ch_width[0], dilation[1]))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for i, layer in enumerate(self.layers):
            if self.activation_checkpointing:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)

            going_down = i < 2 * self.num_levels
            if going_down and isinstance(layer, ConvNeXtBlock):
                skips.append(x)
            elif isinstance(layer, ZonallyPeriodicBilinearUpsample):
                skip = skips.pop()
                # Pooling drops the last row/column of odd grids; pad them back
                dh = skip.shape[2] - x.shape[2]
                dw = skip.shape[3] - x.shape[3]
                x = F.pad(x, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
                x = x + skip
        return x
