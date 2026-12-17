"""Training loss by depth, variable and channel.

The loss has 154 channels (two predicted states); these numbers use the first state.
"""

import torch

from ocean_emulators.constants import PROGNOSTIC_VARS, TensorMap


def get_depth_loss_dict(
    label: str, loss_per_channel: torch.Tensor
) -> dict[str, torch.Tensor]:
    tensor_map = TensorMap.get_instance()
    metrics = {}
    for depth in tensor_map.DEPTH_SET:
        metrics[f"{label}/loss/depth/depth_{depth}_loss"] = loss_per_channel[
            tensor_map.DP_3D_IDX[depth]
        ].mean()
    return metrics


def get_variable_loss_dict(
    label: str, loss_per_channel: torch.Tensor
) -> dict[str, torch.Tensor]:
    tensor_map = TensorMap.get_instance()
    metrics = {}
    for variable in tensor_map.VAR_SET:
        metrics[f"{label}/loss/variable/{variable}_loss"] = loss_per_channel[
            tensor_map.VAR_3D_IDX[variable]
        ].mean()
    return metrics


def get_channel_loss_dict(
    label: str, loss_per_channel: torch.Tensor
) -> dict[str, torch.Tensor]:
    return {
        f"{label}/loss/channel/{channel}_loss": loss_per_channel[i]
        for i, channel in enumerate(PROGNOSTIC_VARS)
    }
