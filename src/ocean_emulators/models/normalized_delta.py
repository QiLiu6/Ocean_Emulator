"""Residual (normalized-delta) parameterization.

The network has two output heads of 77 channels each, one per 5-day state:

* head 1 is the increment from the last input state to the first new state,
* head 2 is the increment from the *predicted* first new state to the second one.

Each increment is divided by its standard deviation over the training period, so the
targets of all channels have comparable size. The scales are fixed; they are stored in
`normalized_delta_statistics.json` next to this file.
"""

import hashlib
import json
from pathlib import Path

import torch

from ocean_emulators.constants import BOUNDARY_VARS, HIST, PROGNOSTIC_VARS

STATISTICS_PATH = Path(__file__).with_name("normalized_delta_statistics.json")
STATISTICS_SHA256 = "e656743a0f93b58eca79a3fd77f82b9fb20a940f17309a5443b5876024db7a06"

N_STATE = len(PROGNOSTIC_VARS)  # 77 channels per state
N_OUT = (HIST + 1) * N_STATE  # 154: two states
N_IN = N_OUT + (HIST + 1) * len(BOUNDARY_VARS)  # 162: two states + forcing at both


class NormalizedDeltaTarget(torch.nn.Module):
    mode = "two_head_sequential_model_anchored_normalized_delta_v1"
    physical_increment_std: torch.Tensor
    input_state_std: torch.Tensor
    state_delta_scale: torch.Tensor

    def __init__(self):
        super().__init__()
        raw = STATISTICS_PATH.read_bytes()
        self.statistics_sha256 = hashlib.sha256(raw).hexdigest()
        if self.statistics_sha256 != STATISTICS_SHA256:
            raise ValueError(f"{STATISTICS_PATH} has been modified")
        data = json.loads(raw)
        if data["channel_names"] != PROGNOSTIC_VARS:
            raise ValueError("Wrong channel order in the increment statistics")
        increment_std = torch.tensor(
            data["physical_increment_std"], dtype=torch.float64
        )
        state_std = torch.tensor(data["input_state_std"], dtype=torch.float64)
        self.register_buffer("physical_increment_std", increment_std)
        self.register_buffer("input_state_std", state_std)
        # normalized increment -> increment of the normalized state
        self.register_buffer("state_delta_scale", increment_std / state_std)

    def _split(self, input_tensor: torch.Tensor, heads: torch.Tensor):
        """Return the last input state, both heads and the scale."""
        if input_tensor.shape[1] != N_IN or heads.shape[1] != N_OUT:
            raise ValueError(
                f"Expected {N_IN} input and {N_OUT} output channels, "
                f"got {input_tensor.shape[1]} and {heads.shape[1]}"
            )
        last_state = input_tensor[:, N_STATE:N_OUT]
        scale = self.state_delta_scale.to(input_tensor).view(1, N_STATE, 1, 1)
        return last_state, heads[:, :N_STATE], heads[:, N_STATE:], scale

    def decode(
        self, input_tensor: torch.Tensor, heads: torch.Tensor, wet: torch.Tensor
    ) -> torch.Tensor:
        """Turn the two heads into the two next normalized states."""
        last_state, delta1, delta2, scale = self._split(input_tensor, heads)
        state1 = torch.where(wet[:N_STATE], last_state + scale * delta1, 0.0)
        state2 = torch.where(wet[N_STATE:], state1 + scale * delta2, 0.0)
        return torch.cat((state1, state2), dim=1)

    def normalized_targets(
        self,
        input_tensor: torch.Tensor,
        heads: torch.Tensor,
        label: torch.Tensor,
        wet: torch.Tensor,
    ) -> torch.Tensor:
        """The increments the heads should have predicted."""
        last_state, delta1, _, scale = self._split(input_tensor, heads)
        state1 = torch.where(wet[:N_STATE], last_state + scale * delta1, 0.0)
        # Do not detach: the gradient through the predicted state1 is part of the method.
        target1 = (label[:, :N_STATE] - last_state) / scale
        target2 = (label[:, N_STATE:] - state1) / scale
        return torch.where(wet, torch.cat((target1, target2), dim=1), 0.0)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # The scales define what the weights mean, so a checkpoint must agree with them.
        error_msgs = args[-1]
        for name in ("physical_increment_std", "input_state_std", "state_delta_scale"):
            saved = state_dict.get(prefix + name)
            if saved is not None and not torch.equal(
                saved.detach().cpu(), getattr(self, name).detach().cpu()
            ):
                error_msgs.append(f"Increment scale mismatch: {prefix + name}")
        super()._load_from_state_dict(state_dict, prefix, *args)

    def specification(self) -> dict:
        """Description stored in checkpoints."""
        return {
            "mode": self.mode,
            "statistics_sha256": self.statistics_sha256,
            "physical_increment_std": self.physical_increment_std.detach().cpu(),
            "input_state_std": self.input_state_std.detach().cpu(),
            "state_delta_scale": self.state_delta_scale.detach().cpu(),
            "increment_mean_subtracted": False,
            "anchor_gradient_detached": False,
        }

    def check_specification(self, saved: dict) -> None:
        """Raise if a checkpoint was trained with another target definition."""
        if (
            saved["mode"] != self.mode
            or saved["statistics_sha256"] != self.statistics_sha256
        ):
            raise ValueError("The checkpoint was trained with a different target")
