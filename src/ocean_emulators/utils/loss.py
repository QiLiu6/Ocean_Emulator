"""Loss of the residual model: MSE of the normalized increments, per channel."""

import torch
from torch.nn import functional as F

from ocean_emulators.constants import HIST, PROGNOSTIC_VARS, PrognosticMask
from ocean_emulators.utils.distributed import all_reduce_mean


class NormalizedDeltaLoss:
    """Unweighted masked MSE per output channel (land counts as zero error)."""

    mode = "explicit_normalized_delta_targets_v1"

    def __init__(self, statistics_sha256: str):
        self.statistics_sha256 = statistics_sha256

    def __call__(
        self, pred: torch.Tensor, target: torch.Tensor, wet: PrognosticMask
    ) -> torch.Tensor:
        wet = wet.to(device=pred.device)
        loss = F.mse_loss(pred * wet, target * wet, reduction="none").mean((0, 2, 3))
        if not torch.isfinite(loss).all():
            raise ValueError("The loss is not finite")
        return loss

    def state_dict(self) -> dict:
        # The weights are always one. They are kept so that checkpoints stay
        # interchangeable with the released ones.
        return {
            "physical_channel_weights": torch.ones(len(PROGNOSTIC_VARS)),
            "objective_mode": self.mode,
            "statistics_sha256": self.statistics_sha256,
        }

    def load_state_dict(self, state: dict) -> None:
        if (
            state["objective_mode"] != self.mode
            or state["statistics_sha256"] != self.statistics_sha256
            or not (state["physical_channel_weights"] == 1).all()
        ):
            raise ValueError("The checkpoint was trained with a different loss")


class DynamicChannelWeights:
    """Per-variable loss weights that keep every channel's contribution comparable.

    The dynamic loss of the Samudra 2 paper (Eqs. 5-6), as in the original
    `DynamicLoss` with time-major grouping. After each optimizer step, `update` takes
    the per-channel loss of one single-step forward pass. The new target weight of a
    variable is 1 / loss, averaged over the two output states and over processes,
    then clamped to at most `limit` times the smallest one. The weights follow the
    targets as a running mean over `WINDOW` updates, starting from one.
    """

    WINDOW = 25

    def __init__(self, limit: float, device: torch.device):
        if limit < 1:
            raise ValueError(f"The weight limit must be at least 1, got {limit}")
        self.limit = limit
        self.scale = torch.ones(len(PROGNOSTIC_VARS), device=device)

    def weights(self) -> torch.Tensor:
        """Weights of the 154 output channels (both states share a variable's weight)."""
        return self.scale.repeat(HIST + 1)

    def update(self, loss_per_channel: torch.Tensor) -> None:
        loss = loss_per_channel.detach().float()
        loss = torch.where(loss == 0, 1e-8, loss)
        target = (1.0 / loss).reshape(HIST + 1, len(PROGNOSTIC_VARS)).mean(0)
        target = all_reduce_mean(target)
        smallest = target.min()
        target = target.clamp(smallest, smallest * self.limit)
        self.scale = (self.scale * (self.WINDOW - 1) + target) / self.WINDOW

    def state_dict(self) -> dict:
        return {"scale": self.scale.detach().cpu(), "limit": self.limit}

    def load_state_dict(self, state: dict) -> None:
        if state["limit"] != self.limit:
            raise ValueError(
                f"The checkpoint used weight limit {state['limit']}, not {self.limit}"
            )
        self.scale = state["scale"].to(self.scale.device)
