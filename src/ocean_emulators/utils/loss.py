"""Loss of the residual model: MSE of the normalized increments, per channel."""

import torch
from torch.nn import functional as F

from ocean_emulators.constants import PROGNOSTIC_VARS, PrognosticMask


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
