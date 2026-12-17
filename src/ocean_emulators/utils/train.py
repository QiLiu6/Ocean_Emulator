from pathlib import Path

import torch

from ocean_emulators.utils.distributed import unwrap


def load_model_state(model: torch.nn.Module, checkpoint: dict) -> None:
    """Load the weights of a checkpoint, saved with or without DDP."""
    state = {k.removeprefix("module."): v for k, v in checkpoint["model"].items()}
    unwrap(model).load_state_dict(state)


class CheckpointPaths:
    def __init__(self, checkpoint_dir: Path):
        self.latest = checkpoint_dir / "ckpt.pt"
        self.ema = checkpoint_dir / "ema_ckpt.pt"
        self.best_validation = checkpoint_dir / "best_validation_ckpt.pt"
        self._dir = checkpoint_dir

    def at_epoch(self, epoch: int) -> Path:
        return self._dir / f"ckpt_{epoch}.pt"
