import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch
import wandb
from wandb.data_types import WBValue

from ocean_emulators.utils.multiton import Multiton

if TYPE_CHECKING:
    from ocean_emulators.config import AnyTopLevelConfig
    from ocean_emulators.utils.data import DataSource

logger = logging.getLogger(__name__)

# Metrics supported by wandb -- probably there are more possible types too
Metrics = Mapping[str, float | torch.Tensor | WBValue]

# Same as above but mutable when you're building something up
MetricsDict = dict[str, float | torch.Tensor | WBValue]


class WandBLogger(Multiton):
    """Logs to W&B from the main process; does nothing if W&B is disabled."""

    def _initialize(self) -> None:
        self._enabled = False

    def configure(self, enabled: bool, is_main_process: bool) -> None:
        self._enabled = enabled and is_main_process

    def setup_run(
        self, checkpoint: dict | None, cfg: "AnyTopLevelConfig", src: "DataSource"
    ) -> tuple[str | None, str]:
        """Start a W&B run, or continue the run of the checkpoint.

        Returns:
            The id (None if W&B is disabled) and the name of the run.
        """
        run_id, name = None, cfg.experiment.name
        if checkpoint is not None:
            run_id, name = checkpoint["wandb_id"], checkpoint["wandb_name"]
        if not self._enabled:
            return run_id, name

        options = {
            "config": {"data/attrs": src.data.attrs, "config": cfg.model_dump()},
            "name": name,
            "dir": cfg.experiment.output_dir,
            **cfg.experiment.wandb.model_dump(),
        }
        if run_id is not None:
            options.update(id=run_id, resume="must")
        return wandb.init(**options).id, name

    def watch(self, model: torch.nn.Module, **kwargs) -> None:
        """Log histograms of parameters and gradients."""
        if self._enabled:
            wandb.watch(model, **kwargs)

    def log(self, metrics: Metrics, step: int | None) -> None:
        if self._enabled:
            wandb.log(dict(metrics), step=step)

    def finish(self) -> None:
        if self._enabled:
            wandb.finish()


def get_record_to_wandb(label: str) -> Callable[[list[dict]], None]:
    """A function that logs a list of metrics, one W&B step per entry."""
    logger = WandBLogger.get_instance()
    step = 0

    def record_logs(logs: list[dict]) -> None:
        nonlocal step
        for log in logs:
            logger.log({f"{label}/{k}": v for k, v in log.items()}, step=step)
            step += 1

    return record_logs
