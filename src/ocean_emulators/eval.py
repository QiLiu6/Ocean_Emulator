"""Roll out a checkpoint over a period and compare it to OM4.

    python -m ocean_emulators.eval configs/eval.yaml [--experiment.name=... ...]

Writes `predictions.zarr` (physical units) and logs metrics to W&B if enabled.
"""

import logging
import time

import torch

from ocean_emulators.aggregator import InferenceEvaluatorAggregator
from ocean_emulators.backend import init_eval_backend
from ocean_emulators.config import EvalConfig
from ocean_emulators.constants import TensorMap, construct_metadata
from ocean_emulators.datasets import InferenceDataset
from ocean_emulators.stepper import open_writer, rollout
from ocean_emulators.utils.data import (
    Normalize,
    get_inference_steps,
    spherical_area_weights,
)
from ocean_emulators.utils.distributed import is_main_process, set_seed
from ocean_emulators.utils.logging import (
    get_model_summary,
    handle_logging,
    handle_warnings,
)
from ocean_emulators.utils.train import load_model_state
from ocean_emulators.utils.wandb import WandBLogger

logger = logging.getLogger(__name__)


class Eval:
    """Model, data and normalization for a rollout (also used by scripts/)."""

    def __init__(self, cfg: EvalConfig) -> None:
        self.cfg = cfg
        if not cfg.data.forcing:
            raise NotImplementedError(
                "Rollouts with noise in place of the forcing are not implemented"
            )
        self.output_dir = cfg.experiment.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = init_eval_backend(cfg.backend)
        set_seed(cfg.experiment.rand_seed)

        TensorMap.init_instance()
        self.src = cfg.data.open(use_dask=True)
        self.area_weights = spherical_area_weights(self.src.data).to(self.device)
        self.normalize = Normalize.init_instance(self.src)

        self.sliced_src = self.src.slice(cfg.inference_time)
        self.inference_dataset = InferenceDataset(self.sliced_src)

        wet = self.src.masks.prognostic_with_hist().to(self.device)
        self.model = cfg.model.build(wet).to(self.device)
        get_model_summary(self.model, None, cfg.debug)
        checkpoint = torch.load(cfg.ckpt_path, map_location=self.device)
        load_model_state(self.model, checkpoint)
        self.model.eval()

        self.wandb_logger = WandBLogger.init_instance()
        self.wandb_logger.configure(
            cfg.experiment.wandb.mode != "disabled", is_main_process()
        )
        self.wandb_logger.setup_run(None, cfg, self.src)

    def run(self) -> None:
        start_time = time.perf_counter()
        aggregator = InferenceEvaluatorAggregator(
            n_timesteps=get_inference_steps(self.sliced_src),
            metadata=construct_metadata(self.src.data),
            area_weights=self.area_weights,
            wet=self.src.masks.prognostic.to(self.device),
        )
        writer = None
        if self.cfg.save_zarr:
            writer = open_writer(
                self.inference_dataset,
                self.output_dir,
                self.cfg.ckpt_path,
                self.cfg.num_model_steps_forward,
            )
        rollout(
            self.model,
            self.inference_dataset,
            aggregator,
            self.cfg.num_model_steps_forward,
            writer,
        )
        logs = {f"inference/{k}": v for k, v in aggregator.get_summary_logs().items()}
        seconds = time.perf_counter() - start_time
        self.wandb_logger.log({**logs, "eval_total_seconds": seconds}, step=None)
        logger.info(f"Evaluation finished in {seconds:.0f} s")
        self.wandb_logger.finish()


def main() -> None:
    cfg = EvalConfig.from_yaml_and_cli()
    cfg.experiment.output_dir.mkdir(parents=True, exist_ok=True)
    handle_logging(cfg.debug, cfg.experiment.output_dir)
    handle_warnings()
    try:
        Eval(cfg).run()
    except Exception:
        logger.exception("Evaluation failed")
        raise


if __name__ == "__main__":
    main()
