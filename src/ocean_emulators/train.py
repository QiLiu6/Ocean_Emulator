r"""Train the residual model.

python -m torch.distributed.run --standalone --nproc-per-node=4 \
        -m ocean_emulators.train configs/train.yaml [--experiment.name=... ...]
"""

import contextlib
import datetime
import logging
import multiprocessing
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler

from ocean_emulators.aggregator import TrainAggregator, ValidateAggregator
from ocean_emulators.aggregator.loss import (
    get_channel_loss_dict,
    get_depth_loss_dict,
    get_variable_loss_dict,
)
from ocean_emulators.backend import init_train_backend
from ocean_emulators.config import TimeConfig, TrainConfig
from ocean_emulators.constants import PROGNOSTIC_VARS, TensorMap, construct_metadata
from ocean_emulators.datasets import (
    TrainData,
    TrainDataLoader,
    TrainDataset,
    collate_raw_train_data,
)
from ocean_emulators.stepper import train_batch, validate_batch
from ocean_emulators.utils.data import Normalize, spherical_area_weights
from ocean_emulators.utils.device import using_gpu
from ocean_emulators.utils.distributed import (
    all_reduce_mean,
    all_reduce_sum,
    is_main_process,
    set_seed,
    unwrap,
)
from ocean_emulators.utils.ema import EMATracker
from ocean_emulators.utils.logging import (
    MetricLogger,
    SmoothedValue,
    get_model_summary,
    handle_logging,
    handle_warnings,
)
from ocean_emulators.utils.loss import DynamicChannelWeights, NormalizedDeltaLoss
from ocean_emulators.utils.train import CheckpointPaths, load_model_state
from ocean_emulators.utils.wandb import Metrics, WandBLogger

logger = logging.getLogger(__name__)

N_STATE = len(PROGNOSTIC_VARS)


def per_head_logs(prefix: str, per_channel: torch.Tensor) -> dict[str, torch.Tensor]:
    """Name the 154 output channels: lead1 is the first predicted state, lead2 the second."""
    return {
        f"{prefix}/lead{head + 1}/{name}": per_channel[head * N_STATE + channel]
        for head in range(2)
        for channel, name in enumerate(PROGNOSTIC_VARS)
    }


class Trainer:
    model: nn.Module

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        cfg.experiment.nets_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_yaml(cfg.experiment.output_dir / "config.yaml")
        if cfg.train_time.overlaps(cfg.val_time):
            raise ValueError(
                f"Training period {cfg.train_time} overlaps "
                f"with validation period {cfg.val_time}"
            )

        self.device, self.distributed = init_train_backend(cfg.backend)
        set_seed(cfg.experiment.rand_seed)

        # Data
        TensorMap.init_instance()
        self.src = cfg.data.open(use_dask=False)
        self.metadata = construct_metadata(self.src.data)
        self.area_weights = spherical_area_weights(self.src.data).to(self.device)
        Normalize.init_instance(self.src)
        self.executor: ThreadPoolExecutor | None = None
        if cfg.data.concurrent_compute:
            self.executor = ThreadPoolExecutor(thread_name_prefix="concurrent_compute")

        # Model and optimizer
        wet = self.src.masks.prognostic_with_hist().to(self.device)
        self.model = cfg.model.build(wet).to(self.device)
        self.loss_fn = NormalizedDeltaLoss(
            self.model.normalized_delta_target.statistics_sha256
        )
        self.dynamic_weights: DynamicChannelWeights | None = None
        if cfg.loss_weighting == "dynamic":
            self.dynamic_weights = DynamicChannelWeights(cfg.dynamic_limit, self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=cfg.epochs
        )

        # State that a checkpoint restores
        self.start_epoch = 1
        self.num_batches_seen = 0
        self.best_val_loss = 1e8

        self.ckpt_paths = CheckpointPaths(cfg.experiment.nets_dir)
        resume_path = cfg.resume_ckpt_path
        if cfg.preemptible and self.ckpt_paths.latest.is_file():
            resume_path = self.ckpt_paths.latest
        checkpoint = None
        if resume_path is not None:
            logger.info(f"Resuming from {resume_path}")
            checkpoint = torch.load(resume_path, map_location=self.device)

        self.wandb_logger = WandBLogger.init_instance()
        self.wandb_logger.configure(
            cfg.experiment.wandb.mode != "disabled", is_main_process()
        )
        self.wandb_id, self.wandb_name = self.wandb_logger.setup_run(
            checkpoint, cfg, self.src
        )

        if checkpoint is not None:
            self.load_checkpoint(checkpoint)
        if self.distributed is not None:
            self.model = nn.parallel.DistributedDataParallel(
                nn.SyncBatchNorm.convert_sync_batchnorm(self.model),
                device_ids=[self.distributed.gpu],
            )
        if checkpoint is None:
            self._ema = EMATracker(self.model, decay=cfg.ema_decay)

        self.train_loader = self._make_loader(cfg.train_time, cfg.steps, train=True)
        self.val_loader = self._make_loader(cfg.val_time, steps=1, train=False)

    def _make_loader(
        self, period: TimeConfig, steps: int, *, train: bool
    ) -> TrainDataLoader:
        dataset = TrainDataset(
            self.cfg.data.period(self.src, period),
            steps,
            self.executor,
            forcing=self.cfg.data.forcing,
            seed=self.cfg.experiment.rand_seed,
        )
        sampler: DistributedSampler | RandomSampler
        if self.distributed is not None:
            sampler = DistributedSampler(dataset, shuffle=train)
        else:
            sampler = RandomSampler(dataset)
        num_workers = self.cfg.data.num_workers
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            sampler=sampler,
            num_workers=num_workers,
            prefetch_factor=1 if num_workers > 0 else None,
            pin_memory=using_gpu(),
            drop_last=train,
            collate_fn=collate_raw_train_data,
            multiprocessing_context=(
                multiprocessing.get_context("fork") if num_workers > 0 else None
            ),
        )
        return TrainDataLoader(loader, dataset, self.device)

    # ------------------------------------------------------------------ training loop
    def run(self) -> None:
        logger.info("Starting training")
        self.wandb_logger.watch(self.model, log="all")
        start_time = time.perf_counter()
        for epoch in range(self.start_epoch, self.cfg.epochs + 1):
            for loader in (self.train_loader, self.val_loader):
                if isinstance(loader.sampler, DistributedSampler):
                    loader.sampler.set_epoch(epoch)
            # New noise forcing in each epoch for training; validation keeps the same
            self.train_loader.dataset.set_epoch(epoch)

            epoch_start = time.perf_counter()
            train_stats = self.train_one_epoch(epoch)
            train_end = time.perf_counter()
            val_stats = self.validate_one_epoch(epoch)
            val_end = time.perf_counter()

            val_loss = val_stats["val/mean/loss"]
            logger.info(f"Achieved Train Loss = {train_stats['train/mean/loss']:.3f}")
            logger.info(f"Achieved Validation Loss = {val_loss:.3f}")
            if is_main_process():
                self.save_all_checkpoints(epoch, val_loss)
                self.wandb_logger.log(
                    {
                        **train_stats,
                        **val_stats,
                        "epoch": epoch,
                        "epoch_train_seconds": train_end - epoch_start,
                        "epoch_validation_seconds": val_end - train_end,
                        "epoch_total_seconds": time.perf_counter() - epoch_start,
                    },
                    step=self.num_batches_seen,
                )

        seconds = int(time.perf_counter() - start_time)
        logger.info(f"Training time {datetime.timedelta(seconds=seconds)}")
        self.finish()

    def train_one_epoch(self, epoch: int) -> Metrics:
        self.model.train()
        aggregator = TrainAggregator()
        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        header = f"Training Epoch: [{epoch}]"
        lr = self.scheduler.get_last_lr()[0]
        self.optimizer.zero_grad()

        for i, data in enumerate(metric_logger.log_every(self.train_loader, 1, header)):
            if self.cfg.debug and i == 4:
                break
            if self.num_batches_seen == 0:
                get_model_summary(self.model, data, self.cfg.debug)

            weights = None
            if self.dynamic_weights is not None:
                weights = self.dynamic_weights.weights()
            output = train_batch(self.model, data, self.loss_fn, weights)
            output.loss.backward()
            aggregator.record_batch(output)
            self.num_batches_seen += 1

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 1.0, error_if_nonfinite=True
            )
            self.optimizer.step()
            self.optimizer.zero_grad()
            self._ema(model=self.model)

            loss = all_reduce_mean(output.loss.detach())
            per_channel = all_reduce_mean(output.loss_per_channel.detach())
            meters = metric_logger.meters
            metrics = {
                "train/batch/loss": loss,
                "train/batch/lr": lr,
                "train/batch/ema_cur_decay": self._ema.cur_decay.item(),
                **get_channel_loss_dict("train", per_channel),
                **get_depth_loss_dict("train", per_channel),
                **get_variable_loss_dict("train", per_channel),
                **per_head_logs("train/normalized_delta", per_channel),
                "train/batch/data_load_time": meters["data_load_time"].value,
                "train/batch/data_wait_time": meters["data_wait_time"].value,
            }
            if self.dynamic_weights is not None:
                scale = self.dynamic_weights.scale
                metrics["train/batch/loss_unweighted"] = per_channel.mean()
                metrics.update(
                    {
                        f"train/loss_weight/{name}": weight
                        for name, weight in zip(PROGNOSTIC_VARS, scale, strict=True)
                    }
                )
            if meters["iter_time"].count > 0:
                metrics["train/batch/iter_time"] = meters["iter_time"].value
            self.wandb_logger.log(metrics, step=self.num_batches_seen)
            metric_logger.update(loss=loss.item(), lr=lr)

            self._update_batch_norm(data)

        self.scheduler.step()
        return aggregator.get_logs()

    @torch.no_grad()
    def _update_batch_norm(self, data: TrainData) -> None:
        """One extra forward pass on the first step, after the optimizer step.

        It changes the running statistics of the BatchNorm layers. The released
        model was trained with it, so it is needed to reproduce that training. With
        dynamic loss weighting, the per-channel loss of this pass updates the weights,
        as in the original dynamic loss.
        """
        first_step = TrainData(data.label_mask)
        first_step.append(*data[0])
        if self.dynamic_weights is None:
            self.model(first_step)
        else:
            loss_fn = partial(self.loss_fn, wet=data.label_mask)
            self.dynamic_weights.update(self.model(first_step, loss_fn=loss_fn))

    # --------------------------------------------------------------------- validation
    def validate_one_epoch(self, epoch: int) -> dict:
        """Validate the current and the EMA weights; "val/" refers to the EMA weights."""
        before = self._rng_state()
        current = self._validate(epoch)
        # Validating twice must not change the random numbers used in training
        after = self._rng_state()
        self._set_rng_state(before)
        with self._ema_weights():
            ema = self._validate(epoch)
        self._set_rng_state(after)
        return {
            **ema,
            **{k.replace("val/", "val_ordinary/", 1): v for k, v in current.items()},
            **{k.replace("val/", "val_ema/", 1): v for k, v in ema.items()},
        }

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict:
        self.model.eval()
        aggregator = ValidateAggregator(
            metadata=self.metadata,
            area_weights=self.area_weights,
            wet=self.src.masks.prognostic.to(self.device),
        )
        metric_logger = MetricLogger(delimiter="  ")
        header = f"One-Step Validation Epoch: [{epoch}]"
        # Sums over samples: loss per channel, MSE of the decoded states, sample count
        loss_sum = torch.zeros(2 * N_STATE, dtype=torch.float64, device=self.device)
        mse_sum = torch.zeros_like(loss_sum)
        count = torch.zeros(1, dtype=torch.float64, device=self.device)

        for i, data in enumerate(metric_logger.log_every(self.val_loader, 1, header)):
            if self.cfg.debug and i == 4:
                break
            output = validate_batch(self.model, data, self.loss_fn)
            n = output.target_data.shape[0]
            wet = data.label_mask.to(self.device)
            error = (output.gen_data - output.target_data) * wet
            loss_sum += output.loss_per_channel.double() * n
            mse_sum += error.square().mean((0, 2, 3)).double() * n
            count += n
            aggregator.record_validation_batch(output)
            metric_logger.update(loss=output.loss)

        for total in (loss_sum, mse_sum, count):
            all_reduce_sum(total)
        return {
            **aggregator.get_logs(label="val"),
            **per_head_logs("val/normalized_delta", loss_sum / count),
            **per_head_logs("val/decoded_state_mse", mse_sum / count),
            "val/padded_example_count": count[0],
        }

    def _rng_state(self) -> tuple:
        gpu = torch.cuda.get_rng_state(self.device) if using_gpu() else None
        return random.getstate(), np.random.get_state(), torch.get_rng_state(), gpu

    def _set_rng_state(self, state: tuple) -> None:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state(state[3], self.device)

    # -------------------------------------------------------------------- checkpoints
    @contextlib.contextmanager
    def _ema_weights(self):
        """Use the EMA weights inside this context."""
        self._ema.store(parameters=self.model.parameters())
        self._ema.copy_to(model=self.model)
        try:
            yield
        finally:
            self._ema.restore(parameters=self.model.parameters())

    def save_all_checkpoints(self, epoch: int, val_loss: float) -> None:
        """Save the latest, periodic, best-validation and EMA checkpoints.

        `ema_ckpt.pt` and `best_validation_ckpt.pt` hold the EMA weights as the model;
        the others hold the current weights and the EMA, and are meant for resuming.
        """
        if val_loss <= self.best_val_loss:
            logger.info(
                f"New best validation loss {val_loss:.3f} (was {self.best_val_loss:.3f})"
            )
            self.best_val_loss = val_loss
            with self._ema_weights():
                self.save_checkpoint(epoch, self.ckpt_paths.best_validation)
        self.save_checkpoint(epoch, self.ckpt_paths.latest)
        if epoch % self.cfg.save_freq == 0:
            self.save_checkpoint(epoch, self.ckpt_paths.at_epoch(epoch))
        with self._ema_weights():
            self.save_checkpoint(epoch, self.ckpt_paths.ema, for_inference=True)

    def save_checkpoint(
        self, epoch: int, path: Path, for_inference: bool = False
    ) -> None:
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "ema": self._ema.get_state(include_ema_params=not for_inference),
            "epoch": epoch,
            "num_batches_seen": self.num_batches_seen,
            "best_val_loss": self.best_val_loss,
            "wandb_id": self.wandb_id,
            "wandb_name": self.wandb_name,
            "loss_fn_state": self.loss_fn.state_dict(),
            "dynamic_weights": (
                None
                if self.dynamic_weights is None
                else self.dynamic_weights.state_dict()
            ),
            "normalized_delta_target": unwrap(
                self.model
            ).normalized_delta_target.specification(),
        }
        # Write to a temporary file first so an interrupted job leaves no broken file
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            torch.save(checkpoint, tmp.name)
            os.replace(tmp.name, path)
        logger.info(f"Saved {path}")

    def load_checkpoint(self, checkpoint: dict) -> None:
        """Restore everything needed to continue a run. Called before DDP wrapping."""
        target = unwrap(self.model).normalized_delta_target
        target.check_specification(checkpoint["normalized_delta_target"])
        self.loss_fn.load_state_dict(checkpoint["loss_fn_state"])
        saved_weights = checkpoint.get("dynamic_weights")
        if (saved_weights is None) != (self.dynamic_weights is None):
            raise ValueError(
                f"The checkpoint and the config ({self.cfg.loss_weighting}) "
                "differ in the loss weighting"
            )
        if self.dynamic_weights is not None and saved_weights is not None:
            self.dynamic_weights.load_state_dict(saved_weights)
        load_model_state(self.model, checkpoint)
        self._ema = EMATracker.from_state(checkpoint["ema"], self.model)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.start_epoch = checkpoint["epoch"] + 1
        self.num_batches_seen = checkpoint["num_batches_seen"]
        self.best_val_loss = checkpoint["best_val_loss"]
        logger.info(f"Continuing at epoch {self.start_epoch}")

    def finish(self) -> None:
        if self.executor is not None:
            self.executor.shutdown()
        self.wandb_logger.finish()


def main() -> None:
    cfg = TrainConfig.from_yaml_and_cli()
    cfg.experiment.output_dir.mkdir(parents=True, exist_ok=True)
    handle_logging(cfg.debug, cfg.experiment.output_dir)
    handle_warnings()
    try:
        Trainer(cfg).run()
    except Exception:
        logger.exception("Training failed")
        raise


if __name__ == "__main__":
    main()
