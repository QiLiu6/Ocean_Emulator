import dataclasses
import logging
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class DistributedConfig:
    """This process's place in a multi-GPU run."""

    rank: int
    gpu: int
    world_size: int


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA
    random.seed(seed)
    cudnn.benchmark = True  # faster, but runs are not bit-for-bit reproducible


def suppress_logging() -> None:
    """Only log warnings and errors (for processes other than the main one)."""
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    for handler in root.handlers:
        handler.setLevel(logging.WARNING)


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    return not is_distributed() or dist.get_rank() == 0


def unwrap(model: torch.nn.Module):
    """The model itself, without the DDP wrapper."""
    return model.module if isinstance(model, DistributedDataParallel) else model


def started_by_torchrun() -> bool:
    return "RANK" in os.environ


def init_distributed_mode() -> DistributedConfig:
    """Join the process group; the process must be started by `torchrun`."""
    if not started_by_torchrun():
        raise RuntimeError("Multi-GPU training must be started with torchrun")
    cfg = DistributedConfig(
        rank=int(os.environ["RANK"]),
        gpu=int(os.environ["LOCAL_RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
    )
    torch.cuda.set_device(cfg.gpu)
    dist.init_process_group(backend="nccl", init_method="env://", device_id=cfg.gpu)
    logger.info(f"Distributed: {cfg}")
    dist.barrier()
    if cfg.rank != 0:
        suppress_logging()
    return cfg


def all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum over processes, in place."""
    if get_world_size() > 1:
        dist.all_reduce(x)
    return x


def all_reduce_mean(x: torch.Tensor) -> torch.Tensor:
    """Mean over processes, in place."""
    if get_world_size() > 1:
        dist.all_reduce(x)
        x /= get_world_size()
    return x
