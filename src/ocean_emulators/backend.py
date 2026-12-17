import logging
import os

import torch

from ocean_emulators.utils.device import set_device
from ocean_emulators.utils.distributed import (
    DistributedConfig,
    init_distributed_mode,
    started_by_torchrun,
)

logger = logging.getLogger(__name__)


def init_eval_backend(backend: str) -> torch.device:
    """Choose the device: "cpu", "cuda", or "auto" (GPU if there is one)."""
    available = torch.cuda.is_available()
    if backend == "cuda" and not available:
        raise RuntimeError(
            f"CUDA is not available: torch={torch.__version__}, "
            f"device_count={torch.cuda.device_count()}, "
            f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')!r}"
        )
    if backend == "auto":
        backend = "cuda" if available else "cpu"
    logger.info(f"Using {backend}")
    device = torch.device(backend)
    # Set globally so that the device does not have to be passed around.
    set_device(device)
    return device


def init_train_backend(backend: str) -> tuple[torch.device, DistributedConfig | None]:
    """Choose the device and join the other processes.

    "nccl" requires multi-GPU training; "auto" uses it if started by torchrun.
    """
    device = init_eval_backend("cuda" if backend == "nccl" else backend)
    multi_gpu = backend == "nccl" or (
        backend == "auto" and device.type == "cuda" and started_by_torchrun()
    )
    return device, init_distributed_mode() if multi_gpu else None
