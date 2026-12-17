import torch

_CHOSEN_DEVICE: torch.device | None = None


def set_device(device: torch.device) -> None:
    """Choose the device for this process. Called once by `backend.py`."""
    global _CHOSEN_DEVICE
    _CHOSEN_DEVICE = device


def get_device() -> torch.device:
    if _CHOSEN_DEVICE is not None:
        return _CHOSEN_DEVICE
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def using_gpu() -> bool:
    return get_device().type == "cuda"
