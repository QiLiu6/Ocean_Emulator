"""A small synthetic data set in the FOMO layout, and configs for a tiny model."""

import json

import cftime
import numpy as np
import pytest
import torch
import xarray as xr

from ocean_emulators.config import EvalConfig, TrainConfig
from ocean_emulators.constants import MASK_VARS, N_LEVELS, PROGNOSTIC_VARS, TensorMap
from ocean_emulators.models.normalized_delta import STATISTICS_PATH
from ocean_emulators.utils.data import DataSource, Normalize
from ocean_emulators.utils.device import set_device
from ocean_emulators.utils.multiton import MultitonScope

# More than one year, so that some days of the year occur twice
N_LAT, N_LON, N_TIMES = 24, 48, 90
RAW_FORCING = ["tauuo", "tauvo", "hfds"]
TINY_MODEL = {
    "ch_width": [4, 6, 8, 10],
    "dilation": [1, 2, 2, 2],
    "activation_checkpointing": False,
}


@pytest.fixture(autouse=True)
def isolated_globals():
    """Give each test its own global objects, and use the CPU."""
    set_device(torch.device("cpu"))
    torch.manual_seed(0)
    with MultitonScope():
        yield


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    """OM4.zarr, OM4_means.zarr and OM4_stds.zarr with random values, NaN on land."""
    rng = np.random.default_rng(0)
    start = cftime.DatetimeJulian(2001, 1, 3, 12)
    time = xr.date_range(start, periods=N_TIMES, freq="5D", use_cftime=True)
    coords = {
        "time": time,
        "y": -90 + (np.arange(N_LAT) + 0.5) * 180 / N_LAT,
        "x": (np.arange(N_LON) + 0.5) * 360 / N_LON,
    }
    # Land in the first rows, growing with depth
    masks = np.ones((N_LEVELS, N_LAT, N_LON), dtype=bool)
    for level in range(N_LEVELS):
        masks[level, : 1 + level // 4] = False

    # The model requires the standard deviations it was defined with
    std = json.loads(STATISTICS_PATH.read_text())["input_state_std"]
    stds = dict(zip(PROGNOSTIC_VARS, std, strict=True)) | dict.fromkeys(
        RAW_FORCING, 2.0
    )
    means = {var: float(i % 5) for i, var in enumerate(stds)}

    data = {}
    for var in stds:
        level = int((var.split("_") + ["0"])[1])
        noise = rng.standard_normal((N_TIMES, N_LAT, N_LON)) * stds[var] + means[var]
        field = np.where(masks[level], noise, np.nan).astype(np.float32)
        data[var] = (["time", "y", "x"], field)
    for name, mask in zip(MASK_VARS, masks, strict=True):
        data[name] = (["y", "x"], mask)

    root = tmp_path_factory.mktemp("data")
    xr.Dataset(data, coords).to_zarr(root / "OM4.zarr")
    xr.Dataset(means).to_zarr(root / "OM4_means.zarr")
    xr.Dataset(stds).to_zarr(root / "OM4_stds.zarr")
    return root


@pytest.fixture
def src(data_root):
    """The data source, with the global objects that the model needs."""
    src = DataSource.from_root(data_root, use_dask=False)
    TensorMap.init_instance()
    Normalize.init_instance(src)
    return src


@pytest.fixture
def train_config(data_root, tmp_path):
    return TrainConfig.model_validate(
        {
            "experiment": {"name": "train", "base_output_dir": tmp_path},
            "data": {"data_root": data_root, "num_workers": 0},
            "model": TINY_MODEL,
            "train_time": {"start": "2001-01-03", "end": "2001-04-30"},
            "val_time": {"start": "2001-05-01", "end": "2001-06-15"},
            "steps": 2,
            "epochs": 2,
            "batch_size": 2,
            "save_freq": 1,
            "backend": "cpu",
            "debug": True,
        }
    )


@pytest.fixture
def eval_config(data_root, tmp_path):
    return EvalConfig.model_validate(
        {
            "experiment": {"name": "eval", "base_output_dir": tmp_path},
            "data": {"data_root": data_root},
            "model": TINY_MODEL,
            "ckpt_path": tmp_path / "train/saved_nets/ema_ckpt.pt",
            "inference_time": {"start": "2001-05-01", "end": "2001-10-01"},
            "num_model_steps_forward": 4,
            "backend": "cpu",
        }
    )
