"""Train, resume and evaluate a tiny model on the CPU, and load the shipped configs."""

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from ocean_emulators.aggregator.inference import time_mean
from ocean_emulators.aggregator.plotting import plot_paneled_data
from ocean_emulators.aggregator.validate import map as mean_map
from ocean_emulators.aggregator.validate import snapshot
from ocean_emulators.config import EvalConfig, TrainConfig
from ocean_emulators.constants import PROGNOSTIC_VARS
from ocean_emulators.datasets import TrainData
from ocean_emulators.eval import Eval
from ocean_emulators.train import Trainer
from ocean_emulators.utils.multiton import MultitonScope

CONFIGS = Path(__file__).parents[1] / "configs"


def assert_same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            assert_same(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


@pytest.fixture
def no_plots(monkeypatch):
    """Skip the hundreds of maps per validation, which take most of the time."""
    for module in (mean_map, snapshot):
        monkeypatch.setattr(module, "plot_paneled_data", lambda *a, **k: None)
    monkeypatch.setattr(time_mean, "plot_imshow", lambda *a, **k: np.zeros((2, 2)))


def test_plot():
    field = np.arange(12.0).reshape(3, 4)
    image = plot_paneled_data([[field], [field]], diverging=False, caption="test")
    assert image.image.size == (6, 7)


def test_train_resume_evaluate(train_config, eval_config, no_plots):
    with MultitonScope():
        trainer = Trainer(train_config)
        trainer.run()
    folder = train_config.experiment.nets_dir
    assert {path.name for path in folder.iterdir()} == {
        "ckpt.pt", "ckpt_1.pt", "ckpt_2.pt", "ema_ckpt.pt", "best_validation_ckpt.pt"
    }  # fmt: skip

    # These two files hold the averaged weights, not the ordinary ones
    parameters = dict(trainer.model.named_parameters())
    for name in ("ema_ckpt.pt", "best_validation_ckpt.pt"):
        saved = torch.load(folder / name)["model"]
        for key, ordinary in parameters.items():
            averaged = trainer._ema._ema_params[key.replace(".", "")]
            assert torch.equal(saved[key], averaged)
        assert not torch.equal(saved[key], ordinary)

    # A restarted job continues after the last epoch with the same state
    train_config.epochs = 3
    with MultitonScope():
        resumed = Trainer(train_config)
        assert resumed.start_epoch == 3
        assert resumed.num_batches_seen == 8
        assert resumed.best_val_loss == trainer.best_val_loss
        assert_same(resumed.model.state_dict(), trainer.model.state_dict())
        assert_same(resumed.optimizer.state_dict(), trainer.optimizer.state_dict())
        assert_same(resumed._ema.get_state(True), trainer._ema.get_state(True))
        resumed.run()
        assert resumed.num_batches_seen == 12

    with MultitonScope():
        evaluation = Eval(eval_config)
        evaluation.run()
    n_states = 2 * len(evaluation.inference_dataset)
    predictions = xr.open_zarr(evaluation.output_dir / "predictions.zarr")
    assert set(predictions.data_vars) == set(PROGNOSTIC_VARS)
    assert predictions.sizes["time"] == n_states
    np.testing.assert_array_equal(
        predictions.time, evaluation.sliced_src.data.time[2 : 2 + n_states]
    )
    assert np.isfinite(predictions["thetao_0"]).all()


def test_overlapping_periods_are_rejected(train_config):
    train_config.val_time = train_config.train_time
    with pytest.raises(ValueError, match="overlaps"):
        Trainer(train_config)


def test_shipped_configs():
    train = TrainConfig.from_yaml_and_cli(
        [str(CONFIGS / "train.yaml"), "--experiment.name=other", "--batch_size=2"]
    )
    assert train.experiment.name == "other"
    assert train.batch_size == 2
    assert train.steps == 4
    assert str(train.train_time) == "1975-01-03 to 2013-10-05"
    EvalConfig.from_yaml_and_cli([str(CONFIGS / "eval.yaml")])


def test_train_with_noise_forcing(train_config, eval_config, no_plots):
    train_config.data.forcing = False
    train_config.epochs = 1
    with MultitonScope():
        trainer = Trainer(train_config)
        trainer.run()
        assert trainer.train_loader.dataset.epoch == 1
        assert trainer.val_loader.dataset.epoch == 0
        assert not trainer.train_loader.dataset.forcing
    assert (train_config.experiment.nets_dir / "ema_ckpt.pt").is_file()
    saved = TrainConfig.from_yaml_and_cli(
        [str(train_config.experiment.output_dir / "config.yaml")]
    )
    assert saved.data.forcing is False

    eval_config.data.forcing = False
    eval_config.ckpt_path = train_config.experiment.nets_dir / "ema_ckpt.pt"
    with MultitonScope():
        evaluation = Eval(eval_config)
        assert not evaluation.inference_dataset.forcing
        assert evaluation.inference_dataset.seed == eval_config.experiment.rand_seed
        evaluation.run()
    predictions = xr.open_zarr(evaluation.output_dir / "predictions.zarr")
    assert np.isfinite(predictions["thetao_0"]).all()


def test_train_and_eval_time_reversed(train_config, eval_config, no_plots):
    train_config.data.time_reversed = True
    train_config.epochs = 1
    with MultitonScope():
        trainer = Trainer(train_config)
        times = trainer.train_loader.dataset._prognostic_src.data.time.to_numpy()
        assert all(a > b for a, b in zip(times, times[1:]))
        forward = trainer.src.slice(train_config.train_time).data.time.to_numpy()
        assert list(times) == list(forward[::-1])
        trainer.run()
    saved = TrainConfig.from_yaml_and_cli(
        [str(train_config.experiment.output_dir / "config.yaml")]
    )
    assert saved.data.time_reversed is True

    eval_config.data.time_reversed = True
    eval_config.ckpt_path = train_config.experiment.nets_dir / "ema_ckpt.pt"
    with MultitonScope():
        evaluation = Eval(eval_config)
        evaluation.run()
    predictions = xr.open_zarr(evaluation.output_dir / "predictions.zarr")
    assert np.isfinite(predictions["thetao_0"]).all()
    # The forecast runs backward from the end of the inference period
    times = predictions.time.to_numpy()
    assert all(a > b for a, b in zip(times, times[1:]))
    assert str(times[0])[:10] < "2001-10-01"


def test_train_with_dynamic_weights(train_config, no_plots):
    train_config.loss_weighting = "dynamic"
    train_config.epochs = 1
    with MultitonScope():
        trainer = Trainer(train_config)
        # The weight update reuses the extra pass without changing what it does
        data = next(iter(trainer.train_loader))
        twin = copy.deepcopy(trainer.model)
        first_step = TrainData(data.label_mask)
        first_step.append(*data[0])
        with torch.no_grad():
            twin(first_step)
        trainer._update_batch_norm(data)
        assert_same(trainer.model.state_dict(), twin.state_dict())
        weights = trainer.dynamic_weights
        assert weights is not None
        assert not torch.equal(weights.scale, torch.ones(77))

        trainer.run()
        scale = weights.scale.clone()
    saved = torch.load(train_config.experiment.nets_dir / "ckpt.pt")
    assert torch.equal(saved["dynamic_weights"]["scale"], scale)

    train_config.epochs = 2
    with MultitonScope():
        resumed = Trainer(train_config)
        assert resumed.dynamic_weights is not None
        assert torch.equal(resumed.dynamic_weights.scale, scale)
        resumed.run()

    train_config.loss_weighting = "none"
    with MultitonScope(), pytest.raises(ValueError, match="loss weighting"):
        Trainer(train_config)
