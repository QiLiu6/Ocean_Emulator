import numpy as np
import pytest
import torch

from ocean_emulators.constants import BOUNDARY_VARS, PROGNOSTIC_VARS
from ocean_emulators.datasets import (
    InferenceDataset,
    TrainDataset,
    collate_raw_train_data,
)
from ocean_emulators.utils.data import DataSource
from tests.conftest import N_TIMES

CPU = torch.device("cpu")


def expected_states(src, names, times):
    """Normalized variables at the given times as (channel, lat, lon), time-major."""
    channels = []
    for t in times:
        for var in names:
            x = src.data[var].isel(time=t).to_numpy().astype(np.float64)
            x = (x - float(src.means[var])) / float(src.stds[var])
            channels.append(np.nan_to_num(x, nan=0.0))
    return torch.from_numpy(np.stack(channels)).float()


def test_train_sample_layout(src):
    dataset = TrainDataset(src, steps=3)
    assert len(dataset) == N_TIMES - 3 * 2 - 1
    batch = dataset.to_train_data(
        collate_raw_train_data([dataset[0], dataset[len(dataset) - 1]]), CPU
    )
    assert len(batch) == 3
    for sample, start in enumerate((0, len(dataset) - 1)):
        for step in range(3):
            t = start + 2 * step
            x, y = batch[step]
            states = expected_states(src, PROGNOSTIC_VARS, [t, t + 1])
            forcing = expected_states(src, BOUNDARY_VARS, [t, t + 1])
            label = expected_states(src, PROGNOSTIC_VARS, [t + 2, t + 3])
            torch.testing.assert_close(x[sample], torch.cat((states, forcing)))
            torch.testing.assert_close(y[sample], label)


def test_index_out_of_range(src):
    dataset = TrainDataset(src, steps=1)
    with pytest.raises(IndexError):
        dataset[len(dataset)]
    inference = InferenceDataset(src)
    with pytest.raises(IndexError):
        inference[len(inference)]


def test_inference_and_training_data_agree(src, data_root):
    inference = InferenceDataset(DataSource.from_root(data_root, use_dask=True))
    train = TrainDataset(src, steps=1)
    assert len(inference) == (N_TIMES - 2) // 2
    for step in (0, 5, len(inference) - 1):
        x, y = inference[step]
        batch = train.to_train_data(collate_raw_train_data([train[2 * step]]), CPU)
        torch.testing.assert_close(x, batch.get_input(0), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(y, batch.get_label(0), atol=2e-6, rtol=1e-5)


def test_inference_slices(src):
    dataset = InferenceDataset(src)
    torch.testing.assert_close(
        dataset.boundary(slice(2, 5)),
        torch.cat([dataset.boundary(k) for k in (2, 3, 4)]),
    )
    times = dataset.get_target_time(start_step=1, num_steps=2)
    np.testing.assert_array_equal(times, src.data.time[4:8])


def test_merge_replaces_only_the_states(src):
    dataset = TrainDataset(src, steps=2)
    batch = dataset.to_train_data(collate_raw_train_data([dataset[0]]), CPU)
    states = torch.randn_like(batch.get_label(0))
    merged = batch.merge_prognostic_and_boundary(states, step=1)
    assert torch.equal(merged[:, :154], states)
    assert torch.equal(merged[:, 154:], batch.get_input(1)[:, 154:])


def test_heat_flux_anomalies(src):
    """The anomalies average to zero for every day of the year."""
    ocean = src.masks.boundary.numpy()
    anomalies = src.data["hfds_anomalies"]
    by_day = anomalies.groupby("time.dayofyear").mean("time").to_numpy()
    np.testing.assert_allclose(by_day[:, ocean], 0.0, atol=1e-5)
    assert np.isnan(by_day[:, ~ocean]).all()
    # Days that occur in both years keep half of their difference
    hfds = src.data["hfds"].to_numpy()
    expected = (hfds[0] - hfds[73]) / 2
    np.testing.assert_allclose(anomalies[0].to_numpy(), expected, atol=1e-5)
