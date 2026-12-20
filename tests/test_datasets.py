import numpy as np
import pytest
import torch

from ocean_emulators.constants import BOUNDARY_VARS, PROGNOSTIC_VARS
from ocean_emulators.datasets import (
    InferenceDataset,
    TrainDataset,
    collate_raw_train_data,
    noise_forcing,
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


def noise_batch(dataset, indices):
    raw = collate_raw_train_data([dataset[i] for i in indices])
    return dataset.to_train_data(raw, CPU)


def test_noise_forcing(src):
    """forcing=False: same states and labels, forcing is N(0, 1) on wet cells, 0 on land."""
    indices = list(range(0, 40, 2))
    real = noise_batch(TrainDataset(src, steps=2), indices)
    noisy_dataset = TrainDataset(src, steps=2, forcing=False, seed=3)
    noisy = noise_batch(noisy_dataset, indices)
    n_state = len(PROGNOSTIC_VARS) * 2
    wet = src.masks.boundary.expand(len(indices), 2 * len(BOUNDARY_VARS), -1, -1)
    for step in range(2):
        (x_real, y_real), (x_noisy, y_noisy) = real[step], noisy[step]
        torch.testing.assert_close(x_noisy[:, :n_state], x_real[:, :n_state])
        torch.testing.assert_close(y_noisy, y_real)
        forcing = x_noisy[:, n_state:]
        assert torch.all(forcing[~wet] == 0)
        values = forcing[wet].double()
        assert abs(values.mean().item()) < 0.01
        assert abs(values.std().item() - 1) < 0.01
        # The normalized forcing is exactly the drawn noise, up to float32 rounding
        for sample, idx in enumerate(indices):
            rng = np.random.default_rng((3, 0, idx, step))
            z = rng.standard_normal(noisy_dataset._noise_shape)[:2]
            z = torch.from_numpy(z.reshape(-1, *z.shape[2:])).float()
            expected = torch.where(wet[sample], z, 0.0)
            torch.testing.assert_close(forcing[sample], expected, atol=1e-5, rtol=0)


def test_noise_forcing_depends_on_epoch_only(src):
    dataset = TrainDataset(src, steps=1, forcing=False, seed=3)
    first = noise_batch(dataset, [4]).get_input(0)
    torch.testing.assert_close(noise_batch(dataset, [4]).get_input(0), first)
    other = TrainDataset(src, steps=1, forcing=False, seed=3)
    torch.testing.assert_close(noise_batch(other, [4]).get_input(0), first)
    dataset.set_epoch(1)
    assert not torch.equal(noise_batch(dataset, [4]).get_input(0), first)


def test_inference_noise_forcing(src):
    """forcing=False: same states and targets, forcing is N(0, 1) on wet cells, 0 on land."""
    real = InferenceDataset(src)
    noisy = InferenceDataset(src, forcing=False, seed=3)
    n_state = len(PROGNOSTIC_VARS) * 2
    torch.testing.assert_close(noisy.initial_prognostic, real.initial_prognostic)
    torch.testing.assert_close(
        noisy.inference_target(slice(None)), real.inference_target(slice(None))
    )
    forcing = noisy.boundary(slice(None))
    assert forcing.shape == real.boundary(slice(None)).shape
    wet = src.masks.boundary.expand_as(forcing)
    assert torch.all(forcing[~wet] == 0)
    values = forcing[wet].double()
    assert abs(values.mean().item()) < 0.01
    assert abs(values.std().item() - 1) < 0.01
    for step in range(len(noisy)):
        drawn = np.random.default_rng((3, step)).standard_normal(
            (2, len(BOUNDARY_VARS), *forcing.shape[2:])
        )
        z = torch.from_numpy(drawn.reshape(-1, *drawn.shape[2:])).float()
        torch.testing.assert_close(forcing[step], torch.where(wet[step], z, 0.0))
        x, _ = noisy[step]
        torch.testing.assert_close(x[0, n_state:], forcing[step])
        torch.testing.assert_close(x[0, :n_state], real[step][0][0, :n_state])


def test_inference_noise_forcing_by_step_and_seed(src):
    noisy = InferenceDataset(src, forcing=False, seed=3)
    whole = noisy.boundary(slice(None))
    one_by_one = torch.cat([noisy.boundary(k) for k in range(len(noisy))])
    torch.testing.assert_close(one_by_one, whole)
    torch.testing.assert_close(noisy.boundary(slice(2, 5)), whole[2:5])
    torch.testing.assert_close(
        InferenceDataset(src, forcing=False, seed=3).boundary(slice(None)), whole
    )
    assert not torch.equal(
        InferenceDataset(src, forcing=False, seed=4).boundary(slice(None)), whole
    )
    assert not torch.equal(whole[0], whole[1])


def test_noise_forcing_any_step(src):
    """The long rollout draws noise past the data window; it continues the dataset's noise."""
    noisy = InferenceDataset(src, forcing=False, seed=3)
    n = len(noisy)
    wet = src.masks.boundary
    torch.testing.assert_close(
        noise_forcing(3, range(n), wet), noisy.boundary(slice(None)), rtol=0, atol=0
    )
    later = noise_forcing(3, [n, n + 1000], wet)
    assert later.shape == (2, *noisy.boundary(0).shape[1:])
    torch.testing.assert_close(noise_forcing(3, [n + 1000], wet)[0], later[1])
    assert not torch.equal(later[0], later[1])


def test_time_reversed_train_samples(src):
    """Reversed data: sample i, step k = the forward states flipped, forcing at the inputs."""
    dataset = TrainDataset(src.reversed_in_time(), steps=3)
    assert len(dataset) == N_TIMES - 3 * 2 - 1
    last = N_TIMES - 1
    starts = (0, 7, len(dataset) - 1)
    batch = dataset.to_train_data(
        collate_raw_train_data([dataset[i] for i in starts]), CPU
    )
    for sample, start in enumerate(starts):
        for step in range(3):
            t = last - (start + 2 * step)  # forward index of the first input
            x, y = batch[step]
            states = expected_states(src, PROGNOSTIC_VARS, [t, t - 1])
            forcing = expected_states(src, BOUNDARY_VARS, [t, t - 1])
            label = expected_states(src, PROGNOSTIC_VARS, [t - 2, t - 3])
            torch.testing.assert_close(x[sample], torch.cat((states, forcing)))
            torch.testing.assert_close(y[sample], label)


def test_time_reversed_inference(src):
    forward, backward = InferenceDataset(src), InferenceDataset(src.reversed_in_time())
    assert len(backward) == len(forward)
    n = src.data.time.size
    torch.testing.assert_close(
        backward.initial_prognostic,
        expected_states(src, PROGNOSTIC_VARS, [n - 1, n - 2])[None],
    )
    times = backward.get_target_time(start_step=0, num_steps=2)
    np.testing.assert_array_equal(times, src.data.time[::-1][2:6])
