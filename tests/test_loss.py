import numpy as np
import pytest
import torch

from ocean_emulators.constants import PROGNOSTIC_VARS
from ocean_emulators.datasets import TrainData
from ocean_emulators.stepper import train_batch
from ocean_emulators.utils.loss import DynamicChannelWeights, NormalizedDeltaLoss

N = len(PROGNOSTIC_VARS)
CPU = torch.device("cpu")


def by_hand(scale, loss, limit, window=25):
    """The original DynamicLoss update with time-major grouping, in NumPy."""
    loss = np.where(loss == 0, 1e-8, loss)
    target = (1 / loss).reshape(2, N).mean(0)
    target = np.clip(target, target.min(), limit * target.min())
    return (scale * (window - 1) + target) / window


def test_update_matches_hand_calculation():
    rng = np.random.default_rng(0)
    weights = DynamicChannelWeights(limit=20.0, device=CPU)
    expected = np.ones(N)
    for _ in range(3):
        loss = rng.uniform(0.01, 2.0, 2 * N)
        loss[5] = 0.0  # a channel with no error
        weights.update(torch.from_numpy(loss).float())
        expected = by_hand(expected, loss.astype(np.float32), 20.0)
        np.testing.assert_allclose(weights.scale.numpy(), expected, rtol=1e-5)


def test_weights_are_clamped_and_shared_by_both_states():
    weights = DynamicChannelWeights(limit=20.0, device=CPU)
    loss = torch.linspace(1e-4, 10.0, 2 * N)
    for _ in range(2000):
        weights.update(loss)
    scale = weights.scale
    assert scale.max() / scale.min() == pytest.approx(20.0, rel=1e-3)
    full = weights.weights()
    assert full.shape == (2 * N,)
    torch.testing.assert_close(full[:N], scale)
    torch.testing.assert_close(full[N:], scale)


def test_limit_is_checked():
    with pytest.raises(ValueError):
        DynamicChannelWeights(limit=0.5, device=CPU)
    state = DynamicChannelWeights(limit=20.0, device=CPU).state_dict()
    with pytest.raises(ValueError, match="limit"):
        DynamicChannelWeights(limit=10.0, device=CPU).load_state_dict(state)


def test_train_batch_weights_only_the_optimized_loss():
    per_channel = torch.rand(2 * N)
    weights = torch.rand(2 * N)

    class FixedLoss(torch.nn.Module):
        def forward(self, batch, loss_fn):
            return per_channel

    model = FixedLoss()
    batch = TrainData(torch.ones(2 * N, 1, 1, dtype=torch.bool))
    loss_fn = NormalizedDeltaLoss("unused")
    plain = train_batch(model, batch, loss_fn)
    weighted = train_batch(model, batch, loss_fn, weights)
    torch.testing.assert_close(plain.loss, per_channel.mean())
    torch.testing.assert_close(weighted.loss, (weights * per_channel).mean())
    assert weighted.loss_per_channel is per_channel
