import pytest
import torch

from ocean_emulators.config import ModelConfig
from ocean_emulators.datasets import TrainDataset, collate_raw_train_data
from ocean_emulators.models.normalized_delta import NormalizedDeltaTarget
from ocean_emulators.utils.data import Normalize
from ocean_emulators.utils.loss import NormalizedDeltaLoss
from tests.conftest import N_LAT, N_LON, TINY_MODEL


@pytest.fixture
def wet(src):
    return src.masks.prognostic_with_hist()


@pytest.fixture
def model(wet):
    return ModelConfig.model_validate(TINY_MODEL).build(wet).eval()


def test_released_architecture(wet):
    model = ModelConfig().build(wet)
    assert sum(p.numel() for p in model.parameters()) == 84_066_474


def test_output_is_zero_on_land(model, wet):
    out = model.forward_once(torch.randn(2, 162, N_LAT, N_LON))
    assert out.shape == (2, 154, N_LAT, N_LON)
    assert (out[:, ~wet] == 0).all()
    assert (out[:, wet] != 0).any()


def test_network_is_periodic_in_longitude(model):
    """Shifting the input in longitude shifts the output (by a multiple of the pooling)."""
    x = torch.randn(1, 162, N_LAT, N_LON)
    shifted = model.forward_once(x.roll(16, dims=-1))
    torch.testing.assert_close(
        shifted, model.forward_once(x).roll(16, dims=-1), atol=1e-4, rtol=1e-4
    )


def test_activation_checkpointing_changes_nothing(wet, model):
    config = ModelConfig.model_validate(
        {**TINY_MODEL, "activation_checkpointing": True}
    )
    other = config.build(wet).eval()
    other.load_state_dict(model.state_dict())
    x = torch.randn(1, 162, N_LAT, N_LON)
    grads = []
    for m in (model, other):
        m.forward_once(x).square().mean().backward()
        grads.append([p.grad for p in m.parameters()])
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b)


def test_wrong_normalization_is_rejected(wet):
    Normalize.get_instance()._prognostic_std_np[0] *= 1.001
    with pytest.raises(ValueError, match="standard deviations"):
        ModelConfig.model_validate(TINY_MODEL).build(wet)


def test_decoding_the_targets_gives_the_labels(wet):
    target = NormalizedDeltaTarget()
    x = torch.where(wet.repeat(2, 1, 1)[:162], torch.randn(1, 162, N_LAT, N_LON), 0.0)
    label = torch.where(wet, torch.randn(1, 154, N_LAT, N_LON), 0.0)
    # The second target depends on the first head, so fill the heads one by one
    heads = torch.zeros_like(label)
    for _ in range(2):
        heads = target.normalized_targets(x, heads, label, wet)
    torch.testing.assert_close(
        target.decode(x, heads, wet), label, atol=1e-4, rtol=1e-4
    )


def test_second_target_depends_on_the_first_head(wet):
    """The target of the second head is measured from the *predicted* first state."""
    target = NormalizedDeltaTarget()
    heads = torch.zeros(1, 154, N_LAT, N_LON, requires_grad=True)
    x, label = torch.randn(1, 162, N_LAT, N_LON), torch.randn(1, 154, N_LAT, N_LON)
    target.normalized_targets(x, heads, label, wet)[:, 77:].sum().backward()
    ocean = wet[:77]
    assert heads.grad is not None
    torch.testing.assert_close(
        heads.grad[0, :77][ocean], torch.full((int(ocean.sum()),), -1.0)
    )
    assert (heads.grad[0, 77:] == 0).all()


def test_checkpoint_with_other_scales_is_rejected():
    target = NormalizedDeltaTarget()
    state = {k: v.clone() for k, v in target.state_dict().items()}
    target.load_state_dict(state)
    state["physical_increment_std"][3] *= 2
    with pytest.raises(RuntimeError, match="scale mismatch"):
        target.load_state_dict(state)


def test_loss_is_masked_mse_per_channel(wet):
    loss_fn = NormalizedDeltaLoss("sha")
    pred, target = torch.randn(2, 3, 154, N_LAT, N_LON)
    expected = ((pred - target) * wet).square().mean(dim=(0, 2, 3))
    torch.testing.assert_close(loss_fn(pred, target, wet), expected)
    pred[0, 0, -1, 0] = torch.nan
    with pytest.raises(ValueError, match="not finite"):
        loss_fn(pred, target, wet)
    with pytest.raises(ValueError, match="different loss"):
        loss_fn.load_state_dict({**loss_fn.state_dict(), "statistics_sha256": "x"})


def test_training_rollout_feeds_back_predictions(src, model):
    """The second step starts from the predicted states, with the true forcing."""
    dataset = TrainDataset(src, steps=2)
    batch = dataset.to_train_data(
        collate_raw_train_data([dataset[0]]), torch.device("cpu")
    )
    first, second = model(batch)
    x = torch.cat((first, batch.get_input(1)[:, 154:]), dim=1)
    expected = model.decode_prediction(x, model.forward_once(x))
    torch.testing.assert_close(second, expected)
