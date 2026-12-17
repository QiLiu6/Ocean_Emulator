import torch

from ocean_emulators.aggregator import metrics
from ocean_emulators.constants import CP_SW, RHO_0
from ocean_emulators.derived_variables import compute_ocean_heat_content
from ocean_emulators.utils.data import get_aggregator_dicts, spherical_area

AREA = torch.tensor([[1.0, 3.0], [2.0, 4.0]])


def test_weighted_metrics_ignore_land():
    target = torch.zeros(2, 2)
    gen = torch.tensor([[1.0, 2.0], [torch.nan, -1.0]])
    # Ocean cells have areas 1, 3, 4 and errors 1, 2, -1
    bias = metrics.area_weighted_mean_bias(target, gen, AREA)
    rmse = metrics.area_weighted_rmse(target, gen, AREA)
    torch.testing.assert_close(bias, torch.tensor(3 / 8))
    torch.testing.assert_close(rmse, torch.tensor(17 / 8).sqrt())


def test_gradient_magnitude_percent_diff():
    field = torch.arange(16.0).view(4, 4)
    diff = metrics.area_weighted_gradient_magnitude_percent_diff(
        field, 1.5 * field, torch.ones(4, 4)
    )
    torch.testing.assert_close(diff, torch.tensor(50.0))


def test_cell_areas_cover_the_sphere(src):
    total = spherical_area(src.data).sum()
    expected = torch.tensor(4 * torch.pi * 6371000.0**2, dtype=total.dtype)
    torch.testing.assert_close(total, expected)


def test_heat_content():
    temperature = torch.full((1, 3, 2, 2), 2.0)
    temperature[0, 2] = torch.nan  # below the sea floor
    temperature[0, :, 0, 0] = torch.nan  # land
    heat = compute_ocean_heat_content(temperature, torch.tensor([5.0, 10.0, 15.0]))
    assert heat[0, 0, 0].isnan()
    torch.testing.assert_close(heat[0, 1, 1], torch.tensor(RHO_0 * CP_SW * 2.0 * 15.0))


def test_states_by_variable(src):
    states = torch.randn(3, 154, *src.masks.boundary.shape)
    norm, physical = get_aggregator_dicts(
        states, src.masks.prognostic, long_rollout=True
    )
    ocean = src.masks.boundary
    assert norm["zos"].shape == (1, 6, *ocean.shape)
    assert norm["zos"][..., ~ocean].isnan().all()
    # Time 3 is the second state of the second model step; zos is the last channel
    torch.testing.assert_close(norm["zos"][0, 3][ocean], states[1, 153][ocean])
    expected = states[1, 153] * float(src.stds["zos"]) + float(src.means["zos"])
    torch.testing.assert_close(physical["zos"][0, 3][ocean], expected[ocean])
    assert "ocean_heat_content" in physical
