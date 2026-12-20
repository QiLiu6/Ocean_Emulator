import dataclasses
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
import torch
import xarray as xr
from einops import rearrange

if TYPE_CHECKING:
    from ocean_emulators.config import TimeConfig

from ocean_emulators.constants import (
    HIST,
    MASK_VARS,
    PROGNOSTIC_VARS,
    BatchTimeSeriesOutput,
    DictSingleChannelVar,
    Grid,
    GridMask,
    Input,
    Prognostic,
    PrognosticMask,
    SingleTimeSeriesOutput,
)
from ocean_emulators.derived_variables import add_derived_variables
from ocean_emulators.utils.multiton import Multiton

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Masks:
    """A collection of masks to expose the ocean and mask land."""

    prognostic: PrognosticMask
    boundary: GridMask

    def __post_init__(self):
        self.prognostic = self.prognostic.bool()
        self.boundary = self.boundary.bool()

    def prognostic_with_hist(self) -> PrognosticMask:
        """Mask for the 154 channels of two states."""
        return torch.concat([self.prognostic] * (HIST + 1), dim=0)


@dataclasses.dataclass
class DataSource:
    """OM4 states and forcing with their normalization statistics and ocean masks."""

    data: xr.Dataset
    means: xr.Dataset
    stds: xr.Dataset
    masks: Masks

    @classmethod
    def from_root(cls, root: Path, *, use_dask: bool) -> Self:
        """Open `OM4.zarr`, `OM4_means.zarr` and `OM4_stds.zarr` in `root`.

        Args:
            root: Data folder in the FOMO layout (see README).
            use_dask: Read through dask (evaluation) or directly (training workers).
        """
        chunks: dict[str, int] | None = {} if use_dask else None
        data, means, stds = (
            xr.open_dataset(root / name, engine="zarr", chunks=chunks)
            for name in ("OM4.zarr", "OM4_means.zarr", "OM4_stds.zarr")
        )
        return cls.from_datasets(data, means, stds)

    @classmethod
    def from_datasets(
        cls, data: xr.Dataset, means: xr.Dataset, stds: xr.Dataset
    ) -> Self:
        data = with_lat_lon_coords(data)
        data, means, stds = add_heat_flux_anomalies(data, means, stds)
        return cls(data, means, stds, extract_wet_mask(data))

    def filter(self, var_names: list[str]) -> Self:
        """Keep only the given variables, in the given order."""
        return dataclasses.replace(
            self,
            data=self.data[var_names],
            means=self.means[var_names],
            stds=self.stds[var_names],
        )

    def map_data(self, func: Callable[[xr.Dataset], xr.Dataset]) -> Self:
        """Apply a function to the data, not to the means and stds."""
        return dataclasses.replace(self, data=func(self.data.copy()))

    def slice(self, time: "TimeConfig") -> Self:
        """Slice the data source to only include the specified time slice."""
        data_time_min = self.data.time.min().item()
        data_time_max = self.data.time.max().item()
        if time.start.datetime > data_time_max or time.end.datetime < data_time_min:
            raise ValueError(
                f"Time slice {time} is entirely outside the range of the data "
                f"{data_time_min.strftime('%Y-%m-%d')} to "
                f"{data_time_max.strftime('%Y-%m-%d')}"
            )

        if time.start.datetime < data_time_min or time.end.datetime > data_time_max:
            logger.warning(
                f"Time slice {time} is partially outside the range of the data "
                f"{data_time_min.strftime('%Y-%m-%d')} to "
                f"{data_time_max.strftime('%Y-%m-%d')}"
            )

        return dataclasses.replace(self, data=self.data.sel(time=time.time_slice))

    def reversed_in_time(self) -> Self:
        """The same data with the time axis reversed (for a backward-in-time model)."""
        return dataclasses.replace(
            self, data=self.data.isel(time=slice(None, None, -1))
        )

    def normalize(self) -> xr.Dataset:
        """Normalized data with NaN (land) set to zero."""
        return ((self.data - self.means) / self.stds).fillna(0.0)


@dataclasses.dataclass
class OceanData:
    """A batch of raw states or forcing with what is needed to normalize and mask it.

    Attributes:
        data: Raw values (batch, time, variable, lat, lon).
        means: Mean of each variable.
        stds: Standard deviation of each variable.
        mask: True in the ocean, broadcastable to (variable, lat, lon).
    """

    data: torch.Tensor
    means: torch.Tensor
    stds: torch.Tensor
    mask: torch.Tensor

    @classmethod
    def from_data_source(
        cls, data: torch.Tensor, mask: torch.Tensor, src: DataSource
    ) -> Self:
        means, stds = (
            torch.from_numpy(ds.to_dataarray().to_numpy().flatten())
            for ds in (src.means, src.stds)
        )
        return cls(data, means, stds, mask)

    def with_time(self, time_range: slice) -> Self:
        return dataclasses.replace(self, data=self.data[:, time_range])

    def normalize_and_mask(self) -> torch.Tensor:
        """Normalized values in the dtype of the data, zero on land."""
        shape = (1, 1, -1, 1, 1)
        norm = (self.data - self.means.view(shape)) / self.stds.view(shape)
        norm = norm.nan_to_num(nan=0.0).to(self.data.dtype)
        return torch.where(self.mask, norm, 0.0)

    def to(self, device: torch.device) -> Self:
        return dataclasses.replace(
            self,
            **{
                field.name: getattr(self, field.name).to(device, non_blocking=True)
                for field in dataclasses.fields(self)
            },
        )


def extract_wet_mask(data: xr.Dataset) -> Masks:
    """Ocean masks per channel (by depth level) and at the surface (for the forcing)."""
    by_level = data[MASK_VARS].to_array().to_numpy()
    # "so_18" -> 18; "zos" -> 0
    levels = [int((var.split("_") + ["0"])[1]) for var in PROGNOSTIC_VARS]
    return Masks(torch.from_numpy(by_level[levels]), torch.from_numpy(by_level[0]))


def with_lat_lon_coords(data: xr.Dataset) -> xr.Dataset:
    """Use the names lat/lon instead of y/x for the 1-D coordinates."""
    if "lat" in data.dims:
        return data
    unused = ["lat", "lon", "lat_b", "lon_b", "dayofyear"]
    return data.drop_vars(unused, errors="ignore").rename({"x": "lon", "y": "lat"})


def add_heat_flux_anomalies(
    data: xr.Dataset, means: xr.Dataset, stds: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """Add `hfds_anomalies` = hfds minus its mean for each day of the year.

    The climatology uses the whole record, so `data` must not be sliced in time before.
    """
    data, means, stds = data.copy(), means.copy(), stds.copy()
    if "hfds_anomalies" not in data:
        logger.info("Computing hfds_anomalies")
        hfds = data["hfds"]
        climatology = hfds.groupby("time.dayofyear").mean("time").compute()
        day_of_year = hfds["time"].dt.dayofyear
        anomalies = (hfds - climatology.sel(dayofyear=day_of_year)).compute()
        data["hfds_anomalies"] = anomalies
        data = data.drop_vars("dayofyear")
        means["hfds_anomalies"] = data["hfds_anomalies"].mean().compute()
        stds["hfds_anomalies"] = data["hfds_anomalies"].std().compute()
    return data, means, stds


def spherical_area_weights(data: xr.Dataset) -> Grid:
    num_lon = data.lon.size
    lats = torch.from_numpy(data.lat.to_numpy())
    weights = torch.cos(torch.deg2rad(lats)).repeat(num_lon, 1).t()
    weights /= weights.sum()
    return weights


def spherical_area(data: xr.Dataset) -> Grid:
    """
    Compute real grid cell areas on a spherical Earth.

    Uses the spherical geometry formula:
    A = R² × Δλ × (sin(φ₂) - sin(φ₁))

    where:
    - R is Earth's radius (6371 km)
    - Δλ is the longitude spacing in radians
    - φ₁, φ₂ are the latitude bounds of the cell in radians

    Args:
        data: Dataset containing lat/lon coordinates

    Returns:
        Grid cell areas in m²
    """
    R = 6371000  # Earth radius in meters

    lats = data.lat.to_numpy()
    lons = data.lon.to_numpy()

    # Compute grid spacing (assuming uniform spacing)
    dlat = np.abs(np.diff(lats).mean())
    dlon = np.abs(np.diff(lons).mean())

    # Convert to radians
    dlat_rad = np.deg2rad(dlat)
    dlon_rad = np.deg2rad(dlon)
    lats_rad = np.deg2rad(lats)

    # Compute cell areas: A = R² × dlon × (sin(lat + dlat/2) - sin(lat - dlat/2))
    areas = np.zeros((len(lats), len(lons)))
    for i, lat_rad in enumerate(lats_rad):
        lat_north = lat_rad + dlat_rad / 2
        lat_south = lat_rad - dlat_rad / 2
        area = R**2 * dlon_rad * (np.sin(lat_north) - np.sin(lat_south))
        areas[i, :] = area

    return torch.from_numpy(areas)


def get_inference_steps(data_source: DataSource) -> int:
    """Number of states in the time range, rounded down to whole model steps."""
    n_times = data_source.data.time.size
    return n_times - n_times % (HIST + 1)


def convert_tensor_out_to_dict(tensor_out: torch.Tensor) -> DictSingleChannelVar:
    """Split (sample, time, variable, lat, lon) by variable; add the heat content."""
    assert tensor_out.ndim == 5
    assert tensor_out.shape[2] == len(PROGNOSTIC_VARS)
    out_dict = {var: tensor_out[:, :, i] for i, var in enumerate(PROGNOSTIC_VARS)}
    out_dict.update(add_derived_variables(tensor_out))
    return out_dict


def get_aggregator_dicts(
    data: Prognostic | Input, wet: torch.Tensor, long_rollout: bool
) -> tuple[DictSingleChannelVar, DictSingleChannelVar]:
    """Split model states by variable, in normalized and in physical units.

    Args:
        data: Normalized states (n, 154, lat, lon); further channels are ignored.
        wet: Ocean mask of one state; land becomes NaN.
        long_rollout: True if n counts successive steps of one rollout, False if it
            counts independent samples.

    Returns:
        Two dictionaries with entries (sample, time, lat, lon).
    """
    data = data[:, : (HIST + 1) * len(PROGNOSTIC_VARS)]
    states: SingleTimeSeriesOutput | BatchTimeSeriesOutput
    if long_rollout:
        states = rearrange(data, "n (hi c) h w -> 1 (n hi) c h w", hi=HIST + 1)
    else:
        states = rearrange(data, "n (hi c) h w -> n hi c h w", hi=HIST + 1)
    normalized = torch.where(wet, states, float("nan"))
    physical = Normalize.get_instance().unnormalize_tensor_prognostic(states)
    return convert_tensor_out_to_dict(normalized), convert_tensor_out_to_dict(physical)


class Normalize(Multiton):
    """Converts normalized states back to physical units."""

    def _initialize(self, src: DataSource) -> None:
        prognostic = src.filter(PROGNOSTIC_VARS)
        self.wet_mask = src.masks.prognostic
        self._prognostic_mean_np = prognostic.means.to_array().to_numpy().reshape(-1)
        self._prognostic_std_np = prognostic.stds.to_array().to_numpy().reshape(-1)

    def unnormalize_tensor_prognostic(
        self, data: torch.Tensor, fill_value: float = float("nan")
    ) -> torch.Tensor:
        """Unnormalize (..., variable, lat, lon) and set land to `fill_value`."""
        mean, std = (
            torch.from_numpy(stat).to(data.device).view(-1, 1, 1)
            for stat in (self._prognostic_mean_np, self._prognostic_std_np)
        )
        unnorm = data * std + mean
        unnorm = torch.where(self.wet_mask.to(data.device), unnorm, fill_value)
        return unnorm.to(data.dtype)
