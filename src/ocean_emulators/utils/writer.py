from pathlib import Path

import xarray as xr
from einops import rearrange

from ocean_emulators.constants import HIST, PROGNOSTIC_VARS
from ocean_emulators.utils.data import Normalize
from ocean_emulators.utils.output import ModelInferenceOutput


class ZarrWriter:
    """Appends predicted states in physical units to `predictions.zarr`."""

    def __init__(
        self,
        output_dir: Path,
        coords: dict[str, xr.DataArray],
        model_path: Path,
        time_chunk_size: int,
    ):
        self.path = output_dir / "predictions.zarr"
        if self.path.exists():
            raise FileExistsError(
                f"{self.path} already exists; choose another experiment name or delete it."
            )
        self.coords = coords
        self.model_path = model_path
        self.time_chunk_size = time_chunk_size

    def write(self, output: ModelInferenceOutput) -> None:
        states = rearrange(
            output.prediction, "n (hi c) h w -> (n hi) c h w", hi=HIST + 1
        )
        states = Normalize.get_instance().unnormalize_tensor_prognostic(
            states, fill_value=0.0
        )
        ds = xr.Dataset(
            data_vars={
                var: (["time", "lat", "lon"], states[:, i].cpu().numpy())
                for i, var in enumerate(PROGNOSTIC_VARS)
            },
            coords={**self.coords, "time": output.time},
            attrs={"model_path": str(self.model_path)},
        ).chunk({"time": self.time_chunk_size})
        if self.path.exists():
            ds.to_zarr(self.path, mode="a", append_dim="time")
        else:
            encoding = {var: {"compressor": None} for var in ds.data_vars}
            ds.to_zarr(self.path, mode="w", encoding=encoding)
