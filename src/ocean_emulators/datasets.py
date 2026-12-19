import logging
import time
from collections.abc import Sequence
from concurrent.futures import wait
from concurrent.futures.thread import ThreadPoolExecutor

import numpy as np
import torch
import xarray as xr
from einops import rearrange
from torch.utils.data import DataLoader, Dataset

from ocean_emulators.constants import (
    BOUNDARY_VARS,
    HIST,
    PROGNOSTIC_VARS,
    Example,
    Input,
    Prognostic,
    PrognosticMask,
)
from ocean_emulators.utils.data import DataSource, OceanData
from ocean_emulators.utils.device import using_gpu
from ocean_emulators.utils.logging import elapsed

logger = logging.getLogger(__name__)

N_INPUT_TIMES = HIST + 1  # states in the input, and also in the output, of one step


def _flatten_time(x: torch.Tensor) -> torch.Tensor:
    """Make time-major channels: all variables of the first state, then the second."""
    return rearrange(x, "batch time var lat lon -> batch (time var) lat lon")


def noise_forcing(
    seed: int, steps: Sequence[int], wet_surface: torch.Tensor
) -> torch.Tensor:
    """Noise in place of the normalized forcing of the given model steps.

    Step k gets z ~ N(0, 1) from `default_rng((seed, k))`, zero on land, as
    (step, time * variable, lat, lon). The values depend only on (seed, k).
    """
    shape = (N_INPUT_TIMES, len(BOUNDARY_VARS), *wet_surface.shape[-2:])
    z = np.stack(
        [np.random.default_rng((seed, k)).standard_normal(shape) for k in steps]
    )
    values = torch.from_numpy(z.astype(np.float32))
    return _flatten_time(torch.where(wet_surface, values, 0.0))


class InferenceDataset(Dataset):
    """Initial condition, forcing and OM4 truth for a rollout.

    Item k holds the input and target of model step k. Successive items do not overlap:
        0 -> states [0, 1], [2, 3];  1 -> [2, 3], [4, 5];  2 -> [4, 5], [6, 7]; ...

    With `forcing=False` the forcing is not read: the normalized forcing of model step k
    is noise z ~ N(0, 1) drawn from `default_rng((seed, k))` (`noise_forcing`), with zero on land. It is new
    in every step and the same however the steps are requested (one by one or in slices).
    """

    @elapsed
    def __init__(self, src: DataSource, *, forcing: bool = True, seed: int = 0):
        super().__init__()
        self.forcing = forcing
        self.seed = seed
        self._prognostic_src = src.filter(PROGNOSTIC_VARS)
        self._boundary_src = src.filter(BOUNDARY_VARS)
        self._times = src.data.time

        n_times = src.data.time.size
        self.size = (n_times - N_INPUT_TIMES) // N_INPUT_TIMES
        if self.size < 1:
            raise ValueError(f"{n_times} states are not enough for one model step")
        logger.info(
            f"Rollout uses input from {self._times.values[0]} "
            f"and starts predicting at {self._times.values[N_INPUT_TIMES]}"
        )

        self.wet = src.masks.prognostic
        self.wet_surface = src.masks.boundary
        if using_gpu():
            self.wet = self.wet.pin_memory()
            self.wet_surface = self.wet_surface.pin_memory()

    def __len__(self) -> int:
        return self.size

    def _time_index(self, steps: int | slice, *, target: bool) -> xr.Variable:
        """Time indices (step, time) of the inputs or targets of the given steps."""
        if isinstance(steps, int):
            if not 0 <= steps < self.size:
                raise IndexError(f"Step {steps} out of range with size {self.size}")
            steps = slice(steps, steps + 1)
        first = N_INPUT_TIMES * np.arange(self.size)[steps, None]
        offset = N_INPUT_TIMES if target else 0
        return xr.Variable(
            ["step", "time"], first + offset + np.arange(N_INPUT_TIMES)[None]
        )

    @staticmethod
    def _load(src: DataSource, index: xr.Variable, wet: torch.Tensor) -> torch.Tensor:
        """Read, normalize and mask (land = 0) the states at the given times."""
        data = src.map_data(lambda ds: ds.isel(time=index)).normalize()
        array = data.to_array().transpose("step", "time", "variable", "lat", "lon")
        values = torch.from_numpy(array.to_numpy()).float()
        return _flatten_time(torch.where(wet, values, 0.0))

    @property
    def initial_prognostic(self) -> torch.Tensor:
        index = self._time_index(0, target=False)
        return self._load(self._prognostic_src, index, self.wet)

    def boundary(self, steps: int | slice) -> torch.Tensor:
        """Normalized forcing at the input times of the given steps."""
        index = self._time_index(steps, target=False)
        if not self.forcing:
            return self._noise_forcing(index.shape[0], steps)
        return self._load(self._boundary_src, index, self.wet_surface)

    def _noise_forcing(self, n_steps: int, steps: int | slice) -> torch.Tensor:
        """Noise in place of the normalized forcing: (step, time * variable, lat, lon)."""
        if isinstance(steps, int):
            steps = slice(steps, steps + 1)
        noise = noise_forcing(self.seed, range(self.size)[steps], self.wet_surface)
        assert len(noise) == n_steps
        return noise

    def inference_target(self, steps: int | slice) -> torch.Tensor:
        index = self._time_index(steps, target=True)
        return self._load(self._prognostic_src, index, self.wet)

    def get_target_time(self, start_step: int, num_steps: int) -> xr.DataArray:
        start = (start_step + 1) * N_INPUT_TIMES
        return self._times.isel(time=slice(start, start + num_steps * N_INPUT_TIMES))

    def merge_prognostic_and_boundary(
        self, prognostic: torch.Tensor, step: int
    ) -> torch.Tensor:
        """Full model input: the given states plus the forcing of this step."""
        boundary = self.boundary(step).to(prognostic.device)
        return torch.cat((prognostic, boundary), dim=1)

    def __getitem__(self, step: int) -> Example:
        states = self._load(
            self._prognostic_src, self._time_index(step, target=False), self.wet
        )
        return (
            self.merge_prognostic_and_boundary(states, step),
            self.inference_target(step),
        )

    def get_coords_dict(self) -> dict:
        data = self._prognostic_src.data
        return {name: data[name] for name in data.coords}


class RawTrainData:
    """Unnormalized sample or batch: (states, forcing) at 4 times for every step."""

    def __init__(self):
        self.steps: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.load_seconds = 0.0

    def pin_memory(self) -> "RawTrainData":
        self.steps = [(p.pin_memory(), b.pin_memory()) for p, b in self.steps]
        return self


def collate_raw_train_data(samples: Sequence[RawTrainData]) -> RawTrainData:
    batch = RawTrainData()
    for parts in zip(*(sample.steps for sample in samples), strict=True):
        prognostic, boundary = zip(*parts, strict=True)
        batch.steps.append((torch.stack(prognostic), torch.stack(boundary)))
    batch.load_seconds = sum(sample.load_seconds for sample in samples)
    return batch


class TrainData:
    """A batch of training data: one (input, label) pair per rollout step.

    The first 154 channels of an input are the two states, the last 8 the forcing.
    """

    def __init__(self, label_mask: PrognosticMask):
        self.label_mask = label_mask
        self.example_by_step: list[Example] = []
        self.load_seconds = 0.0

    def append(self, input_: Input, label: Prognostic) -> None:
        self.example_by_step.append((input_, label))

    def get_initial_input(self) -> Input:
        return self.get_input(0)

    def get_input(self, step: int) -> Input:
        return self[step][0]

    def get_label(self, step: int) -> Prognostic:
        return self[step][1]

    def merge_prognostic_and_boundary(
        self, prognostic: torch.Tensor, step: int
    ) -> torch.Tensor:
        """The input of this step with its states replaced by predicted ones."""
        merged = self.get_input(step).clone()
        merged[:, : prognostic.shape[1]] = prognostic
        return merged

    def __getitem__(self, step: int) -> Example:
        return self.example_by_step[step]

    def __len__(self) -> int:
        return len(self.example_by_step)


class TrainDataset(Dataset[RawTrainData]):
    """Training and validation samples: every possible start time, `steps` model steps.

    Sample i, step k covers the 4 consecutive states i + 2k ... i + 2k + 3: two inputs
    and two labels. Reading happens in worker processes (`__getitem__`); normalizing and
    masking happen afterwards on the GPU (`to_train_data`).

    With `forcing=False` the forcing is not read: it is replaced by noise that is N(0, 1)
    after normalization. The noise is given in physical units (mean + std * z), so the
    usual normalizing and masking turn it back into z, with zero on land. It depends only
    on (seed, epoch, sample, step), not on the process or worker that loads the sample.
    """

    @elapsed
    def __init__(
        self,
        src: DataSource,
        steps: int,
        executor: ThreadPoolExecutor | None = None,
        *,
        forcing: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.steps = steps
        self._executor = executor
        self._prognostic_src = src.filter(PROGNOSTIC_VARS)
        self._boundary_src = src.filter(BOUNDARY_VARS)
        self._masks = src.masks
        self.size = src.data.time.size - steps * N_INPUT_TIMES - HIST

        self.forcing = forcing
        self.seed = seed
        self.epoch = 0
        means, stds = (
            ds.to_dataarray().to_numpy().astype(np.float64).reshape(1, -1, 1, 1)
            for ds in (self._boundary_src.means, self._boundary_src.stds)
        )
        sizes = self._boundary_src.data.sizes
        n_vars, n_lat, n_lon = len(BOUNDARY_VARS), sizes["lat"], sizes["lon"]
        self._noise_shape = (2 * N_INPUT_TIMES, n_vars, n_lat, n_lon)
        self._forcing_mean, self._forcing_std = means, stds

    def set_epoch(self, epoch: int) -> None:
        """Draw new noise forcing in each epoch (no effect when the forcing is read)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self.size

    def _noise_forcing(self, idx: int, step: int) -> torch.Tensor:
        """Raw forcing whose normalized values are N(0, 1): (time, variable, lat, lon)."""
        rng = np.random.default_rng((self.seed, self.epoch, idx, step))
        z = rng.standard_normal(self._noise_shape)
        raw = self._forcing_mean + self._forcing_std * z
        return torch.from_numpy(raw.astype(np.float32))

    def __getitem__(self, idx: int) -> RawTrainData:
        if not 0 <= idx < self.size:
            raise IndexError(f"Index {idx} out of range with size {self.size}")
        start_time = time.perf_counter()
        sample = RawTrainData()
        for step in range(self.steps):
            first = idx + step * N_INPUT_TIMES
            times = slice(first, first + 2 * N_INPUT_TIMES)
            sources = [self._prognostic_src]
            if self.forcing:
                sources.append(self._boundary_src)
            selected = [src.data.isel(time=times) for src in sources]
            if self._executor is not None:
                load_in_threads(selected, self._executor)
            arrays = [
                torch.from_numpy(
                    ds.to_array()
                    .transpose("time", "variable", "lat", "lon")
                    .to_numpy()
                    .astype(np.float32, copy=False)
                )
                for ds in selected
            ]
            if not self.forcing:
                arrays.append(self._noise_forcing(idx, step))
            prognostic, boundary = arrays
            sample.steps.append((prognostic, boundary))
        sample.load_seconds = time.perf_counter() - start_time
        return sample

    def to_train_data(self, raw: RawTrainData, device: torch.device) -> TrainData:
        """Move a collated batch to the device, then normalize, mask and flatten it."""
        batch = TrainData(self._masks.prognostic_with_hist())
        batch.load_seconds = raw.load_seconds
        for raw_prognostic, raw_boundary in raw.steps:
            prognostic = OceanData.from_data_source(
                raw_prognostic, self._masks.prognostic, self._prognostic_src
            ).to(device)
            boundary = OceanData.from_data_source(
                raw_boundary, self._masks.boundary, self._boundary_src
            ).to(device)
            past, future = slice(0, N_INPUT_TIMES), slice(N_INPUT_TIMES, None)
            states, forcing, label = (
                _flatten_time(data.normalize_and_mask())
                for data in (
                    prognostic.with_time(past),
                    boundary.with_time(past),
                    prognostic.with_time(future),
                )
            )
            batch.append(torch.cat((states, forcing), dim=1), label)
        return batch


def load_in_threads(datasets: list[xr.Dataset], executor: ThreadPoolExecutor) -> None:
    """Read all variables in parallel; the data is one small file per variable and time."""
    wait(
        [executor.submit(var.load) for ds in datasets for var in ds.variables.values()]
    )


class TrainDataLoader:
    """Iterates over a DataLoader and prepares each batch on the GPU."""

    def __init__(
        self,
        dataloader: DataLoader[RawTrainData],
        dataset: TrainDataset,
        device: torch.device,
    ):
        self._dataloader = dataloader
        self.dataset = dataset
        self._device = device
        self.sampler = dataloader.sampler

    def __iter__(self):
        for raw in self._dataloader:
            yield self.dataset.to_train_data(raw, self._device)

    def __len__(self) -> int:
        return len(self._dataloader)
