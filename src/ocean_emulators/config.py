"""Configuration of training and evaluation (read from YAML, see `configs/`)."""

from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal

import cftime
from pydantic import Field, PlainSerializer, PlainValidator

from ocean_emulators.config_base import BaseConfig, TopLevelConfig
from ocean_emulators.constants import PrognosticMask
from ocean_emulators.models import Samudra
from ocean_emulators.models.modules import UNetBackbone
from ocean_emulators.models.normalized_delta import N_IN
from ocean_emulators.utils.data import DataSource

PathConfig = Annotated[Path, PlainSerializer(str)]


class JulianDate:
    """A Julian date as a cftime.datetime at noon, the format of the OM4 data."""

    datetime: cftime.datetime

    def __init__(self, s: str):
        datetime = cftime.datetime.strptime(s, "%Y-%m-%d", calendar="julian")
        self.datetime = datetime.replace(hour=12)

    def __str__(self) -> str:
        return self.datetime.strftime("%Y-%m-%d")


DateConfig = Annotated[
    JulianDate,
    PlainValidator(lambda v: v if isinstance(v, JulianDate) else JulianDate(str(v))),
    PlainSerializer(JulianDate.__str__),
]


class TimeConfig(BaseConfig):
    """A time range of the data, given as Julian dates."""

    start: DateConfig
    end: DateConfig

    @property
    def time_slice(self) -> slice:
        return slice(self.start.datetime, self.end.datetime)

    def overlaps(self, other: "TimeConfig") -> bool:
        return (
            self.start.datetime < other.end.datetime
            and self.end.datetime > other.start.datetime
        )

    def __str__(self) -> str:
        return f"{self.start} to {self.end}"


class WandBConfig(BaseConfig):
    mode: Literal["online", "offline", "disabled"] = "disabled"
    project: str = "default"
    entity: str | None = None
    group: str | None = None
    tags: list[str] | None = None
    notes: str | None = None


class ExperimentConfig(BaseConfig):
    name: str
    base_output_dir: PathConfig
    rand_seed: int = 15
    wandb: WandBConfig = WandBConfig()

    @cached_property
    def output_dir(self) -> Path:
        return self.base_output_dir / self.name

    @cached_property
    def nets_dir(self) -> Path:
        return self.output_dir / "saved_nets"


class DataConfig(BaseConfig):
    data_root: PathConfig = Field(
        description="Folder with OM4.zarr, OM4_means.zarr and OM4_stds.zarr."
    )
    num_workers: int = 2
    concurrent_compute: bool = Field(
        default=True, description="Read the variables of a sample in parallel threads."
    )
    forcing: bool = Field(
        default=True,
        description=(
            "Read the forcing from the data. If false, the forcing is replaced by "
            "independent N(0, 1) noise in normalized units (zero on land)."
        ),
    )
    time_reversed: bool = Field(
        default=False,
        description=(
            "Reverse the time axis of each period (training, validation, inference) after "
            "slicing it: the model learns, or is run, backward in time. Samples are built "
            "exactly as forward; the forcing is taken at the input times."
        ),
    )

    def open(self, use_dask: bool) -> DataSource:
        return DataSource.from_root(self.data_root, use_dask=use_dask)

    def period(self, src: DataSource, time: TimeConfig) -> DataSource:
        """The data of one period, in the time direction of the model."""
        sliced = src.slice(time)
        return sliced.reversed_in_time() if self.time_reversed else sliced


class ModelConfig(BaseConfig):
    """Architecture. The defaults are the released 1-degree residual model."""

    ch_width: list[int] = [280, 380, 480, 520]
    dilation: list[int] = [1, 2, 4, 8]
    kernel_size: int = 3
    upscale_factor: int = 2
    last_kernel_size: int = 3
    pad: str = "circular"
    activation_checkpointing: bool = Field(
        default=True,
        description="Recompute activations in the backward pass to save memory.",
    )

    def build(self, wet: PrognosticMask) -> Samudra:
        unet = UNetBackbone(
            in_channels=N_IN,
            ch_width=self.ch_width,
            dilation=self.dilation,
            kernel_size=self.kernel_size,
            upscale_factor=self.upscale_factor,
            pad=self.pad,
            activation_checkpointing=self.activation_checkpointing,
        )
        return Samudra(unet, wet, self.last_kernel_size, self.pad)


class TrainConfig(TopLevelConfig):
    """Train the residual model."""

    experiment: ExperimentConfig
    data: DataConfig
    model: ModelConfig = ModelConfig()

    train_time: TimeConfig
    val_time: TimeConfig
    steps: int = Field(default=4, description="Model steps per training rollout.")
    epochs: int = 70
    batch_size: int = Field(default=8, description="Batch size per GPU.")
    learning_rate: float = Field(
        default=6e-4, description="Initial value; cosine decay to zero over `epochs`."
    )
    ema_decay: float = 0.999
    loss_weighting: Literal["none", "dynamic"] = Field(
        default="none",
        description=(
            "none: unweighted loss (the released model). dynamic: per-variable weights "
            "that follow 1 / loss, as in the Samudra 2 paper; validation stays unweighted."
        ),
    )
    dynamic_limit: float = Field(
        default=20.0,
        ge=1.0,
        description="Largest ratio of two dynamic weights (L in the paper).",
    )
    save_freq: int = Field(default=5, description="Keep a checkpoint every N epochs.")
    preemptible: bool = Field(
        default=True, description="Resume from the latest checkpoint if there is one."
    )
    resume_ckpt_path: PathConfig | None = None
    backend: Literal["cpu", "cuda", "nccl", "auto"] = "auto"
    debug: bool = Field(default=False, description="Only 4 batches per epoch.")


class EvalConfig(TopLevelConfig):
    """Roll out a checkpoint and compare it to OM4."""

    experiment: ExperimentConfig
    data: DataConfig
    model: ModelConfig = ModelConfig()

    ckpt_path: PathConfig
    inference_time: TimeConfig
    num_model_steps_forward: int = Field(
        default=200, description="Model steps between writes of the output."
    )
    save_zarr: bool = True
    backend: Literal["cpu", "cuda", "auto"] = "auto"
    debug: bool = False


AnyTopLevelConfig = TrainConfig | EvalConfig
