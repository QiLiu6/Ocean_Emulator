from typing import Literal

import torch
import wandb

from ocean_emulators.utils.data import get_aggregator_dicts
from ocean_emulators.utils.output import ModelInferenceOutput
from ocean_emulators.utils.wandb import MetricsDict

from ..validate.reduced import MeanAggregator as OneStepMeanAggregator
from .reduced import MeanAggregator
from .time_mean import TimeMeanEvaluatorAggregator


class InferenceEvaluatorAggregator:
    """
    Aggregates statistics for inference comparing a generated and target series.

    `mean` and `mean_norm` are time series (physical and normalized units), logged while
    the rollout runs. The others are summaries, logged at the end.
    """

    def __init__(
        self,
        n_timesteps: int,
        metadata: dict[str, dict[str, str]],
        area_weights: torch.Tensor,
        wet: torch.Tensor,
    ):
        """
        Args:
            n_timesteps: Number of states of the rollout, including the initial ones.
            metadata: Long name and unit of each variable, for image captions.
            area_weights: Area of each grid cell.
            wet: Ocean mask of one state.
        """
        units: dict[str, Literal["norm", "denorm"]] = {"": "denorm", "_norm": "norm"}
        self._time_series: dict[str, MeanAggregator] = {
            f"mean{suffix}": MeanAggregator(
                target=target, n_timesteps=n_timesteps, area_weights=area_weights
            )
            for suffix, target in units.items()
        }
        self._summaries: dict[
            str, OneStepMeanAggregator | TimeMeanEvaluatorAggregator
        ] = {}
        if n_timesteps > 20:
            self._summaries["mean_step_20"] = OneStepMeanAggregator(
                target_time=20, area_weights=area_weights
            )
        for suffix, target in units.items():
            self._summaries[f"time_mean{suffix}"] = TimeMeanEvaluatorAggregator(
                metadata=metadata, area_weights=area_weights, target=target
            )
        self._n_timesteps_seen = 0
        self.wet = wet

    @torch.no_grad()
    def record_batch(self, data: ModelInferenceOutput) -> list[dict]:
        """Add a chunk of the rollout and return its time series logs."""
        target_norm, target = get_aggregator_dicts(
            data.target, self.wet, long_rollout=True
        )
        gen_norm, gen = get_aggregator_dicts(
            data.prediction, self.wet, long_rollout=True
        )
        for aggregator in (*self._time_series.values(), *self._summaries.values()):
            aggregator.record_batch(
                target_data=target,
                gen_data=gen,
                target_data_norm=target_norm,
                gen_data_norm=gen_norm,
                i_time_start=self._n_timesteps_seen,
            )
        return self._advance(n_times=len(data.time))

    @torch.no_grad()
    def record_initial_prognostic(self, initial_prognostic: torch.Tensor) -> list[dict]:
        """Add the initial condition to the time series (prediction = truth)."""
        if self._n_timesteps_seen != 0:
            raise RuntimeError("Call this once, before recording any batches")
        data_norm, data = get_aggregator_dicts(
            initial_prognostic, self.wet, long_rollout=True
        )
        for aggregator in self._time_series.values():
            aggregator.record_batch(
                target_data=data,
                gen_data=data,
                target_data_norm=data_norm,
                gen_data_norm=data_norm,
                i_time_start=0,
            )
        return self._advance(n_times=data["zos"].shape[1])

    def _advance(self, n_times: int) -> list[dict]:
        new = slice(self._n_timesteps_seen, self._n_timesteps_seen + n_times)
        self._n_timesteps_seen += n_times
        tables: dict[str, wandb.Table] = {}
        for name, aggregator in self._time_series.items():
            tables.update(aggregator.get_logs(label=name, step_slice=new))
        return tables_to_rows(tables)

    def get_summary_logs(self) -> MetricsDict:
        logs: MetricsDict = {}
        for name, aggregator in self._summaries.items():
            logs.update(aggregator.get_logs(label=name))
        return logs


def tables_to_rows(tables: dict[str, wandb.Table]) -> list[dict]:
    """Turn W&B tables with one row per time into one dictionary of logs per time."""
    n_rows = max(len(table.data) for table in tables.values())
    logs: list[dict[str, float | int]] = [{} for _ in range(n_rows)]
    for key, table in tables.items():
        prefix = key[: key.rfind("/")]  # drop the table name
        for log, row in zip(logs, table.data, strict=True):
            log.update(
                {
                    f"{prefix}/{column}": value
                    for column, value in zip(table.columns, row, strict=True)
                }
            )
    return logs
