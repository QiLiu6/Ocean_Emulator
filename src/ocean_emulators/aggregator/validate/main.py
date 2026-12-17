import torch

from ocean_emulators.aggregator.train import TrainAggregator
from ocean_emulators.aggregator.validate.map import MapAggregator
from ocean_emulators.aggregator.validate.reduced import MeanAggregator
from ocean_emulators.aggregator.validate.snapshot import SnapshotAggregator
from ocean_emulators.aggregator.validate.sub_aggregator import ValidateSubAggregator
from ocean_emulators.constants import HIST
from ocean_emulators.utils.data import get_aggregator_dicts
from ocean_emulators.utils.output import ValBatchOutput
from ocean_emulators.utils.wandb import Metrics, MetricsDict


class ValidateAggregator(TrainAggregator):
    """Aggregates Validation Statistics."""

    def __init__(
        self,
        metadata: dict[str, dict[str, str]],
        area_weights: torch.Tensor,
        wet: torch.Tensor,
    ):
        super().__init__()

        val_aggregators: dict[str, ValidateSubAggregator] = {
            "snapshot": SnapshotAggregator(metadata),
            "mean_map": MapAggregator(metadata),
            "reduced": MeanAggregator(area_weights, target_time=HIST),
        }
        self._aggregators = val_aggregators
        self.wet = wet

    def record_batch(self, batch):
        raise NotImplementedError(
            "Call record_validation_batch instead of record_batch"
        )

    @torch.no_grad()
    def record_validation_batch(self, batch: ValBatchOutput):
        super().record_batch(batch)  # Record losses

        if len(batch.target_data) == 0:
            raise ValueError("No data in target_data")
        if len(batch.gen_data) == 0:
            raise ValueError("No data in gen_data")

        target_data_dict, target_data_unnorm_dict = get_aggregator_dicts(
            batch.target_data, self.wet, long_rollout=False
        )
        gen_data_dict, gen_data_unnorm_dict = get_aggregator_dicts(
            batch.gen_data, self.wet, long_rollout=False
        )
        input_data_dict, input_data_unnorm_dict = get_aggregator_dicts(
            batch.input_data, self.wet, long_rollout=False
        )

        for agg in self._aggregators.values():
            agg.record_batch(
                loss=batch.loss,
                target_data=target_data_unnorm_dict,
                gen_data=gen_data_unnorm_dict,
                input_data=input_data_unnorm_dict,
                target_data_norm=target_data_dict,
                gen_data_norm=gen_data_dict,
                input_data_norm=input_data_dict,
            )

    @torch.no_grad()
    def get_logs(self, label: str = "train") -> Metrics:
        logs: MetricsDict = dict(super().get_logs(label))
        for agg_label in self._aggregators:
            for k, v in self._aggregators[agg_label].get_logs(label=agg_label).items():
                logs[f"{label}/{k}"] = v

        return logs
