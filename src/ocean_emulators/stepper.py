import logging
from functools import partial
from pathlib import Path

import torch

from ocean_emulators.aggregator import InferenceEvaluatorAggregator
from ocean_emulators.datasets import InferenceDataset, TrainData
from ocean_emulators.models import Samudra
from ocean_emulators.utils.distributed import unwrap
from ocean_emulators.utils.loss import NormalizedDeltaLoss
from ocean_emulators.utils.output import TrainBatchOutput, ValBatchOutput
from ocean_emulators.utils.wandb import get_record_to_wandb
from ocean_emulators.utils.writer import ZarrWriter

logger = logging.getLogger(__name__)


def train_batch(
    model: torch.nn.Module,
    batch: TrainData,
    loss_fn: NormalizedDeltaLoss,
    channel_weights: torch.Tensor | None = None,
) -> TrainBatchOutput:
    """Loss of an autoregressive rollout over all steps of the batch.

    The loss is the mean over channels, weighted if `channel_weights` is given; the
    per-channel losses in the output are always unweighted.
    """
    loss_per_channel = model(batch, loss_fn=partial(loss_fn, wet=batch.label_mask))
    if channel_weights is None:
        loss = loss_per_channel.mean()
    else:
        loss = (channel_weights * loss_per_channel).mean()
    return TrainBatchOutput(loss, loss_per_channel)


@torch.no_grad()
def validate_batch(
    model: torch.nn.Module, batch: TrainData, loss_fn: NormalizedDeltaLoss
) -> ValBatchOutput:
    """Loss and predicted states of a single model step."""
    assert len(batch) == 1
    input_, label = batch[0]
    module: Samudra = unwrap(model)
    heads = module.forward_once(input_)
    prediction = module.decode_prediction(input_, heads)
    target = module.normalized_delta_target.normalized_targets(
        input_, heads, label, module.wet
    )
    loss_per_channel = loss_fn(heads, target, wet=batch.label_mask)
    return ValBatchOutput(
        loss_per_channel.mean(), loss_per_channel, input_, label, prediction
    )


@torch.no_grad()
def rollout(
    model: Samudra,
    dataset: InferenceDataset,
    aggregator: InferenceEvaluatorAggregator,
    num_model_steps_forward: int,
    writer: ZarrWriter | None,
) -> None:
    """Roll out over the whole dataset, in chunks of `num_model_steps_forward` steps."""
    record_logs = get_record_to_wandb(label="inference")
    state = dataset.initial_prognostic
    record_logs(aggregator.record_initial_prognostic(state.to(model.wet.device)))

    for start in range(0, len(dataset), num_model_steps_forward):
        num_steps = min(num_model_steps_forward, len(dataset) - start)
        logger.info(f"Model steps {start} to {start + num_steps - 1}")
        output = model.inference(dataset, state, start, num_steps)
        state = output.prediction[-1:].clone()
        if writer is not None:
            writer.write(output)
        record_logs(aggregator.record_batch(output))


def open_writer(
    dataset: InferenceDataset, output_dir: Path, model_path: Path, chunk: int
) -> ZarrWriter:
    return ZarrWriter(
        output_dir,
        coords=dataset.get_coords_dict(),
        model_path=model_path,
        time_chunk_size=chunk,
    )
