import logging
from collections.abc import Callable

import torch
from torch import nn

from ocean_emulators.constants import HIST, PrognosticMask
from ocean_emulators.datasets import InferenceDataset, TrainData
from ocean_emulators.models.modules.blocks import pad_globe
from ocean_emulators.models.modules.unet_backbone import UNetBackbone
from ocean_emulators.models.normalized_delta import N_IN, N_OUT, NormalizedDeltaTarget
from ocean_emulators.utils.data import Normalize
from ocean_emulators.utils.device import get_device
from ocean_emulators.utils.output import ModelInferenceOutput

logger = logging.getLogger(__name__)


class Samudra(nn.Module):
    """Residual Samudra 2: a U-Net that predicts normalized increments.

    One model step maps two 5-day states (plus the forcing at both times) to the next two.
    `forward_once` gives the raw increments, `decode_prediction` turns them into states.

    Args:
        unet: The backbone.
        wet: Ocean mask of the output channels (both states).
        last_kernel_size: Kernel size of the final convolution.
        pad: Padding mode in longitude.
    """

    def __init__(
        self, unet: UNetBackbone, wet: PrognosticMask, last_kernel_size: int, pad: str
    ):
        super().__init__()
        assert last_kernel_size % 2 != 0, "Cannot use even kernel sizes!"
        self.wet = wet.bool()
        self.n_pad = (last_kernel_size - 1) // 2
        self.pad = pad

        self.unet = unet
        self.decoder = nn.Conv2d(unet.out_channels, N_OUT, last_kernel_size)
        self.normalized_delta_target = NormalizedDeltaTarget()

        first, second = self.wet.chunk(HIST + 1)
        if self.wet.shape[0] != N_OUT or not torch.equal(first, second):
            raise ValueError("The wet mask must be the same for both output states")
        data_std = torch.as_tensor(
            Normalize.get_instance()._prognostic_std_np, dtype=torch.float64
        )
        if not torch.equal(data_std, self.normalized_delta_target.input_state_std):
            raise ValueError(
                "The data's standard deviations differ from the ones this model was "
                "defined with; use the FOMO 1-degree data."
            )

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        """Normalized increments (batch, 154, lat, lon) for one model step."""
        assert x.shape[1] == N_IN
        x = self.unet(x)
        x = self.decoder(pad_globe(x, self.n_pad, self.pad))
        return torch.where(self.wet, x, 0.0)

    def decode_prediction(
        self, input_tensor: torch.Tensor, heads: torch.Tensor
    ) -> torch.Tensor:
        """Next two normalized states from the raw increments."""
        return self.normalized_delta_target.decode(input_tensor, heads, self.wet)

    def forward(
        self, train_data: TrainData, loss_fn: Callable | None = None
    ) -> torch.Tensor | list[torch.Tensor]:
        """Autoregressive rollout over all steps in `train_data`.

        Returns the loss per channel summed over steps, or the predicted states if
        `loss_fn` is None.
        """
        outputs: list[torch.Tensor] = []
        losses: list[torch.Tensor] = []
        for step in range(len(train_data)):
            if step == 0:
                input_tensor = train_data.get_initial_input()
            else:
                input_tensor = train_data.merge_prognostic_and_boundary(
                    prognostic=outputs[-1], step=step
                )
            heads = self.forward_once(input_tensor)
            outputs.append(self.decode_prediction(input_tensor, heads))
            if loss_fn is not None:
                target = self.normalized_delta_target.normalized_targets(
                    input_tensor, heads, train_data.get_label(step), self.wet
                )
                losses.append(loss_fn(heads, target))

        if loss_fn is None:
            return outputs
        total = losses[0]
        for loss in losses[1:]:
            total = total + loss
        return total

    def inference(
        self,
        dataset: InferenceDataset,
        initial_prognostic: torch.Tensor,
        steps_completed: int,
        num_steps: int,
    ) -> ModelInferenceOutput:
        """Roll out `num_steps` model steps, starting after `steps_completed`."""
        prediction = torch.zeros(
            (num_steps, *initial_prognostic.shape[1:]), device=get_device()
        )
        state = initial_prognostic.to(get_device())
        for step in range(num_steps):
            logger.info(
                f"Rollout step {steps_completed + step} "
                f"of {steps_completed + num_steps - 1}."
            )
            input_tensor = dataset.merge_prognostic_and_boundary(
                prognostic=state, step=steps_completed + step
            )
            state = self.decode_prediction(
                input_tensor, self.forward_once(input_tensor)
            )
            prediction[step] = state[0]

        target = dataset.inference_target(
            slice(steps_completed, steps_completed + num_steps)
        ).to(device=get_device())
        time = dataset.get_target_time(steps_completed, num_steps)
        return ModelInferenceOutput(prediction, target, time)
