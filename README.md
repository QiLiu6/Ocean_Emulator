# Ocean Emulator: the residual Samudra 2 model

A neural network that steps the global ocean forward in time, trained on the OM4 ocean
model. It predicts temperature, salinity and velocity on 19 depth levels and the sea surface
height, at 1° resolution and 5-day intervals, given the surface wind stress and heat flux.

This repository holds one model: the 1-degree **residual** ("normalized-delta") version of
Samudra 2, with its data handling, training, evaluation and a 200-year rollout. It is cut
down from [LaureZanna/Ocean_Emulator](https://github.com/LaureZanna/Ocean_Emulator), which
has the other models; the git history keeps the full original.

## The model

| | |
|---|---|
| State | 77 channels: `uo`, `vo`, `thetao`, `so` on 19 levels, then `zos` |
| Forcing | 4 channels: `tauuo`, `tauvo`, `hfds`, `hfds_anomalies` |
| Input | 2 states 5 days apart + the forcing at both times = 162 channels |
| Output | the increments to the next 2 states = 154 channels |
| One model step | 10 days |
| Network | ConvNeXt U-Net, 4 levels, widths 280/380/480/520, 84 million parameters |

**What "residual" means.** With the last input state $x_1$, the network predicts two increments:

$$x_2 = x_1 + \sigma\,\delta_1, \qquad x_3 = x_2 + \sigma\,\delta_2$$

$\sigma$ is the standard deviation, per channel, of the 5-day increments in the training
period, so all channels of $\delta$ have comparable size. The loss is the mean squared error
of $\delta$, unweighted, summed over a rollout of 4 model steps. The target of $\delta_2$ is
measured from the *predicted* $x_2$, and the gradient flows through it. The values of
$\sigma$ are in `src/ocean_emulators/models/normalized_delta_statistics.json`.

## Layout

```text
configs/            train.yaml, eval.yaml
slurm/              job scripts for the NYU Torch cluster; paths are in env.sh
scripts/            download_fomo.sh, long_rollout.py, plot_long_rollout.py
src/ocean_emulators/
  config.py           all options, with defaults
  constants.py        variables, depth levels, physical constants
  datasets.py         samples for training and for rollouts
  models/
    samudra.py          the model: one step, training rollout, long rollout
    normalized_delta.py the residual parameterization
    modules/            U-Net and its blocks
  train.py            training loop, validation, checkpoints
  eval.py             rollout of a checkpoint, compared to OM4
  stepper.py          one batch of training or validation; the rollout loop
  aggregator/         metrics and maps for W&B
  utils/              data source, loss, EMA, multi-GPU, logging, output files
tests/              run on a CPU in a few minutes, with synthetic data
```

## Data

The FOMO release of OM4 at 1° (public; 92 GB): 5-day means from 1958-01-03 to 2022-12-29.

```text
<data_root>/OM4.zarr         thetao_0 ... thetao_18, so_*, uo_*, vo_*, zos, tauuo, tauvo, hfds,
                             mask_0 ... mask_18 (True in the ocean); dimensions time, y, x
<data_root>/OM4_means.zarr   mean of each variable
<data_root>/OM4_stds.zarr    standard deviation of each variable
```

`scripts/download_fomo.sh <data_root>` downloads it. `hfds_anomalies` (the heat flux minus
its mean for that day of the year) is not in the files; it is computed when the data is
opened. The model only accepts data with the normalization it was defined with.

| Period | Use |
|---|---|
| 1975-01-03 to 2013-10-05 | training |
| 2013-10-05 to 2014-10-05 | validation, best checkpoint |
| from 2014-10-05 | test |

The released checkpoint is `onedeg_variants/normalized_delta/ema_ckpt.pt` in the Hugging Face
repository [M2LInES/Samudra2](https://huggingface.co/M2LInES/Samudra2). Despite its name, it
probably holds the ordinary weights of the last epoch and not the averaged ones: the original
trainer had a bug that saved the wrong weights under this name. It is fixed here.

## Running

On Torch, from the repository root (change the paths in `slurm/env.sh`, the `#SBATCH` lines
and `configs/` for another user):

```bash
sbatch slurm/eval.sbatch                                    # 1-year forecast, 1 GPU
sbatch slurm/long_rollout.sbatch                            # 200 years, 1 GPU
sbatch slurm/train.sbatch --experiment.name=my_run          # training, 4 GPUs
```

Elsewhere, install with `uv sync` and run:

```bash
python -m ocean_emulators.eval configs/eval.yaml --data.data_root=... --ckpt_path=...
python -m torch.distributed.run --standalone --nproc-per-node=4 -m ocean_emulators.train configs/train.yaml
python scripts/long_rollout.py configs/eval.yaml
python scripts/plot_long_rollout.py configs/eval.yaml <run folder>
```

Every option can be changed on the command line, e.g. `--experiment.wandb.mode=disabled`.

**Output** goes to `<base_output_dir>/<name>/`:

- training: `config.yaml` and `saved_nets/` with `ckpt.pt` (latest), `ckpt_<epoch>.pt`,
  `best_validation_ckpt.pt` and `ema_ckpt.pt` (averaged weights; use this one for forecasts).
  Starting the same run again continues from `ckpt.pt`.
- evaluation: `predictions.zarr` in physical units.
- long rollout: `ohc.csv` (ocean heat content and global means of every state), yearly
  `snapshots/`, restart files. It repeats the forcing of 2002-2011 with the net surface heat
  flux removed, and never stops early: unusual values are only flagged.

## Tests

```bash
python -m pytest
```

## License

Apache 2.0 (`LICENSE`). The metrics in `aggregator/` are adapted from AI2's ACE
(`aggregator/LICENSE-ACE.txt`), the EMA from latent-diffusion (notice in `utils/ema.py`).
