# AGENTS.md

Guidance for automated agents working in this repository. Read `README.md` first: it
describes the model, the data, the layout and the commands.

## Rules

- **Ask before training or evaluating a model.**
- **Fail loudly.** Do not swallow errors.
- **Avoid hacks.** Do not work around a bad design; refactor first, then make the change.
- Keep the repository to the residual model. Data, checkpoints and outputs stay on scratch.
- A long rollout must never stop early. Unusual values are flagged, not acted on.

## What must not change by accident

This code computes the same numbers as the one that trained the released checkpoint. These
details matter:

- **Parameter names** (`unet.layers.<i>...`, `decoder`, `normalized_delta_target`) match the
  released checkpoint, which is loaded strictly.
- **`normalized_delta_statistics.json`** defines what the weights mean. Its checksum is
  verified, and the data's standard deviations must match it.
- **Channel order** is `PROGNOSTIC_VARS` and `BOUNDARY_VARS` in `constants.py`.
- **`Trainer._update_batch_norm`** runs one extra forward pass per batch. It looks redundant,
  but it changes the BatchNorm statistics, and the released model was trained with it.
- **The target of the second increment is not detached** from the first prediction.
- Training and evaluation normalize the data differently (32-bit on the GPU, or 64-bit in
  xarray); the results agree to rounding.

## Checks

```bash
python -m pytest                        # a few minutes on a CPU
uv run --dev mypy
uvx pre-commit run --all-files
```

On Torch the Python environment is inside a container; `slurm/env.sh` shows how to enter it.
Its installed copy of this package is out of date, so always set `PYTHONPATH=src`.
