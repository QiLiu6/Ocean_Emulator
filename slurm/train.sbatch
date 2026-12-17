#!/bin/bash
# Training on 4 GPUs. From the repository root:
#   sbatch slurm/train.sbatch [config overrides, e.g. --experiment.name=test]
# Submitting the same command again continues from the latest checkpoint.
#
# The data (92 GB in many small files) is first copied to the node's memory, because reading
# it from /scratch during training is too slow. This memory counts towards --mem.
# The first step needs about 127 GB of GPU memory at batch size 8: use B200 or H200 GPUs.
#SBATCH --job-name=oe_train
#SBATCH --account=torch_pr_347_courant
#SBATCH --partition=b200_courant,h200_courant
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --mem=900G
#SBATCH --output=/scratch/ql2221/AI/Claude/Ocean_Emulator/logs/%x_%j.out
set -euo pipefail
source slurm/env.sh
DATA=$BASE/data/fomo_onedeg_window
RCLONE=/scratch/ql2221/AI/Claude/tools/rclone/rclone
STAGE=/dev/shm/oe_train_$SLURM_JOB_ID
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE"
"$RCLONE" copy "$DATA" "$STAGE" --transfers 64 --checkers 64 --stats 60s --stats-one-line
"$RCLONE" check "$DATA" "$STAGE" --size-only --one-way --checkers 64

in_container python -m torch.distributed.run --standalone --nproc-per-node=4 \
    -m ocean_emulators.train configs/train.yaml \
    --data.data_root="$STAGE" --data.num_workers=6 "$@"
