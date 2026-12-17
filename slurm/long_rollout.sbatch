#!/bin/bash
# 200-year rollout with repeated forcing. From the repository root:
#   sbatch slurm/long_rollout.sbatch [options of scripts/long_rollout.py, e.g. --resume]
#SBATCH --job-name=oe_long_rollout
#SBATCH --account=torch_pr_347_courant
#SBATCH --time=6:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96GB
#SBATCH --output=/scratch/ql2221/AI/Claude/Ocean_Emulator/logs/%x_%j.out
set -euo pipefail
source slurm/env.sh
in_container python scripts/long_rollout.py configs/eval.yaml "$@"
