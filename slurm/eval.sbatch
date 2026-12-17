#!/bin/bash
# One-year forecast. From the repository root:
#   sbatch slurm/eval.sbatch [config overrides, e.g. --experiment.name=test]
#SBATCH --job-name=oe_eval
#SBATCH --account=torch_pr_347_courant
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96GB
#SBATCH --output=/scratch/ql2221/AI/Claude/Ocean_Emulator/logs/%x_%j.out
set -euo pipefail
source slurm/env.sh
in_container python -m ocean_emulators.eval configs/eval.yaml "$@"
