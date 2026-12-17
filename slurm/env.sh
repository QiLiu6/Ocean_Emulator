# Settings shared by the job scripts. Source this file from a job.
BASE=/scratch/ql2221/AI/Claude/Ocean_Emulator   # data, checkpoints, outputs
OVERLAY=$BASE/Ocean_Emulator.ext3               # container overlay with the Python environment
SIF=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# Run a command in the container, from the repository root.
in_container() {
    apptainer exec --nv --bind /home/ql2221 --bind /scratch/ql2221 --bind /dev/shm \
        --overlay "$OVERLAY:ro" "$SIF" bash -c '
            source /ext3/env.sh
            cd "$0"
            export PYTHONPATH=$0/src PYTHONUNBUFFERED=1
            "$@"' "$REPO" "$@"
}
