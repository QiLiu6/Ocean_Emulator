#!/bin/bash
# Download the FOMO 1-degree OM4 data (public, about 380,000 files) and check it.
# Usage: scripts/download_fomo.sh <destination folder>     (needs rclone; on Torch use a data transfer node)
# Running it again only fetches what is missing.
set -euo pipefail
DEST=$1
RCLONE=${RCLONE:-/scratch/ql2221/AI/Claude/tools/rclone/rclone}
SOURCE=:s3:m2lines-pubs/FOMO/v2025-11/om4_onedeg
export RCLONE_S3_PROVIDER=Other RCLONE_S3_ENDPOINT=https://nyu1.osn.mghpcc.org
"$RCLONE" copy "$SOURCE" "$DEST" --transfers 64 --checkers 64 --stats 60s --stats-one-line
"$RCLONE" check "$SOURCE" "$DEST" --size-only --one-way --checkers 64
