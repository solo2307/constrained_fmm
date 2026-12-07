#!/bin/bash
# Step 2: GPS points into chunks, roads per tile. One node; needs the roads $ROADS (cache/osm_roads/).
#SBATCH --job-name=gps-prepare
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"  # submit from the project folder: sbatch slurm/prepare.sbatch
source config.sh

uv run --no-sync gps-partition "$GPS" "$WORK" --id "$ID_COL" --sequence "$SEQ_COL" --time "$TIME_COL" \
    --lon "$LON_COL" --lat "$LAT_COL" --memory-limit 200GB --temp-dir "$WORK/duckdb_tmp" \
    --roads "$ROADS" ${AOI:+--aoi "$AOI"}
rm -rf "$WORK/duckdb_tmp"
