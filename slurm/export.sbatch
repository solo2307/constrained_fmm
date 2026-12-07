#!/bin/bash
# Step 4: the GPS points with their matches -> $OUTPUT. One node, after all match.sbatch tasks.
#SBATCH --job-name=gps-export
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"  # submit from the project folder: sbatch slurm/export.sbatch
source config.sh

uv run --no-sync gps-export "$GPS" "$WORK" "$OUTPUT" --id "$ID_COL" --lon "$LON_COL" --lat "$LAT_COL" --memory-limit 200GB --temp-dir "$WORK/duckdb_tmp"
rm -rf "$WORK/duckdb_tmp"
