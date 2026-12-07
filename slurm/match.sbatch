#!/bin/bash
# Step 3: map matching as a job array; task i takes every n-th chunk (n = number of array tasks).
# Finished chunks are skipped, so resubmitting after a timeout or preemption continues the run.
#SBATCH --job-name=gps-match
#SBATCH --partition=mit_normal
#SBATCH --array=0-19
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"  # submit from the project folder: sbatch slurm/match.sbatch
source config.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # one core per worker process

uv run --no-sync gps-match "$WORK" --travel-mode "$TRAVEL_MODE" ${CAR_ALLOW:+--car-allow $CAR_ALLOW} --max-distance "${MAX_DISTANCE_M:-30}"
