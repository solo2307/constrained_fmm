#!/bin/bash
# All steps on this computer (no Slurm), with the settings of config.sh:
#   1. gps-partition  GPS points -> tiles and chunks, roads per tile      ($WORK)
#   2. gps-match      map matching, one process per core                  ($WORK/matches)
#   3. gps-export     GPS points with their matches                       ($OUTPUT)
# Run from the project folder: bash run_local.sh   (start over: rm -rf cache/work)
set -euo pipefail
cd "$(dirname "$0")"
source config.sh

if [ ! -f "$WORK/manifest.parquet" ]; then
    uv run gps-partition "$GPS" "$WORK" --id "$ID_COL" --sequence "$SEQ_COL" --time "$TIME_COL" \
        --lon "$LON_COL" --lat "$LAT_COL" --roads "$ROADS" ${AOI:+--aoi "$AOI"}
fi
uv run gps-match "$WORK" --travel-mode "$TRAVEL_MODE" ${CAR_ALLOW:+--car-allow $CAR_ALLOW} --max-distance "${MAX_DISTANCE_M:-30}"
uv run gps-export "$GPS" "$WORK" "$OUTPUT" --id "$ID_COL" --lon "$LON_COL" --lat "$LAT_COL"
