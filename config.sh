# Settings for all steps. Paths are relative to this project folder (run everything from here).
# Locally: bash run_local.sh.  Cluster: uv run gps-roads (login node, only if roads are missing)
#          -> sbatch slurm/prepare.sbatch -> sbatch slurm/match.sbatch -> sbatch slurm/export.sbatch (see README)

GPS="cache/gps_data/madagascar.parquet"      # the GPS points: parquet file(s) or a glob, e.g. "cache/gps_data/*.parquet"
ROADS="cache/osm_roads"                      # roads: a folder (all parquet files in it, e.g. z6 tiles) or one file
AOI="data/aois/customised/mdg.geojson"       # area of interest (GeoJSON), see data/aois/; "" = no limit
WORK="cache/work"                            # intermediate files (chunks, roads per tile, matches); on a cluster: scratch
OUTPUT="cache/output/madagascar_matched.parquet"  # result: one .parquet file, or a folder for big data
TRAVEL_MODE="car"                            # car: every trip is a car (car roads only); auto: classify foot / bike / car; off: no modes
CAR_ALLOW="track path"                       # extra highway=* values cars may use, e.g. "track path" (rural areas)
MAX_DISTANCE_M=50                            # points farther from their road stay unmatched (default 30; at most 50)
# export OHSOME_KEY="..."                    # optional ohsome API key (250 requests per day and key)

# GPS columns - DuckDB SQL expressions, e.g. TIME_COL="to_timestamp(unix_seconds)"
ID_COL="id"               # unique per point, to join the matches back
SEQ_COL="sequence_id"     # one trip / sequence; its points are matched as one path
TIME_COL="exif_datetime"  # timestamp, UTC if it has no time zone
LON_COL="lon"
LAT_COL="lat"
