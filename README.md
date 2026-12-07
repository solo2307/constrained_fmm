# GPS map matching (Madagascar, MAPC, Rhein-Neckar, any area), locally or on a Slurm cluster

Match GPS points (street-level image locations, GPS traces) in an area of interest (AOI, a
GeoJSON file) to OpenStreetMap roads with the FMM map matcher from HeiGIT's
`svi-road-matching`. Roads come from HeiGIT's ohsome API (as in `sv-mirror-pipeline`, e.g. its
z6 road tiles). The points are split into chunks of about 1M points and matched on all cores of
this computer (`run_local.sh`) or by a Slurm job array.

```
src/scripts/                    the runnable steps (command: uv run <command>)
    download_roads.py           gps-roads             ohsome API -> cache/osm_roads/        login node, minutes
    download_roads_geofabrik.py gps-roads-geofabrik   fallback: roads from a .osm.pbf file
    partition_gps.py            gps-partition         GPS parquet -> work/chunks/,          slurm/prepare.sbatch
                                                      roads_tiles/, manifest.parquet
    match_gps.py                gps-match             chunks -> work/matches/               slurm/match.sbatch
    export_matches.py           gps-export            GPS rows + matches -> cache/output/   slurm/export.sbatch
src/gps_map_matching/           the library the scripts use
    fmm.py                      the FMM matcher (map_match_fmm)
    aoi.py                      the area of interest: tiles, roads and points used
    osm_roads.py                where roads live (cache/osm_roads/), reading files or folders of tiles
    tiles.py                    web-mercator tile helpers
data/aois/                      AOI files: metropolitans/ (MAPC, Rhein-Neckar, Stockholm), cities/
data/aois/customised/           your own AOIs, e.g. mdg.geojson (Madagascar)
cache/                          data, not in git (only the empty folders are):
    gps_data/                   the GPS parquet files
    osm_roads/                  the roads: z6 tiles x=<x>/osm_tiles_6_<x>_<y>.parquet, or one file
    work/                       intermediate: chunks, roads per tile, matches (can be deleted after export)
    output/                     the result: GPS rows with their matches
config.sh                       paths, AOI, travel mode and GPS column names (edit this)
run_local.sh                    all steps on this computer
slurm/                          the steps on a Slurm cluster: prepare.sbatch, match.sbatch, export.sbatch
                                (submit from this folder: sbatch slurm/prepare.sbatch)
tests/, docs/                   tests and experiments; how the graph works (docs/fmm-graph.md)
```

## How it works

How the road graph is built and used, compared with the original fmm and fastmm:
[docs/fmm-graph.md](docs/fmm-graph.md).

- **Area**: an AOI GeoJSON (`AOI` in `config.sh`; any polygons, any CRS, merged). Matched
  are the points in every zoom-12 tile touching the AOI; roads are kept for those tiles plus
  1.5 km. Points just outside the AOI but in a touching tile are matched too (filter them
  afterwards if needed). Without an AOI, `--bbox W S E N` gives a box.
- **Roads**: one ohsome API v2 request per z10 tile the area needs (MAPC box: 25,
  Rhein-Neckar: 24).
  Each request returns every `highway=*` line, as whole ways (not clipped), from the latest OSM
  data. Ways that are not roads in use (proposed, construction, abandoned, ...) are dropped.
  This is the same request as in sv-mirror-pipeline.
- **Tiles**: each point goes to its zoom-12 tile (about 7 x 7 km in Boston, 6 x 6 km in
  Heidelberg). Each tile is
  matched against its own roads plus 1.5 km around it, so the road graph stays small and fast.
  A trip crossing a tile border is cut there.
- **Chunks**: inside a tile, whole trips are spread over chunks of about 1M points by a hash
  of the trip id. All points of a trip within a tile are matched together as one path.
- **Matching** (per chunk): FMM, a hidden Markov model over the road network (Yang & Gidofalvi
  2018). Trips are ordered by time and split at gaps > 300 s or > 250 m. Each trip is
  classified as foot / bike / car by speed and only matched to roads that mode may use.
  Points more than 30 m from the chosen road stay unmatched (`MAX_DISTANCE_M` in `config.sh`,
  up to 50 m, e.g. where OSM road lines are less exact). Details: the docstring of
  `src/gps_map_matching/fmm.py`.

## Input

GPS points as parquet file(s), one row per point, with (names are set in `config.sh`):

| | |
|---|---|
| point id | unique, used to join the matches back |
| trip / sequence id | the points of one trip; per trip, or per device and day, not one id for a device's whole history |
| timestamp | UTC if it has no time zone. Unix seconds: `TIME_COL="to_timestamp(unix_seconds)"` |
| lon, lat | WGS84 |

The column settings are DuckDB SQL expressions, so conversions can be written there.

## Output

`cache/output/<name>.parquet` (`OUTPUT` in `config.sh`; for billions of rows a folder of files):
GeoParquet (opens in QGIS / geopandas): **every row of the GPS input with all its columns
except the raw coordinates** (`LON_COL` / `LAT_COL`), plus:

| column | |
|---|---|
| `osm_id` | `way/123`; null if unmatched |
| `osm_geometry` | the point snapped onto the road, WGS84; the geometry column; empty if unmatched |
| `osm_distance_m` | point to road, metres |
| `osm_highway` | `highway=*` of the road |
| `osm_timestamp` | last edit of the OSM way |
| `osm_match_method` | `fmm`, or `unmatched` |
| `osm_travel_mode` | `car` with `TRAVEL_MODE=car`; `foot` / `bike` / `car` per trip with `auto`; empty with `off` |
| `osm_speed_kmh` | 95th-percentile speed of the trip |

Points the pipeline did not process (outside the AOI, invalid coordinates) keep empty match
columns. Unmatched points have no geometry in the output; their raw position is in the GPS input
(join on the id). The intermediate matches (`cache/work/matches/tile=*/chunk=*.parquet`, `point_id` plus
the columns above) can be deleted after the export.

## Travel mode (`TRAVEL_MODE` in `config.sh`)

| value | what happens | use for |
|---|---|---|
| `car` | no classification: every trip is a car, matched only to roads cars may use (no footways, cycleways, ...) | **car-mounted cameras, vehicle GPS** (e.g. the Madagascar data) |
| `auto` | each trip is classified `foot` / `bike` / `car` from its speed and matched to the roads of its mode | mixed data (phones) |
| `off` | no modes at all: every road, also footways, is a candidate for every point (sv-mirror-pipeline's `travel_mode=False`) | comparison runs |

With `auto`, a car in a traffic jam (below ~25 km/h) can be taken for a bike or a walker and put
on a cycleway or sidewalk; with known car data `car` avoids that.

By default cars may not use `highway=track` (unless `tracktype=grade1`) or `highway=path`. In
rural areas (e.g. Madagascar) many roads cars drive on are mapped as exactly that. A point with
no car road within 50 m is still matched to the track (fallback), but where a track runs next to
a car road the points are pulled to the car road, or stay unmatched if it is farther than `MAX_DISTANCE_M` (30 m).
`CAR_ALLOW="track path"` in `config.sh` (`--car-allow track path`) opens these
highway values to cars, in `car` and `auto` mode; `motor_vehicle=no` / `motorcar=no` still closes
a way. Matches on them show up as `osm_highway = track` / `path`.

## Run it locally (e.g. Madagascar)

For up to a few million points: no cluster needed, all cores of this computer are used.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if uv is not installed yet
uv sync                                             # once (again after a git pull)
# data: cache/gps_data/madagascar.parquet, roads: cache/osm_roads/x=39/..., x=40/... (z6 tiles)
# settings: config.sh (GPS, ROADS, AOI, OUTPUT, TRAVEL_MODE=car, column names)
bash run_local.sh
```

`run_local.sh` runs the three steps (each can also be run on its own, see the commands in it):

1. `gps-partition`: GPS points into zoom-12 tiles and chunks; reads only the roads around the
   points' tiles from `cache/osm_roads/` (every way once, though the z6 tiles repeat ways per
   z10 row) and writes the roads of every tile to `cache/work/roads_tiles/`
2. `gps-match`: matches every chunk, one process per core, `--travel-mode car`
3. `gps-export`: writes `cache/output/madagascar_matched.parquet`: every GPS row with its
   columns plus the `osm_*` columns, and prints how many points were matched

Rerunning skips chunks that are already matched; to start over: `rm -rf cache/work`.

## Run it on a Slurm cluster (e.g. MIT Engaging)

## Run it

**1. Environment** (once, on a login node). uv installs Python 3.12 and every package into
`.venv/` in this folder:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is not installed yet
cd gps-map-matching
uv sync                                             # uses uv.lock: the same versions as tested
```

If the home quota is small, set `export UV_CACHE_DIR=~/orcd/scratch/uv-cache` first.

**2. Configure**: edit `config.sh` (paths, roads, AOI, travel mode, GPS column names). Copy
the GPS parquet files to the path given there; on a cluster put `WORK` (and the data) on
scratch. Check the partition, time limit and memory in the `slurm/*.sbatch` files
against `sinfo` and your account's limits.

**3. Roads: everything lives in `cache/osm_roads/`.** The road files are not in git (too
large); the folder is. `ROADS` in `config.sh` is the folder (every parquet file in it is read,
also in subfolders) or one file. Two ways to fill it:

- **Use shared files** (cloud storage): drop them into `cache/osm_roads/`, e.g.
  sv-mirror-pipeline's z6 tiles (`x=40/osm_tiles_6_40_35.parquet`, ...) or one ohsome
  extraction (`highways.parquet`). Raw ohsome files (columns `osm_type, osm_id, edit_timestamp,
  tags, geom`) are converted when they are read, every way once; with a `bbox` column (the z6
  tiles have one) only the rows near the GPS points are read. Converted roads files are read as
  they are. Do not mix the same area in both kinds of file. To convert once (faster, cut to the
  AOI):

  ```bash
  uv run gps-roads --from-file cache/osm_roads/highways.parquet --aoi $AOI   # -> cache/osm_roads/roads.parquet
  ```

  (then move the raw file out of `cache/osm_roads/`, so it is not read twice)

- **Download it** (login node, because it needs internet; a few minutes):

  ```bash
  source config.sh
  uv run gps-roads --aoi $AOI          # -> cache/osm_roads/roads.parquet
  ```

  Downloads only the z10 tiles the AOI needs (a box instead: `--bbox -71.95 41.95 -70.45
  42.90`, MAPC with margin). Responses are saved in `cache/ohsome_z10/`, so after an
  error (network, quota) just run it again. An API key is optional (`OHSOME_KEY` in
  `config.sh`).

`gps-partition` checks that there are roads before it starts, so missing roads stop the job
at once and not after hours of partitioning.

Note: the shared MAPC extraction (`highways.parquet`) ends at the bounding box of the MAPC
boundary. The
matching tiles plus 1.5 km reach a few km beyond it, so near the MAPC edge some roads are
missing (points there may be matched worse or stay unmatched). Downloading with `--aoi`
fetches the roads with that margin.

**AOI files** in `data/aois/`:

| file | area | z12 tiles | ohsome requests |
|---|---|---|---|
| `metropolitans/mapc.geojson`: MAPC boundary | 3,524 km² | 110 | 17 |
| `metropolitans/metropolregion_rhein_neckar.geojson`: Verband Region Rhein-Neckar, its 15 districts and cities as features (Heidelberg, Mannheim, Rhein-Neckar-Kreis, Neckar-Odenwald-Kreis; Frankenthal, Landau, Ludwigshafen, Neustadt a. d. W., Speyer, Worms, Bad Dürkheim, Germersheim, Rhein-Pfalz-Kreis, Südliche Weinstraße; Kreis Bergstraße) | 5,604 km² | 185 | 24 |
| `metropolitans/greater_stockholm.geojson`: Stockholm County, 26 municipalities (officially 6,514 km² of land) | outlines also cover sea | 528 | 58 |
| `cities/mannheim.geojson`: city of Mannheim (OSM relation 62691) | 145 km² | 9 | 6 |
| `cities/uppsala.geojson`: Uppsala | 109 km² | 13 | 6 |
| `customised/mdg.geojson`: Madagascar outline (properties from the OCHA administrative boundaries) | 595,291 km² | 7,384 | 552: more than the daily ohsome quota of 250; use the z6 tiles or the Geofabrik extract instead |

Rhein-Neckar boundaries: GADM / DIVA-GIS via
[isellsoap/deutschlandGeoJSON](https://github.com/isellsoap/deutschlandGeoJSON) (archived; older
and simplified, precise enough to choose ~6 km tiles; for exact official boundaries use BKG
VG250). Stockholm: municipality boundaries from Valmyndigheten via
[okfse/sweden-geojson](https://github.com/okfse/sweden-geojson), strongly simplified; they also
cover the sea between the archipelago islands, which costs nothing (tiles without GPS points are
skipped). Any other area: any polygon GeoJSON, e.g. drawn on
[geojson.io](https://geojson.io).

If the ohsome API cannot be reached from MIT, use the fallback with the Geofabrik extract
(same output):

```bash
wget https://download.geofabrik.de/north-america/us/massachusetts-latest.osm.pbf
uv sync --extra geofabrik
uv run --extra geofabrik gps-roads-geofabrik massachusetts-latest.osm.pbf   # -> cache/osm_roads/roads.parquet
```

**4. Prepare** (one node; a few hours for 4B points, an estimate; needs scratch space for about
3x the GPS data):

```bash
sbatch slurm/prepare.sbatch
```

The log `logs/gps-prepare_<job>.out` shows the number of points, tiles and chunks (with an
AOI: how many points were left out), and warns if points lie outside the downloaded roads.

**5. Pilot** (a few chunks, to measure speed and memory before the full run):

```bash
salloc --partition=mit_normal --cpus-per-task=8 --mem=48G --time=1:00:00
source config.sh
uv run --no-sync gps-match $WORK --task-id 0 --n-tasks 1000 --workers 8
```

Each line shows a chunk's points per second. Check memory with `seff` / `sstat`.
Measured on the real MAPC roads (synthetic car trips, 1 Hz, downtown Boston): **3,300–8,000
points/s per core** (densest tile slowest) and 1.4 GB per worker for a 516k-point chunk, so
about 3 GB for a 1M-point chunk. Look at some results before going on (see "Checks" below).

**6. Full run**:

```bash
sbatch slurm/match.sbatch
```

20 tasks x 32 cores = 640 cores. For 4B points (about 130–570 core-hours, estimated from the
rates above) that is **under 1 hour** once all tasks are running; queueing usually takes
longer. Each task takes every 20th chunk, biggest first. With fewer or more tasks, change
`--array=0-19` in `slurm/match.sbatch`; the number of tasks is read from Slurm.

**Timeouts, preemption, failures**: just `sbatch slurm/match.sbatch` again. Finished chunks are
skipped (outputs are written as complete files only). `mit_preemptable` gives more cores and
works the same way. A failed chunk is reported as `FAILED` in the log and retried by the
next submission.

Progress: `ls $WORK/matches/*/ | wc -l` vs. the number of chunks in the prepare log.

**7. Export** (when every chunk is matched; `gps-export` refuses otherwise):

```bash
sbatch slurm/export.sbatch       # -> $OUTPUT: every GPS row with its matches
```

## Memory

| | RAM |
|---|---|
| roads of one tile (+1.5 km), about 50k ways, as the matcher's graph (~117k edges) | ~0.4 GB |
| one worker matching a 1M-point chunk (roads, graph, points, candidates) | ~3 GB |
| `slurm/match.sbatch`: 32 workers | ~100 GB of the 180 GB asked for |
| all MAPC roads (532k ways) loaded, as in `gps-partition` | 0.7 GB |
| all MAPC roads as one graph (1.13M edges, 0.86M nodes) - not used, tiles are faster | ~2 GB |

The points, not the roads, take most of the memory. A smaller `--chunk-points` in
`gps-partition` lowers the memory per worker.

## Checks

```sql
-- duckdb
SELECT osm_match_method, osm_travel_mode, count(*), median(osm_distance_m), median(osm_speed_kmh)
FROM read_parquet('cache/output/madagascar_matched.parquet') GROUP BY ALL ORDER BY 3 DESC;
```

Look at it in QGIS: open the output (GeoParquet, `osm_geometry`) next to the GPS input.

## Tuning for GPS data (please read)

The matcher was built for street-level imagery: 1–2 s sampling, a few metres apart. Its
constants are at the top of `src/gps_map_matching/fmm.py`:

- `MAX_GAP_S = 300`, `MAX_GAP_M = 250`: a trip is cut at larger gaps. **If your GPS is sampled
  sparsely (e.g. every 30–60 s by car, which is > 250 m), almost every point becomes its own
  "trip" and is just snapped to the nearest allowed road.** Raise `MAX_GAP_M` (e.g. to 2000)
  so trips stay connected. `DELTA_M = 1500` (the longest route searched between two
  consecutive points) must then be raised too, and `--buffer-m` of `gps-partition` with it.
- `MAX_DISTANCE_M = 30`: farther from every road, a point stays unmatched.
- The travel mode comes from speeds over 10 s windows, which needs a few points per trip.
- The road graph is undirected: one-way streets are not respected.

Check the sampling interval of your data before the full run and set these after the pilot.

## Tested

`tests/` has the FMM logic tests (`uv run pytest tests -v -s`) and an experiment on the real
MAPC roads with simulated GPS (`tests/experiment_real_roads.py`); results and what they show
are in [tests/README.md](tests/README.md).


- Road conversion: on real ohsome API output (a slice of sv-mirror-pipeline's Moscow road file,
  200,000 ways): de-duplicated, non-roads dropped, read correctly by the matcher's access rules.
- Download: against a local stand-in for the ohsome API (requests, key header, saved tiles
  skipped on rerun). **The real API could not be reached from where this was built.**
- On the real MAPC roads (`highways.parquet`, 532k roads): 1M synthetic points of car trips
  along 162 real downtown streets (1 Hz, ~4.5 m noise): 93 % on the right way, 0 % unmatched;
  the misses are mostly at the ends of a street, where the trip meets the next way.
- Whole flow on synthetic data (a road grid near Boston crossing tile borders, 45,000 points /
  300 trips at 1 Hz with 4 m noise): 99.5 % of points on the right street (the rest at
  intersections), all trips classified `car`, chunk splitting and skipping of finished chunks
  checked. Not yet run on real MAPC data or on Engaging.

## Source

`src/gps_map_matching/fmm.py` is `src/svi_road_matching/map_matching.py` from HeiGIT's internal
`svi-road-matching` repository (Rafael Troilo, Yulia Grinblat (original algorithm)), code
unchanged. Unlike sv-mirror-pipeline's `fmm`, it does not use the camera heading (the helpers
are there but not wired in); GPS data has no camera heading, so this does not matter here.
The ohsome request follows sv-mirror-pipeline (`defs/resources.py`,
`OhsomeApiResource.extract_highways`).

## Keys (`.env`)

`.env` (not in git) holds the keys, e.g. `HEIGIT_API_KEY` for the ohsome API. `gps-roads` uses
`OHSOME_KEY` or `HEIGIT_API_KEY` when one of them is set: `set -a; . ./.env; set +a` before it, or
`uv run --env-file .env gps-roads ...`. HeiGIT-internal helpers are in `internal/`, which is not
in git.

## Git: this folder and the GitHub repository

The project is published as https://github.com/solo2307/constrained_fmm. The data in `cache/`
and the keys in `.env` are not in git (`.gitignore`; only the empty `cache/` folders are kept). First time, in this folder:

```bash
git init -b main
git add .
git status                       # check: no files from cache/, .venv/ or logs/
git commit -m "GPS map matching: FMM, AOIs, local and Slurm runs"
git remote add origin https://github.com/solo2307/constrained_fmm.git
git push -u origin main
```

Later: `git add . && git commit -m "..." && git push`. On another computer (e.g. the cluster):
`git clone https://github.com/solo2307/constrained_fmm.git`, then `uv sync`, then copy the
data into `cache/` (it is not in the repository).
