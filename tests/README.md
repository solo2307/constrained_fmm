# Tests and experiments: does the FMM logic work?

Two parts:

- `test_fmm_logic.py`: small synthetic road layouts, one behaviour per test, compared with the
  baseline "snap every point to its nearest road". Fast (seconds), run with pytest.
- `experiment_real_roads.py`: car trips routed through the real MAPC network, simulated GPS
  with different noise and sampling intervals, FMM vs. baselines. Minutes; writes a table and a
  GeoPackage for QGIS.

- `test_aoi.py`: the area of interest (GeoJSON) limits tiles, roads and points.
- `test_osm_roads.py`: roads in `cache/osm_roads/`: one file or a folder of z6 tiles (only rows
  near the points, every way once), converted or raw ohsome; missing roads stop `gps-partition`
  before any partitioning.
- `test_fmm_logic.py` also covers: `--travel-mode car` / `off`, the export (`gps-export`), and
  that `gps-match` does not hang with many chunks per worker.
- `benchmark_fastmm.py`: speed (and accuracy) against the fastmm package on one tile; results
  in [docs/fmm-graph.md](../docs/fmm-graph.md#4-speed-and-accuracy-measured).

`synthetic.py` holds the helpers (roads and trips in metres near Boston, nearest-road baseline).

## 1. Logic tests

```bash
uv run pytest tests -v -s        # -s prints the FMM vs nearest numbers
```

| test | what it shows | result |
|---|---|---|
| `test_straight_street` | noisy points along one street all land on it | |
| `test_parallel_road_does_not_steal_points` | a side road 12 m away, joined only at the ends: nearest-road snapping flips to it, FMM stays (jumping across needs a long network detour) | FMM 100 %, nearest 85 % |
| `test_bridge_overhead_is_not_entered` | a bridge crossing the street without a junction is never entered (not reachable over the network) | points on the bridge: FMM 0, nearest 33 |
| `test_turn_at_junction` | a turn is followed; the street going straight on is not used; exactly one switch | |
| `test_travel_mode_walker_and_car` | a walker is classified `foot` and kept off the motorway beside the footway; a car is `car` and kept off the footway | |
| `test_off_road_points_stay_unmatched` | points > 30 m from every road stay unmatched, not forced onto a road | |
| `test_chunks_of_whole_trips_give_the_same_result` | matching chunk by chunk (whole trips, as `gps-partition` does) = matching all at once | identical |
| `test_pipeline_partition_and_match` | `gps-partition` + `gps-match` end to end on a grid cut by tile borders: every point exactly once, same result as matching directly | 100 % identical |

## 2. Experiment on the real roads

```bash
uv run python tests/experiment_real_roads.py data/osm_roads/highways.parquet
```

Options: `--routes 100`, `--noise 3 5 10 15` (metres), `--interval 1 5 15 30` (seconds),
`--speed 10` (m/s), `--bbox W S E N` (default downtown Boston / Back Bay / Cambridge).
Accepts the raw ohsome file or `data/osm_roads/roads.parquet` from `gps-roads`.

How it works:

1. the car roads inside the box become a routing graph (split at junctions)
2. random car trips: shortest paths of 1–4 km between random junctions, so each trip follows
   many streets (OSM ways) and turns; the true way of every GPS point is known
3. GPS points every `interval` seconds, with Gaussian noise
4. matched with FMM (all roads within 1.5 km, as in the pipeline) and two baselines: the
   nearest road a car may use, and the nearest road of any kind

Output in `tests/experiment_output/`: `results.csv` (one row per noise x interval) and
`points.gpkg` (layer `points`: true way, FMM, baselines, `fmm_ok`; layer `routes`) for QGIS.

"Correct" means the exact OSM way. Within a few metres of a junction both ways are plausible,
so the table also gives the accuracy more than 15 m away from junctions.

Results (100 routes, 266 km, downtown Boston, 10 m/s = 36 km/h, seed 0):

| noise (σ) | every | spacing | FMM | FMM, > 15 m from junctions | nearest car road | nearest car road, > 15 m | nearest road (any) |
|---|---|---|---|---|---|---|---|
| 3 m | 1 s | 10 m | **94.1 %** | 99.8 % | 88.3 % | 95.2 % | 72.0 % |
| 3 m | 5 s | 50 m | **95.5 %** | 99.7 % | 88.5 % | 95.3 % | 72.0 % |
| 3 m | 15 s | 150 m | **92.6 %** | 99.3 % | 87.8 % | 95.3 % | 69.5 % |
| 3 m | 30 s | 300 m | **87.0 %** | 95.0 % | 87.3 % | 95.5 % | 70.8 % |
| 5 m | 1 s | 10 m | **86.4 %** | 97.9 % | 80.2 % | 90.1 % | 51.8 % |
| 5 m | 5 s | 50 m | **89.3 %** | 98.1 % | 80.3 % | 90.5 % | 51.7 % |
| 5 m | 15 s | 150 m | **87.0 %** | 96.8 % | 81.2 % | 91.5 % | 52.5 % |
| 5 m | 30 s | 300 m | **80.9 %** | 90.2 % | 80.7 % | 90.7 % | 54.1 % |
| 10 m | 1 s | 10 m | **68.9 %** | 84.1 % | 64.6 % | 77.0 % | 28.5 % |
| 10 m | 5 s | 50 m | **74.9 %** | 88.8 % | 64.1 % | 76.3 % | 29.2 % |
| 10 m | 15 s | 150 m | **69.8 %** | 85.6 % | 63.7 % | 78.3 % | 28.7 % |
| 10 m | 30 s | 300 m | **62.5 %** | 74.8 % | 63.1 % | 75.7 % | 28.6 % |
| 15 m | 1 s | 10 m | **54.8 %** | 67.4 % | 52.1 % | 63.5 % | 18.7 % |
| 15 m | 5 s | 50 m | **59.8 %** | 71.5 % | 51.6 % | 61.5 % | 18.8 % |
| 15 m | 15 s | 150 m | **57.3 %** | 71.7 % | 51.6 % | 64.3 % | 19.0 % |
| 15 m | 30 s | 300 m | **49.7 %** | 63.9 % | 50.3 % | 64.5 % | 18.7 % |

Unmatched by FMM: 0–1 %. Trips classified `car`: 100 %, 92–97 % at 30 s.

What it shows:

- **FMM beats both baselines up to 15 s between points** (150 m at 36 km/h): 3–11 points
  more correct than the nearest car road, and 99.3–99.8 % correct away from junctions at
  3 m noise.
- **The travel mode matters a lot downtown**: the nearest road of any kind is only 19–72 %
  correct, because sidewalks are mapped as separate footways next to the street. FMM's
  `car` classification keeps car trips off them.
- **At 30 s between points (300 m), FMM is no better than the nearest car road.** The trip is
  cut at every gap > 250 m (`MAX_GAP_M`), so every point is matched alone, without the path.
  For sparse GPS raise `MAX_GAP_M` and `DELTA_M` (see the main README) and run this
  experiment again with `--interval 30` to check the effect.
- **Where FMM errs** (checked at 5 m noise, 1 s): 92 % of the wrong points are within 15 m of
  a junction, where the "true" way is a matter of metres (ways are short downtown: 35 OSM
  ways per 2.7 km route). Of the wrong points farther from junctions, 77 % are on one one-way
  road instead of another, 42 % on the other carriageway of the same street (both one-way,
  same name). The matcher's graph is undirected, so it cannot use the driving direction:
  a directed graph is the next accuracy step (also listed in sv-mirror-pipeline).
- **Large noise (10–15 m) is hard downtown**: with short ways and close parallel roads, all
  methods drop; FMM stays ahead of the nearest car road by 3–11 points up to 15 s.
- Points per second here include building the graph of all 43k roads for a few thousand
  points; the speed of the real run is measured in the main README (3,300–8,000 points/s).
