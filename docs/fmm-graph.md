# The road graph in FMM: this repository vs. the original fmm and fastmm

How the road graph is built and used for map matching in three implementations of FMM (Fast
Map Matching, Yang & Gidofalvi 2018):

- **this repository**: `src/gps_map_matching/fmm.py` (from HeiGIT's
  svi-road-matching / sv-mirror-pipeline), pure Python with numpy / scipy / shapely
- **fmm**: the original C++ implementation by Can Yang, with Python bindings
  ([github.com/cyang-kth/fmm](https://github.com/cyang-kth/fmm))
- **fastmm**: a newer Python package based on fmm, by kodonnell
  ([pypi.org/project/fastmm](https://pypi.org/project/fastmm/))

## Summary

| | this repository | fmm (original) | fastmm |
|---|---|---|---|
| Network input | road lines (GeoParquet from ohsome); **no node ids** | edge file (shapefile / GeoPackage / OSM) with `id`, `source`, `target` | edges added in Python: `add_edge(id, source, target, geom)` |
| How junctions are found | **geometry**: vertices shared by 2+ roads (rounded to 1 cm) | given by `source` / `target` node ids | given by node ids (64-bit, OSM ids) |
| Direction | **undirected**: one-way streets are ignored | **directed**: two-way roads are two opposite edges | **directed**: one edge per direction |
| Graph data structure | `scipy.sparse.csr_matrix` (adjacency matrix) | Boost Graph Library | C++, no listed dependencies |
| Shortest paths | **on the fly**: bounded Dijkstra (`scipy.sparse.csgraph.dijkstra`) per chunk, ≤ 1,500 m | **precomputed UBODT** table, ≤ Δ | **precomputed UBODT**, cached on disk |
| Graph lifetime | rebuilt for every chunk (one z12 tile + 1.5 km) | built once for the whole network | built once, UBODT cached |
| Transition probability | `min(d, l) / max(d, l)` | the same (paper, Eq. 10) | the same (SHORTEST); a time version (FASTEST) |
| Emission | Gaussian on the distance, σ = 10 m | Gaussian, σ = `gps_error` | Gaussian, σ = `gps_error` |
| Candidates | 8 nearest edges within 50 m | `k` nearest within `radius` (defaults 8, 300) | `max_candidates`, `candidate_search_radius` |
| Extras | travel mode (foot / bike / car) and access rules, camera heading, pedestrian smoothing, unmatched > 30 m | reverse-movement penalty; STMATCH variant without precomputation | trajectory splitting, time interpolation, `reverse_tolerance`; STMATCH removed |

## 1. How the graph is built here

Code: `split_at_junctions` and `_graph` in `src/gps_map_matching/fmm.py`.

**Junctions from geometry.** The roads come from ohsome as lines without OSM node ids. A
junction is a vertex used by two or more roads. All coordinates are projected to UTM metres
and rounded to 1 cm, then counted:

```python
coords = [(round(x, 2), round(y, 2)) for x, y in line.coords]
for key in set(coords):
    counts[key] = counts.get(key, 0) + 1     # number of roads using this vertex
```

Two OSM streets that meet share a node, so they have exactly the same coordinate. A bridge
over a street shares no node, so it is not connected. That is correct.

**Edges.** Every road is cut at its junctions and at its end into edges (polylines from junction
to junction). Each edge keeps the OSM way it came from (`edge_road`), so the result is reported
per OSM way.

```
        B           C
        |           |
A  o----x-----------x----o        A becomes 3 edges: o-x, x-x, x-o
        |           |             B and C become 2 edges each
```

**Nodes and matrix.** Every distinct edge end gets a number (`u`, `v` per edge). `_graph` stores
the network as an N x N sparse matrix (N = number of nodes); cell `[a, b]` is the length in
metres of the edge between nodes a and b.

- **Undirected**: every edge is stored in both directions.
- Of parallel edges between the same two nodes, the shortest is kept.
- No networkx: arrays only. One tile in downtown Boston (z12 + 1.5 km) has about 57k roads,
  117k edges and 81k nodes, about 0.4 GB in memory.

**Use in matching** (`_viterbi`). For two consecutive GPS points, a candidate is a position on
an edge (edge + offset in metres from its start). The road distance from candidate i to j:

1. Dijkstra from the end nodes of i's edge to the end nodes of j's edge, bounded by
   `DELTA_M = 1500` m (farther: unreachable). All 4 end combinations (u→u, u→v, v→u, v→v),
   the shortest wins:
   ```python
   network = min(to_u + uu + from_u, to_u + uv + from_v, to_v + vu + from_u, to_v + vv + from_v)
   ```
2. On the same edge: the difference of the offsets (also backwards).
3. Transition: `tp = min(d, network) / max(d, network)`, with d the straight distance between the
   GPS points; unreachable gives log(1e-6), effectively forbidden.

Dijkstra runs once per distinct source node per block of trips, in batches. Each run returns a
dense row of N distances, so a smaller graph is faster: this is why the pipeline matches per
tile and not on the whole MAPC graph (861k nodes; a row would be 6.9 MB instead of 0.7 MB).

## 2. How the original fmm builds and uses its graph

From the paper (Yang & Gidofalvi 2018) and the repository:

**Network.** A **directed** graph G = (V, E). Nodes are intersections and dead ends. Each edge is
`(id, source, target, geometry, length)`. Movement is only allowed in the edge's direction; a
two-way road is two opposite edges. The topology comes from the input file: the program needs
the field names of edge id, source node and target node (defaults `id`, `source`, `target`).
For OSM, the example `osm_mapmatching` downloads a drivable network with osmnx and writes edges
with `fid`, `u`, `v`, two-way roads as two reverse edges:

```python
network = Network("network/edges.shp", "fid", "u", "v")
graph = NetworkGraph(network)
```

The graph is built with the Boost Graph Library; an R-tree (Boost Geometry) indexes the edges for
the candidate search.

**UBODT: the precomputation.** The key idea of FMM. Before matching, a Dijkstra bounded by Δ is
run from **every node** of the network. Every shortest path shorter than Δ becomes a row of the
Upper Bounded Origin-Destination Table:

```
(origin node, destination node, next node, next edge, previous node, distance)
```

The table is stored as a hash table keyed on (origin, destination) and written to a file once:

```python
ubodt_gen = UBODTGenAlgorithm(network, graph)
ubodt_gen.generate_ubodt("network/ubodt.txt", delta, binary=False, use_omp=True)
ubodt = UBODT.read_ubodt_csv("network/ubodt.txt")
model = FastMapMatch(network, graph, ubodt)
result = model.match_wkt(wkt, FastMapMatchConfig(k, radius, gps_error))
```

**Use in matching.** The road distance between two candidates needs one table lookup instead of
a Dijkstra (paper, Eq. 9):

- same edge and moving forward (offset_n <= offset_n+1): `offset_n+1 - offset_n`
- otherwise: `length_n - offset_n + lN(target of edge n, source of edge n+1) + offset_n+1`

Because edges are directed, the route leaves an edge at its target and enters the next edge at
its source: only driving directions that are allowed count. A pair not in the table is farther
than Δ; the paper compares variants that then run a Dijkstra, use Δ as an estimate, or leave the
gap unmatched. Transition `min(d, l) / max(d, l)` and Gaussian emission are the same as here.
A reverse-movement penalty can be added.

Reported speed (paper, single core): about 25,000–45,000 points/s after the precomputation; the
candidate search, not the routing, becomes the main cost. **STMATCH** in the same repository
skips the UBODT and routes on the fly with a speed limit, for networks too large to precompute.

## 3. fastmm

Based on fmm, with the network built in Python (no GDAL / shapefiles) and wheels for Windows,
Linux and macOS:

```python
network = Network()
network.add_edge(1234567890123, source=10, target=20, geom=[[0, 0], [100, 0]])
network.finalize()
matcher = FastMapMatch(network, TransitionMode.SHORTEST,
                       max_distance_between_candidates=300.0, cache_dir=Path("./ubodt_cache"))
result = matcher.match(trajectory, max_candidates=8, candidate_search_radius=50, gps_error=50)
```

- Directed edges with 64-bit node ids (OSM node ids fit); one edge per direction.
- The UBODT is computed from `max_distance_between_candidates` (Δ) and cached in `cache_dir`.
- `TransitionMode.FASTEST` uses travel times (edge speeds) instead of distances.
- Splits trajectories automatically at points without candidates and at long jumps;
  interpolates times; `reverse_tolerance` allows small backward movement on an edge.
- Limitations listed by the author: unmatched points are dropped rather than flagged, no
  Dijkstra fallback when the UBODT misses a pair, Δ may not be a hard limit.

## 4. Speed and accuracy: measured

`tests/benchmark_fastmm.py`, one zoom-12 tile in downtown Boston (z12 1239_1514 + 1.5 km:
56,673 roads, 19,111 of them for cars), 100 car trips routed through it **respecting one-way
streets**, 27,961 GPS points (5 m noise, one per second), one CPU core:

| | setup per tile | matching | correct | correct > 15 m from junctions |
|---|---|---|---|---|
| this repository (`map_match_fmm`, undirected, all roads, travel modes) | inside the call | **~1,400 points/s** (20 s, incl. building the graph) | 87.4 % | 97.9 % |
| fastmm, undirected (car roads only) | **~29 s** UBODT (23.7 M rows, 665 MB on disk) | **~80,000 points/s** (0.3 s) | 93.1 % | 98.2 % |
| fastmm, directed (`oneway`), `reverse_tolerance=0` (default) | ~25 s UBODT (548 MB) | ~82,000 points/s | 91.7 % | 95.8 % |
| **fastmm, directed, `reverse_tolerance=10` m** | ~25 s | ~87,000 points/s | **95.2 %** | **99.7 %** |
| fastmm, directed, `reverse_tolerance=25` m | ~25 s | ~87,000 points/s | 95.4 % | 100.0 % |

- **A directed graph helps only together with a reverse tolerance.** With 5 m GPS noise, a
  point sometimes lies a few metres behind the previous one on the same road; a directed graph
  without tolerance forbids that, so accuracy drops (95.8 %). Allowing 10–25 m of backward
  movement on the same edge gives the best result: 99.7–100 % away from junctions, 95 % overall.
  This is the "reverse tolerance" listed as a next step in sv-mirror-pipeline.
- **Matching alone, fastmm is about 50 times faster**: the UBODT turns every route length into
  a table lookup, and the C++ does the rest. This repository runs a Dijkstra per source node
  and builds the graph on every call; with large chunks (1 M points) it reaches 3,300–8,000
  points/s (main README), still 10–25 times slower.
- **The precomputation is the price**: 25–30 s and 0.5–0.7 GB of disk per dense tile, once.
  All chunks of a tile reuse it. For a 1 M-point chunk on this tile: fastmm about 30 s UBODT +
  12 s matching, this repository about 300 s.
- **For 4 B points** (rough, from these rates): fastmm about 15–20 core-hours of matching plus
  one UBODT per tile (MAPC / Rhein-Neckar: a few hundred tiles x 30 s, about 1–3 core-hours);
  this repository 130–570 core-hours. Both fit on the cluster; fastmm needs scratch space for
  the tables (hundreds of GB for hundreds of tiles if all are dense; suburban tiles are smaller).
- **Undirected, both reach about 98 % away from junctions.** Near junctions fastmm scored
  higher, but it was given only car roads, while this repository gets all roads and has to
  classify the trip itself; the near-junction "true way" is also partly a matter of metres.
- **What fastmm does not have**: travel modes and access rules (foot / bike / car), points
  marked `unmatched` (it drops them), the 30 m rule. Its Python object for the network must stay
  alive as long as the matcher: freeing it crashed the process (segmentation fault) in our
  first attempt.

## 5. What this means for MAPC

**Why on-the-fly Dijkstra here, not a UBODT.** The pipeline rebuilds a small graph per chunk
(one tile + 1.5 km) and runs on many cores; nothing has to be precomputed or shared. A UBODT for
all of MAPC with Δ = 1.5 km would have one row per node pair within 1.5 km of road distance:
861k nodes x roughly 500–2,000 reachable nodes each (dense downtown, sparse suburbs) ≈
0.4–1.7 billion rows, tens of GB. A rough estimate, not measured: workable on a large node, but
not needed for the tiled approach.

**The main difference is direction, not speed.** The original fmm and fastmm use a directed
graph; this repository does not. In the experiment on the MAPC roads (`tests/README.md`), most
FMM errors away from junctions were on the wrong one of two one-way roads (77 %), often the
other carriageway of the same street (42 %). Two ways to close that gap:

1. **Direct the graph here.** Read `oneway=*` from `osm_tags` (`yes` / `-1` / `no`), store
   one-way edges in one direction only in `_graph`, and run `dijkstra(directed=True)` with the
   4 end combinations restricted to allowed directions. Keeps everything else (travel modes,
   tiles, output) as it is. For foot and bike, one-way rules mostly do not apply, so the
   undirected graph stays for them.
2. **Use fastmm for car trips.** Build its network from the same roads: node ids from the shared
   vertices (as `split_at_junctions` finds them), two edges per two-way road. Gains the UBODT
   speed; loses the travel modes, access rules and unmatched flags of this repository, which
   would have to be added around it.

Either way, `tests/experiment_real_roads.py` measures the effect: the share of correct points
away from junctions, before and after.

## Sources

- Yang, C. & Gidofalvi, G. (2018). Fast map matching, an algorithm integrating hidden Markov
  model with precomputation. *International Journal of Geographical Information Science*
  32(3). [PDF](https://people.kth.se/%7Ecyang/bib/fmm.pdf)
- fmm repository: [github.com/cyang-kth/fmm](https://github.com/cyang-kth/fmm), documentation
  [fmm-wiki.github.io](https://fmm-wiki.github.io)
- OSM example for fmm: [cyang-kth/osm_mapmatching](https://github.imc.re/cyang-kth/osm_mapmatching)
- fastmm: [pypi.org/project/fastmm](https://pypi.org/project/fastmm/)
