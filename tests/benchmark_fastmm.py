"""Speed (and accuracy) of this repository's FMM vs fastmm, same tile, same simulated trips.

    uv run --with fastmm python tests/benchmark_fastmm.py work/roads_tiles/12_1239_1514.parquet

The roads file is one tile of gps-partition (roads_tiles/<tile>.parquet). 100 car trips are
routed inside the tile (as in experiment_real_roads.py, 5 m noise, 1 point per second) and
matched with map_match_fmm and with fastmm (network: the car roads, node ids from shared
vertices; undirected = two edges per road, directed = oneway tags). fastmm is not a
dependency of this project: `uv run --with fastmm` adds it for this run only.

The trips are routed on a directed graph (car_directions in experiment_real_roads.py): they
respect one-way streets, so the directed matcher can be scored fairly; the same rule gives
fastmm's directed network.
"""
import sys, time, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import geopandas as gpd, numpy as np, pandas as pd, shapely
import fastmm
from gps_map_matching.fmm import map_match_fmm
from gps_map_matching.fmm import split_at_junctions, way_access
from gps_map_matching.tiles import tile_bounds
import experiment_real_roads as ex

path = Path(sys.argv[1])
_, tx, ty = (int(v) for v in path.stem.split("_"))
roads = gpd.read_parquet(path).reset_index(drop=True)
box = gpd.GeoSeries([shapely.box(*tile_bounds(tx, ty, 12))], crs=4326).iloc[0]
UTM = gpd.GeoSeries([box], crs=4326).estimate_utm_crs()
ex.UTM = UTM
car = roads[way_access(roads)["car"]].reset_index(drop=True)
inside = car[car.intersects(box)].reset_index(drop=True)
rng = np.random.default_rng(0)
graph, best, edges, edge_road, u = ex.routing_graph(inside, directed=True)
routes = ex.make_routes(graph, best, edges, edge_road, u, inside["osm_id"].to_numpy(), 100, rng)
gps = ex.simulate(routes, 10.0, 1.0, 5.0, rng).to_crs(4326)
truth = gps["truth"].to_numpy(dtype=object)
away = (gps["to_junction_m"] > 15).to_numpy()
print(f"tile roads {len(roads):,} (car {len(car):,}); {len(routes)} trips, {len(gps):,} points")

def score(name, matched, seconds, setup=None):
    matched = np.asarray(matched, dtype=object)
    ok = matched == truth
    s = f"{name:<34} {len(gps)/seconds:>8,.0f} points/s matching ({seconds:5.1f} s)"
    if setup is not None:
        s += f"  + setup {setup:5.1f} s"
    s += f" | correct {ok.mean():6.1%}, away from junctions {ok[away].mean():6.1%}, unmatched {np.mean([m is None for m in matched]):5.1%}"
    print(s, flush=True)

# --- this repository (graph built inside, per call, from all roads of the tile) ----------
t = time.time(); m = map_match_fmm(gps, roads); sec = time.time() - t
score("this repo (map_match_fmm)", m["osm_id"].astype(object).where(m["osm_id"].notna(), None), sec)

# --- fastmm: network from the same car roads, node ids from shared vertices ------------
lines = car.geometry.to_crs(UTM).values
E, E_road, starts, ends = split_at_junctions(lines)
node = {}
src = [node.setdefault(k, len(node)) for k in starts]
dst = [node.setdefault(k, len(node)) for k in ends]
car_fwd, car_bwd = ex.car_directions(car)
osm = car["osm_id"].to_numpy()

def build(directed: bool):
    t0 = time.time()
    net = fastmm.Network(); eid_road = {}
    eid = 1
    for i, g in enumerate(E):
        coords = [tuple(c) for c in g.coords]
        if src[i] == dst[i]:
            continue  # closed loop
        fwd = car_fwd[E_road[i]] or not directed
        bwd = car_bwd[E_road[i]] or not directed
        dirs = ([(src[i], dst[i], coords)] if fwd else []) + ([(dst[i], src[i], coords[::-1])] if bwd else [])
        for a, b, c in dirs:
            net.add_edge(eid, source=a + 1, target=b + 1, geom=c); eid_road[eid] = osm[E_road[i]]; eid += 1
    net.finalize()
    t1 = time.time()
    cache = Path("ubodt_cache_benchmark"); shutil.rmtree(cache, ignore_errors=True)
    mm = fastmm.FastMapMatch(net, fastmm.TransitionMode.SHORTEST, max_distance_between_candidates=1500.0, cache_dir=cache)
    t2 = time.time()
    size = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) / 1e6
    print(f"  fastmm {'directed' if directed else 'undirected'}: {eid:,} edges, {net.get_node_count():,} nodes; "
          f"network {t1-t0:.1f} s, UBODT {t2-t1:.1f} s, {size:,.0f} MB on disk", flush=True)
    return (mm, net), eid_road, t2 - t0  # keep net alive: the matcher only points to it

pts_utm = gps.to_crs(UTM)
xy = np.c_[pts_utm.geometry.x, pts_utm.geometry.y]
trip_idx = [np.flatnonzero(gps["sequence_id"].to_numpy() == s) for s in pd.unique(gps["sequence_id"])]

RUNS = [(False, 0.0), (True, 0.0), (True, 10.0), (True, 25.0)]  # (directed, reverse_tolerance m)
built = {}
for directed, reverse_tol in RUNS:
    if directed not in built:
        built[directed] = build(directed)
    (mm, net), eid_road, setup = built[directed]
    out = np.full(len(gps), None, dtype=object)
    t = time.time()
    for idx in trip_idx:
        traj = fastmm.Trajectory.from_xy_tuples([(float(x), float(y)) for x, y in xy[idx]])
        res = mm.match(traj, max_candidates=8, candidate_search_radius=50.0, gps_error=10.0,
                       reverse_tolerance=reverse_tol)
        for sub in res.subtrajectories:
            if sub.error_code != fastmm.MatchErrorCode.SUCCESS:
                continue
            segs = sub.segments
            for k, seg in enumerate(segs):
                out[idx[sub.start_index + k]] = eid_road[seg.edges[0].edge_id]
            if segs:
                out[idx[sub.start_index + len(segs)]] = eid_road[segs[-1].edges[-1].edge_id]
    sec = time.time() - t
    score(f"fastmm ({'directed' if directed else 'undirected'}, reverse {reverse_tol:g} m)", out, sec, setup)
