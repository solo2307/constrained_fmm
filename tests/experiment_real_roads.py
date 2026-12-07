"""Experiment on the real MAPC road network: route car trips through it, simulate GPS, map-match.

    uv run python tests/experiment_real_roads.py data/osm_roads/highways.parquet
    uv run python tests/experiment_real_roads.py data/osm_roads/roads.parquet --routes 200 --noise 5 10 --interval 1 10

1. the car roads inside --bbox (default: downtown Boston / Back Bay / Cambridge) become a
   routing graph (split at junctions, like the matcher does)
2. --routes random car trips: shortest paths of 1-4 km between random junctions, so a trip
   follows several streets and turns at junctions; for every GPS point the true way is known
3. GPS points every --interval seconds at --speed m/s, with Gaussian --noise (metres)
4. each combination of noise x interval is matched with FMM (map_match_fmm, all roads within
   1.5 km, as in the pipeline) and with two baselines without a model: "nearest road a car may
   use" and "nearest road" (any, within 30 m)

Writes to --out (default tests/experiment_output/):
    results.csv     one row per noise x interval: accuracy of FMM and the baselines, also away from
                    junctions (> 15 m), unmatched share, trips classified car
    points.gpkg     the points of one combination (--map-noise / --map-interval) with true, FMM
                    and baseline ways (layer "points") and the true routes (layer "routes"), for QGIS
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from gps_map_matching.osm_roads import load_roads
from gps_map_matching.fmm import map_match_fmm
from gps_map_matching.fmm import split_at_junctions, way_access

UTM = "EPSG:32619"  # set from --bbox in main()
DOWNTOWN = (-71.10, 42.340, -71.04, 42.375)


def car_directions(roads: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(forward allowed, backward allowed) per road for cars, relative to the way's node order:
    oneway=yes/true/1 forward only, oneway=-1 backward only; roundabouts and motorways (+ links)
    one-way unless tagged otherwise, as routers (openrouteservice, OSRM) treat them."""
    tags = [json.loads(t) if isinstance(t, str) and t else (t or {}) for t in roads["osm_tags"]]
    oneway = np.array([str(t.get("oneway", "")).lower() for t in tags])
    implied = np.array([t.get("junction") in ("roundabout", "circular")
                        or t.get("highway") in ("motorway", "motorway_link") for t in tags])
    forward_only = np.isin(oneway, ["yes", "true", "1"]) | (implied & ~np.isin(oneway, ["no", "-1"]))
    backward_only = oneway == "-1"
    return ~backward_only, ~forward_only


def routing_graph(car_roads: gpd.GeoDataFrame, directed: bool = False):
    """Routing graph of the car roads; directed=True: one-way streets in their direction only."""
    lines = car_roads.geometry.to_crs(UTM).values
    edges, edge_road, starts, ends = split_at_junctions(lines)
    node_id: dict = {}
    u = np.array([node_id.setdefault(k, len(node_id)) for k in starts])
    v = np.array([node_id.setdefault(k, len(node_id)) for k in ends])
    length = shapely.length(edges)
    fwd, bwd = car_directions(car_roads) if directed else (np.ones(len(car_roads), bool),) * 2
    best: dict[tuple[int, int], int] = {}  # (from node, to node) -> shortest edge allowed that way
    for e in np.argsort(length):
        if directed:
            if fwd[edge_road[e]]:
                best.setdefault((u[e], v[e]), int(e))
            if bwd[edge_road[e]]:
                best.setdefault((v[e], u[e]), int(e))
        else:
            best.setdefault((min(u[e], v[e]), max(u[e], v[e])), int(e))
    keys = np.array(list(best.keys()))
    w = length[list(best.values())]
    if directed:
        graph = csr_matrix((w, (keys[:, 0], keys[:, 1])), shape=(len(node_id), len(node_id)))
    else:
        graph = csr_matrix((np.r_[w, w], (np.r_[keys[:, 0], keys[:, 1]], np.r_[keys[:, 1], keys[:, 0]])),
                           shape=(len(node_id), len(node_id)))
    graph.directed_routing = directed
    return graph, best, edges, edge_road, u


def make_routes(graph, best, edges, edge_road, u, osm_ids, n: int, rng) -> list[list[tuple]]:
    """Each route: list of (edge geometry in driving direction, osm_id)."""
    directed = getattr(graph, "directed_routing", False)
    routes, tries = [], 0
    while len(routes) < n and tries < n * 50:
        tries += 1
        src = int(rng.integers(graph.shape[0]))
        dist, pred = dijkstra(graph, directed=directed, indices=src, limit=4000, return_predecessors=True)
        ok = np.flatnonzero((dist > 1000) & (dist < 4000))
        if not len(ok):
            continue
        node, path = int(rng.choice(ok)), []
        while node != src:
            path.append(node)
            node = int(pred[node])
        nodes = [src] + path[::-1]
        route = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            e = best[(a, b)] if directed else best[(min(a, b), max(a, b))]
            geom = edges[e] if u[e] == a else shapely.reverse(edges[e])
            route.append((geom, osm_ids[edge_road[e]]))
        routes.append(route)
    return routes


def simulate(routes, speed: float, interval: float, noise: float, rng) -> gpd.GeoDataFrame:
    rows = []
    for k, route in enumerate(routes):
        lengths = np.array([g.length for g, _ in route])
        bounds = np.r_[0, np.cumsum(lengths)]
        s = np.arange(0, bounds[-1], speed * interval)
        seg = np.clip(np.searchsorted(bounds, s, side="right") - 1, 0, len(route) - 1)
        pts = shapely.line_interpolate_point([route[i][0] for i in seg], s - bounds[seg])
        to_junction = np.minimum(s - bounds[seg], bounds[seg + 1] - s)
        start = pd.Timestamp("2026-06-01T08:00:00Z") + pd.Timedelta(hours=k)
        rows.append(pd.DataFrame({
            "sequence_id": f"r{k}", "captured_at": start + pd.to_timedelta(np.arange(len(s)) * interval, unit="s"),
            "truth": [route[i][1] for i in seg], "to_junction_m": to_junction,
            "x": shapely.get_x(pts) + rng.normal(0, noise, len(s)),
            "y": shapely.get_y(pts) + rng.normal(0, noise, len(s))}))
    df = pd.concat(rows, ignore_index=True)
    return gpd.GeoDataFrame(df.drop(columns=["x", "y"]), geometry=gpd.points_from_xy(df.x, df.y), crs=UTM)


def nearest(points: gpd.GeoDataFrame, roads: gpd.GeoDataFrame, max_m: float = 30.0) -> np.ndarray:
    idx, d = shapely.STRtree(roads.geometry.to_crs(UTM).values).query_nearest(
        points.geometry.to_crs(UTM).values, all_matches=False, return_distance=True)
    out = np.full(len(points), None, dtype=object)
    out[idx[0][d <= max_m]] = roads["osm_id"].to_numpy()[idx[1][d <= max_m]]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("roads", type=Path, help="roads.parquet (gps-roads) or a raw ohsome extraction")
    p.add_argument("--bbox", type=float, nargs=4, default=DOWNTOWN, metavar=("W", "S", "E", "N"))
    p.add_argument("--routes", type=int, default=100)
    p.add_argument("--speed", type=float, default=10.0, help="m/s (10 = 36 km/h)")
    p.add_argument("--noise", type=float, nargs="+", default=[3, 5, 10, 15], help="GPS noise, metres (sigma)")
    p.add_argument("--interval", type=float, nargs="+", default=[1, 5, 15, 30], help="seconds between points")
    p.add_argument("--map-noise", type=float, default=5)
    p.add_argument("--map-interval", type=float, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "experiment_output")
    a = p.parse_args()

    global UTM
    UTM = gpd.GeoSeries([shapely.box(*a.bbox)], crs="EPSG:4326").estimate_utm_crs()
    rng = np.random.default_rng(a.seed)
    roads = load_roads(a.roads)
    box = gpd.GeoSeries([shapely.box(*a.bbox)], crs="EPSG:4326")
    match_roads = roads[roads.intersects(box.to_crs(UTM).buffer(1500).to_crs("EPSG:4326").iloc[0])].reset_index(drop=True)
    inside = match_roads[match_roads.intersects(box.iloc[0])]
    car = inside[way_access(inside)["car"]].reset_index(drop=True)
    match_car = match_roads[way_access(match_roads)["car"]].reset_index(drop=True)
    graph, best, edges, edge_road, u = routing_graph(car)
    routes = make_routes(graph, best, edges, edge_road, u, car["osm_id"].to_numpy(), a.routes, rng)
    km = sum(g.length for r in routes for g, _ in r) / 1000
    print(f"{len(match_roads):,} roads for matching, {len(car):,} car roads in the box; "
          f"{len(routes)} routes, {km:.0f} km, {np.mean([len({o for _, o in r}) for r in routes]):.1f} ways per route")

    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for noise in a.noise:
        for interval in a.interval:
            gps = simulate(routes, a.speed, interval, noise, rng)
            start = time.time()
            m = map_match_fmm(gps, match_roads)
            seconds = time.time() - start
            fmm = m["osm_id"].astype(object).where(m["osm_id"].notna(), None).to_numpy()
            near, near_car = nearest(gps, match_roads), nearest(gps, match_car)
            truth, away = gps["truth"].to_numpy(dtype=object), (gps["to_junction_m"] > 15).to_numpy()
            row = {"noise_m": noise, "interval_s": interval, "spacing_m": a.speed * interval, "points": len(gps),
                   "fmm_correct": np.mean(fmm == truth), "nearest_car_correct": np.mean(near_car == truth),
                   "nearest_correct": np.mean(near == truth),
                   "fmm_correct_away_from_junctions": np.mean(fmm[away] == truth[away]),
                   "nearest_car_correct_away_from_junctions": np.mean(near_car[away] == truth[away]),
                   "nearest_correct_away_from_junctions": np.mean(near[away] == truth[away]),
                   "fmm_unmatched": float((m["osm_match_method"] == "unmatched").mean()),
                   "trips_classified_car": float((m.groupby(gps["sequence_id"])["osm_travel_mode"].first() == "car").mean()),
                   "points_per_s": len(gps) / seconds}
            results.append(row)
            print(f"noise {noise:>4.0f} m, every {interval:>4.0f} s ({row['spacing_m']:>4.0f} m): "
                  f"FMM {row['fmm_correct']:6.1%} (away from junctions {row['fmm_correct_away_from_junctions']:6.1%})  "
                  f"nearest car road {row['nearest_car_correct']:6.1%} ({row['nearest_car_correct_away_from_junctions']:6.1%})  "
                  f"nearest {row['nearest_correct']:6.1%}  "
                  f"unmatched {row['fmm_unmatched']:5.1%}  car {row['trips_classified_car']:5.0%}  "
                  f"{row['points_per_s']:,.0f} pts/s", flush=True)
            if noise == a.map_noise and interval == a.map_interval:
                out = gps.to_crs("EPSG:4326").assign(fmm=fmm, nearest_car=near_car, nearest=near, fmm_ok=fmm == truth,
                                                     nearest_car_ok=near_car == truth, nearest_ok=near == truth,
                                                     fmm_distance_m=m["osm_distance_m"].to_numpy())
                out.to_file(a.out / "points.gpkg", layer="points")
                lines = [shapely.line_merge(shapely.multilinestrings([g for g, _ in r])) for r in routes]
                gpd.GeoDataFrame({"route": [f"r{k}" for k in range(len(routes))]}, geometry=lines, crs=UTM) \
                    .to_crs("EPSG:4326").to_file(a.out / "points.gpkg", layer="routes")
    pd.DataFrame(results).to_csv(a.out / "results.csv", index=False)
    print(f"-> {a.out / 'results.csv'}, {a.out / 'points.gpkg'}")


if __name__ == "__main__":
    main()
