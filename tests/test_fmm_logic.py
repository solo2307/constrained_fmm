"""Experiments on small synthetic road layouts: does FMM do what it should, and where does it beat
the simple baseline of snapping every point to its nearest road?

Each test builds roads and GPS trips in metres (see synthetic.py), matches them with
map_match_fmm and compares the matched way with the true way. Run: uv run pytest -v
"""
from __future__ import annotations

import subprocess
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from gps_map_matching.fmm import map_match_fmm, way_access
from synthetic import UTM, X0, Y0, nearest_road, roads, trip

X0Y0 = (X0, Y0)


def accuracy(matched, truth) -> float:
    return float(np.mean(np.asarray(matched, dtype=object) == np.asarray(truth, dtype=object)))


def test_straight_street():
    """Simplest case: noisy points along one street all land on it."""
    r = roads([("way/1", [(0, 0), (1000, 0)], "residential")])
    gps = trip([(0, 0), (1000, 0)], noise_m=5)
    m = map_match_fmm(gps, r)
    assert (m["osm_id"] == "way/1").all()
    assert (m["osm_match_method"] == "fmm").all()
    assert m["osm_distance_m"].median() < 6


def test_parallel_road_does_not_steal_points():
    """A side road 12 m from the main road, joined only at both ends. With 6 m GPS noise many
    points are closer to the side road, so nearest-road snapping flips back and forth. FMM
    keeps the trip on the main road: jumping across needs a long detour over the network."""
    r = roads([
        ("way/main", [(0, 0), (1000, 0)], "secondary"),
        ("way/side", [(0, 12), (1000, 12)], "service"),
        ("way/link_w", [(0, 0), (0, 12)], "service"),
        ("way/link_e", [(1000, 0), (1000, 12)], "service"),
    ])
    gps = pd.concat([trip([(50, 0), (950, 0)], noise_m=6, seed=s, sequence_id=f"t{s}") for s in range(10)],
                    ignore_index=True)
    fmm = map_match_fmm(gps, r)["osm_id"]
    nearest = nearest_road(gps, r)
    print(f"\nparallel road: FMM {accuracy(fmm, 'way/main'):.1%}, nearest {accuracy(nearest, 'way/main'):.1%}")
    assert accuracy(fmm, "way/main") >= 0.97
    assert accuracy(nearest, "way/main") <= 0.95  # the baseline really is fooled here


def test_bridge_overhead_is_not_entered():
    """A bridge crosses the street without a shared node (no junction). Near the crossing the
    bridge is often the nearest road; FMM never puts the trip on it, it is not reachable."""
    r = roads([
        ("way/street", [(0, 0), (1000, 0)], "residential"),
        ("way/bridge", [(500, -500), (500, 500)], "primary", {"bridge": "yes", "layer": "1"}),
    ])
    gps = pd.concat([trip([(0, 0), (1000, 0)], speed_ms=5, noise_m=5, seed=s, sequence_id=f"t{s}")
                     for s in range(20)], ignore_index=True)
    fmm = map_match_fmm(gps, r)["osm_id"]
    nearest = nearest_road(gps, r)
    print(f"\nbridge: points on the bridge - FMM {(fmm == 'way/bridge').sum()}, "
          f"nearest {(nearest == 'way/bridge').sum()}")
    assert (fmm == "way/bridge").sum() == 0
    assert (nearest == "way/bridge").sum() > 0


def test_turn_at_junction():
    """The trip turns left at a junction where a third street goes straight on. Points before
    the turn belong to the first street, after it to the second; none to the straight one."""
    r = roads([
        ("way/a", [(0, 0), (500, 0)], "residential"),
        ("way/b", [(500, 0), (500, 500)], "residential"),
        ("way/straight", [(500, 0), (1000, 0)], "residential"),
    ])
    gps = trip([(0, 0), (500, 0), (500, 500)], noise_m=5)
    truth = np.where(gps["along_m"] < 500, "way/a", "way/b")
    away = (gps["along_m"] - 500).abs() > 15  # at the junction both answers are right
    m = map_match_fmm(gps, r)["osm_id"]
    assert accuracy(m[away], truth[away]) >= 0.98
    assert (m[away] == "way/straight").sum() == 0
    # one switch a -> b, no back and forth
    seq = m[m.isin(["way/a", "way/b"])].to_numpy()
    assert (seq[1:] != seq[:-1]).sum() == 1


def test_travel_mode_walker_and_car():
    """A footway 8 m beside a motorway. A walker (4 km/h) is classified foot and only matched
    to the footway; a car (90 km/h) is classified car and never matched to the footway."""
    r = roads([
        ("way/motorway", [(0, 0), (2000, 0)], "motorway"),
        ("way/footway", [(0, 8), (2000, 8)], "footway"),
    ])
    walker = trip([(0, 8), (600, 8)], speed_ms=1.2, noise_m=4, sequence_id="walk")
    car = trip([(0, 0), (2000, 0)], speed_ms=25, noise_m=4, sequence_id="car", start="2026-06-01T09:00:00Z")
    gps = pd.concat([walker, car], ignore_index=True)
    m = map_match_fmm(gps, r)
    walk, drive = (gps["sequence_id"] == "walk").to_numpy(), (gps["sequence_id"] == "car").to_numpy()
    assert (m["osm_travel_mode"][walk] == "foot").all()
    assert (m["osm_travel_mode"][drive] == "car").all()
    assert (m["osm_id"][walk] == "way/footway").all()
    assert (m["osm_id"][drive] == "way/motorway").all()
    assert (nearest_road(walker, r) == "way/motorway").sum() > 0  # the baseline would put walkers on it



def test_car_allow_opens_tracks_and_paths():
    """A car drives on a track, 25 m beside a primary road (rural Madagascar). By default the
    track is closed to cars, so the points are pulled to the primary road; with
    car_allow=("track",) they stay on the track. motor_vehicle=no still closes a way.
    (A track with no car road in reach is matched either way: the fallback takes any road.)"""
    r = roads([
        ("way/primary", [(0, 0), (2000, 0)], "primary"),
        ("way/track", [(0, 25), (2000, 25)], "track"),
        ("way/closed", [(0, 50), (2000, 50)], "path", {"motor_vehicle": "no"}),
    ])
    car = trip([(0, 25), (2000, 25)], speed_ms=12, noise_m=4)
    assert (map_match_fmm(car, r, travel_mode="car")["osm_id"] == "way/primary").mean() > 0.9
    assert (map_match_fmm(car, r, travel_mode="car", car_allow=("track",))["osm_id"] == "way/track").all()
    assert list(way_access(r, ("track", "path"))["car"]) == [True, True, False]



def test_max_distance():
    """A car 40 m beside the only road: unmatched with the default 30 m, matched with 50 m."""
    r = roads([("way/a", [(0, 0), (2000, 0)], "primary")])
    car = trip([(0, 40), (2000, 40)], speed_ms=15, noise_m=1)
    assert map_match_fmm(car, r, travel_mode="car")["osm_id"].isna().all()
    assert (map_match_fmm(car, r, travel_mode="car", max_distance_m=50)["osm_id"] == "way/a").all()

def test_off_road_points_stay_unmatched():
    """The trip leaves the street into an area without mapped roads (a yard, a new road missing
    in OSM). Points more than 30 m from every road stay unmatched instead of being forced."""
    r = roads([("way/1", [(0, 0), (300, 0)], "residential")])
    gps = trip([(0, 0), (300, 0), (300, 200)], noise_m=3)
    m = map_match_fmm(gps, r)
    far = gps["along_m"] > 300 + 40
    on_road = gps["along_m"] < 290
    assert (m["osm_match_method"][far] == "unmatched").all()
    assert m["osm_id"][far].isna().all()
    assert (m["osm_id"][on_road] == "way/1").all()


def grid(origin=X0Y0) -> gpd.GeoDataFrame:
    ways = [(f"way/h{i}", [(0, 200 * i), (1000, 200 * i)], "residential") for i in range(6)]
    ways += [(f"way/v{j}", [(200 * j, 0), (200 * j, 1000)], "residential") for j in range(6)]
    return roads(ways, origin)


def grid_trips(n: int = 30, origin=X0Y0) -> gpd.GeoDataFrame:
    """Trips across a 1 km grid: east along a row, then north along a column."""
    rng = np.random.default_rng(1)
    parts = []
    for k in range(n):
        row, col = rng.integers(0, 4), rng.integers(1, 5)
        parts.append(trip([(0, 200 * row), (200 * col, 200 * row), (200 * col, 1000)], noise_m=5, seed=k,
                          sequence_id=f"t{k}", start=f"2026-06-01T{8 + k // 10:02d}:{(k % 10) * 5:02d}:00Z",
                          origin=origin))
    return pd.concat(parts, ignore_index=True)


def test_chunks_of_whole_trips_give_the_same_result():
    """gps-partition puts whole trips into chunks. Matching chunk by chunk must give exactly
    the same result as matching everything at once."""
    r, gps = grid(), grid_trips()
    whole = map_match_fmm(gps, r)["osm_id"]
    chunk = pd.util.hash_array(gps["sequence_id"].to_numpy(dtype=object)) % 3
    parts = pd.concat([map_match_fmm(gps[chunk == k], r)["osm_id"] for k in range(3)]).sort_index()
    pd.testing.assert_series_equal(whole, parts)


def test_pipeline_partition_and_match(tmp_path):
    """The real commands end to end (gps-partition with tiny chunks, then gps-match). The grid
    is placed so that a zoom-12 tile border runs through its middle: trips are cut there. Every
    point gets exactly one result, and nearly always the same way as matching directly."""
    border = gpd.GeoSeries(gpd.points_from_xy([-71.015625], [42.36]), crs="EPSG:4326").to_crs(UTM)
    origin = (border.x.iloc[0] - 500, border.y.iloc[0] - 500)  # tile border at x = 500 m
    r, gps = grid(origin), grid_trips(origin=origin)
    r.to_parquet(tmp_path / "roads.parquet")
    pts = pd.DataFrame({"pid": np.arange(len(gps)), "trip": gps["sequence_id"], "ts": gps["captured_at"],
                        "lon": gps.geometry.x, "lat": gps.geometry.y})
    pts.to_parquet(tmp_path / "gps.parquet")
    run = [sys.executable, "-m"]
    subprocess.run(run + ["scripts.partition_gps", str(tmp_path / "gps.parquet"), str(tmp_path),
                          "--id", "pid", "--sequence", "trip", "--time", "ts", "--chunk-points", "2000",
                          "--roads", str(tmp_path / "roads.parquet")],
                   check=True)
    subprocess.run(run + ["scripts.match_gps", str(tmp_path), "--workers", "2"], check=True)
    pts.assign(extra="kept").to_parquet(tmp_path / "gps_extra.parquet")
    subprocess.run(run + ["scripts.export_matches", str(tmp_path / "gps_extra.parquet"), str(tmp_path),
                          str(tmp_path / "out" / "matched.parquet"), "--id", "pid"], check=True)
    exported = pd.read_parquet(tmp_path / "out" / "matched.parquet").sort_values("pid").reset_index(drop=True)
    assert len(exported) == len(pts) and (exported["extra"] == "kept").all()   # every input row, its columns
    assert "lon" not in exported and "lat" not in exported                     # raw coordinates left out
    geo = gpd.read_parquet(tmp_path / "out" / "matched.parquet")              # GeoParquet, matched point
    assert geo.geometry.name == "osm_geometry" and geo.crs.equals("OGC:CRS84")
    assert exported["osm_id"].tolist() == pd.read_parquet(tmp_path / "matches").sort_values("point_id")["osm_id"].tolist()
    out = pd.read_parquet(tmp_path / "matches").sort_values("point_id").reset_index(drop=True)
    assert pd.read_parquet(tmp_path / "manifest.parquet")["tile"].nunique() >= 2  # trips really are cut
    assert out["point_id"].tolist() == pts["pid"].tolist()
    direct = map_match_fmm(gps, r)["osm_id"].to_numpy()
    same = np.mean(out["osm_id"].to_numpy(dtype=object) == direct.astype(object))
    print(f"\npipeline vs direct: {same:.1%} identical")
    assert same >= 0.98


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))


def test_match_many_chunks_per_worker_does_not_hang(tmp_path):
    """Regression: with max_tasks_per_child=20, ProcessPoolExecutor hung after 20 chunks per worker
    (Python 3.12). 2 workers, > 40 chunks must finish."""
    r, gps = grid(), grid_trips(60)
    r.to_parquet(tmp_path / "roads.parquet")
    pd.DataFrame({"pid": np.arange(len(gps)), "trip": gps["sequence_id"], "ts": gps["captured_at"],
                  "lon": gps.geometry.x, "lat": gps.geometry.y}).to_parquet(tmp_path / "gps.parquet")
    run = [sys.executable, "-m"]
    subprocess.run(run + ["scripts.partition_gps", str(tmp_path / "gps.parquet"), str(tmp_path), "--id", "pid",
                          "--sequence", "trip", "--time", "ts", "--chunk-points", "100",
                          "--roads", str(tmp_path / "roads.parquet")], check=True)
    chunks = len(pd.read_parquet(tmp_path / "manifest.parquet"))
    assert chunks > 40  # more than 2 workers x 20
    subprocess.run(run + ["scripts.match_gps", str(tmp_path), "--workers", "2", "--travel-mode", "car"],
                   check=True, timeout=120)
    assert len(list((tmp_path / "matches").glob("*/*.parquet"))) == chunks
