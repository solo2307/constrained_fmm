"""Roads in cache/osm_roads/: a file or a folder (z6 tiles), converted or raw ohsome; missing roads stop early."""
from __future__ import annotations

import subprocess
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from gps_map_matching.osm_roads import DEFAULT_ROADS, load_roads


def raw_ohsome(path):
    """Like a shared ohsome extraction (highways.parquet): one road, one construction site."""
    pd.DataFrame({
        "osm_type": ["way", "way"], "osm_id": [1, 2],
        "edit_timestamp": pd.to_datetime(["2026-01-01", "2026-01-01"], utc=True),
        "tags": [[("highway", "residential"), ("oneway", "yes")], [("highway", "construction")]],
        "geom": shapely.to_wkb([shapely.LineString([(-71.06, 42.35), (-71.05, 42.35)]),
                                shapely.LineString([(-71.06, 42.36), (-71.05, 42.36)])]),
        "clipped": [False, False]}).to_parquet(path)


def test_default_place():
    assert DEFAULT_ROADS.as_posix() == "cache/osm_roads"


def test_load_raw_and_converted(tmp_path):
    raw_ohsome(tmp_path / "highways.parquet")
    roads = load_roads(tmp_path / "highways.parquet")  # raw: converted on the fly
    assert roads["osm_id"].tolist() == ["way/1"] and roads.crs.to_epsg() == 4326
    roads.to_parquet(tmp_path / "roads.parquet")
    again = load_roads(tmp_path / "roads.parquet")  # converted: read as it is
    assert again["osm_id"].tolist() == ["way/1"]


def test_missing_roads_stop_before_partitioning(tmp_path):
    pd.DataFrame({"pid": [1], "trip": ["t"], "ts": pd.to_datetime(["2026-06-01"], utc=True),
                  "lon": [-71.06], "lat": [42.35]}).to_parquet(tmp_path / "gps.parquet")
    run = subprocess.run([sys.executable, "-m", "scripts.partition_gps", str(tmp_path / "gps.parquet"),
                          str(tmp_path / "work"), "--id", "pid", "--sequence", "trip", "--time", "ts",
                          "--roads", str(tmp_path / "missing.parquet")], capture_output=True, text=True)
    assert run.returncode != 0 and "no roads in" in run.stderr
    assert not (tmp_path / "work" / "chunks").exists()  # nothing was partitioned


def test_partition_reads_raw_ohsome_roads(tmp_path):
    raw_ohsome(tmp_path / "highways.parquet")
    pts = pd.DataFrame({"pid": np.arange(20), "trip": "t",
                        "ts": pd.date_range("2026-06-01", periods=20, freq="s", tz="UTC"),
                        "lon": np.linspace(-71.059, -71.051, 20), "lat": 42.35})
    pts.to_parquet(tmp_path / "gps.parquet")
    subprocess.run([sys.executable, "-m", "scripts.partition_gps", str(tmp_path / "gps.parquet"),
                    str(tmp_path / "work"), "--id", "pid", "--sequence", "trip", "--time", "ts",
                    "--roads", str(tmp_path / "highways.parquet")], check=True)
    tiles = list((tmp_path / "work" / "roads_tiles").glob("*.parquet"))
    assert tiles and gpd.read_parquet(tiles[0])["osm_id"].tolist() == ["way/1"]


def z6_like_tile(path, rows):
    """Rows as in sv-mirror-pipeline's z6 files: a way repeated per z10 row, with a bbox struct."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    lines = [shapely.LineString(c) for _, c, _ in rows]
    table = pa.table({
        "osm_type": ["way"] * len(rows), "osm_id": pa.array([i for i, _, _ in rows], pa.int64()),
        "edit_timestamp": pa.array([pd.Timestamp("2026-01-01", tz="UTC")] * len(rows), pa.timestamp("us", tz="UTC")),
        "tags": pa.array([[("highway", h)] for *_, h in rows], pa.map_(pa.string(), pa.string())),
        "bbox": pa.array([dict(zip(["xmin", "ymin", "xmax", "ymax"], ln.bounds)) for ln in lines],
                         pa.struct([("xmin", pa.float64()), ("xmax", pa.float64()), ("ymin", pa.float64()), ("ymax", pa.float64())])),
        "geom": shapely.to_wkb(lines)})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def test_folder_of_z6_tiles_area_and_duplicates(tmp_path):
    near = [(-71.06, 42.35), (-71.05, 42.35)]
    z6_like_tile(tmp_path / "osm_roads" / "x=19" / "osm_tiles_6_19_23.parquet",
                 [(1, near, "residential"), (1, near, "residential"),          # same way in two z10 rows
                  (2, [(-71.9, 42.0), (-71.8, 42.0)], "primary")])              # far away
    z6_like_tile(tmp_path / "osm_roads" / "x=20" / "osm_tiles_6_20_23.parquet",
                 [(1, near, "residential"), (3, [(-71.06, 42.351), (-71.05, 42.351)], "service")])
    every = load_roads(tmp_path / "osm_roads")
    assert sorted(every["osm_id"]) == ["way/1", "way/2", "way/3"]  # every way once, from both files
    area = shapely.box(-71.07, 42.34, -71.04, 42.36)
    near_only = load_roads(tmp_path / "osm_roads", area=area)
    assert sorted(near_only["osm_id"]) == ["way/1", "way/3"]
