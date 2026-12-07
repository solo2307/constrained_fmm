"""The area of interest (AOI): tiles, roads and points are limited to it."""
from __future__ import annotations

import subprocess
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from gps_map_matching.aoi import matching_tiles, read_aoi, road_area
from gps_map_matching.tiles import tile_bounds
from test_fmm_logic import grid, grid_trips
from synthetic import UTM


def write_aoi(path, polygon_4326, crs="EPSG:3857"):
    """An AOI file in another CRS than WGS84, to check it is converted."""
    gpd.GeoDataFrame({"name": ["aoi"]}, geometry=[polygon_4326], crs="EPSG:4326").to_crs(crs).to_file(path)


def test_read_aoi_merges_features_and_converts_crs(tmp_path):
    a, b = shapely.box(-71.10, 42.34, -71.07, 42.36), shapely.box(-71.07, 42.34, -71.04, 42.36)
    gpd.GeoDataFrame(geometry=[a, b], crs="EPSG:4326").to_crs("EPSG:3857").to_file(tmp_path / "two.geojson")
    aoi = read_aoi(tmp_path / "two.geojson")
    assert np.allclose(aoi.bounds, (-71.10, 42.34, -71.04, 42.36), atol=1e-6)
    assert aoi.geom_type == "Polygon"  # the two touching boxes are merged


def test_tiles_and_road_area_cover_the_aoi():
    aoi = shapely.box(-71.10, 42.34, -71.04, 42.36)
    tiles = matching_tiles(aoi)
    boxes = [shapely.box(*tile_bounds(*map(int, t.split("_")[1:]), 12)) for t in tiles]
    assert shapely.union_all(boxes).contains(aoi)
    assert all(b.intersects(aoi) for b in boxes)
    assert road_area(aoi).contains(shapely.union_all(boxes))  # roads reach beyond every tile


def test_partition_keeps_only_points_of_aoi_tiles(tmp_path):
    border = gpd.GeoSeries(gpd.points_from_xy([-71.015625], [42.36]), crs="EPSG:4326").to_crs(UTM)
    origin = (border.x.iloc[0] - 500, border.y.iloc[0] - 500)
    r, gps = grid(origin), grid_trips(origin=origin)  # spread over 4 zoom-12 tiles
    r.to_parquet(tmp_path / "roads.parquet")
    pd.DataFrame({"pid": np.arange(len(gps)), "trip": gps["sequence_id"], "ts": gps["captured_at"],
                  "lon": gps.geometry.x, "lat": gps.geometry.y}).to_parquet(tmp_path / "gps.parquet")
    # AOI: a small square inside the south-west tile only
    sw = gps.geometry.total_bounds
    write_aoi(tmp_path / "aoi.geojson", shapely.box(sw[0], sw[1], sw[0] + 0.001, sw[1] + 0.001))
    expected = matching_tiles(read_aoi(tmp_path / "aoi.geojson"))
    subprocess.run([sys.executable, "-m", "scripts.partition_gps", str(tmp_path / "gps.parquet"),
                    str(tmp_path), "--id", "pid", "--sequence", "trip", "--time", "ts",
                    "--roads", str(tmp_path / "roads.parquet"),
                    "--aoi", str(tmp_path / "aoi.geojson")], check=True)
    manifest = pd.read_parquet(tmp_path / "manifest.parquet")
    assert set(manifest["tile"]) == set(expected) and len(expected) == 1
    assert 0 < manifest["points"].sum() < len(gps)


def test_roads_from_file_cut_to_aoi(tmp_path):
    raw = pd.DataFrame({  # ohsome-like rows: one road inside the AOI, one 50 km away
        "osm_type": ["way", "way"], "osm_id": [1, 2],
        "edit_timestamp": pd.to_datetime(["2026-01-01", "2026-01-01"], utc=True),
        "tags": [[("highway", "residential")], [("highway", "residential")]],
        "geom": shapely.to_wkb([shapely.LineString([(-71.06, 42.35), (-71.05, 42.35)]),
                                shapely.LineString([(-71.70, 42.35), (-71.69, 42.35)])])})
    raw.to_parquet(tmp_path / "ohsome.parquet")
    write_aoi(tmp_path / "aoi.geojson", shapely.box(-71.07, 42.34, -71.04, 42.36))
    subprocess.run([sys.executable, "-m", "scripts.download_roads", str(tmp_path / "roads.parquet"),
                    "--from-file", str(tmp_path / "ohsome.parquet"), "--aoi", str(tmp_path / "aoi.geojson")],
                   check=True)
    assert gpd.read_parquet(tmp_path / "roads.parquet")["osm_id"].tolist() == ["way/1"]


def test_read_aoi_ignores_points(tmp_path):
    """OSM exports (e.g. data/aois/cities/mannheim.geojson) add the admin_centre node as a point."""
    box = shapely.box(-71.10, 42.34, -71.07, 42.36)
    gpd.GeoDataFrame(geometry=[box, shapely.Point(-70.0, 42.0)], crs="EPSG:4326").to_file(tmp_path / "osm.geojson")
    aoi = read_aoi(tmp_path / "osm.geojson")
    assert aoi.geom_type == "Polygon" and aoi.equals(box)
