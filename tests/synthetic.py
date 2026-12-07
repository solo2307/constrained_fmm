"""Synthetic roads and GPS trips for the FMM experiments, built in metres (UTM 19N, Boston)."""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

UTM = "EPSG:32619"
X0, Y0 = 330_000.0, 4_690_000.0  # near downtown Boston


def roads(ways: list[tuple], origin: tuple[float, float] = (X0, Y0)) -> gpd.GeoDataFrame:
    """ways: (osm_id, [(x, y), ...] in metres from origin, highway, extra tags or None)."""
    rows = []
    for osm_id, coords, highway, *extra in ways:
        tags = {"highway": highway, **(extra[0] if extra and extra[0] else {})}
        rows.append({"osm_id": osm_id, "highway": highway, "osm_tags": json.dumps(tags),
                     "osm_timestamp": pd.Timestamp("2026-01-01", tz="UTC"),
                     "geometry": shapely.LineString([(origin[0] + x, origin[1] + y) for x, y in coords])})
    return gpd.GeoDataFrame(rows, crs=UTM).to_crs("EPSG:4326")


def trip(path: list[tuple[float, float]], speed_ms: float = 10.0, interval_s: float = 1.0,
         noise_m: float = 4.0, seed: int = 0, sequence_id: str = "trip",
         start: str = "2026-06-01T08:00:00Z", origin: tuple[float, float] = (X0, Y0)) -> gpd.GeoDataFrame:
    """GPS points along a polyline (metres from origin) with Gaussian noise; the column
    ``along_m`` is the true distance along the path, to find the true road afterwards."""
    line = shapely.LineString([(origin[0] + x, origin[1] + y) for x, y in path])
    along = np.arange(0.0, line.length, speed_ms * interval_s)
    points = shapely.line_interpolate_point(line, along)
    rng = np.random.default_rng(seed)
    x = shapely.get_x(points) + rng.normal(0, noise_m, len(along))
    y = shapely.get_y(points) + rng.normal(0, noise_m, len(along))
    times = pd.Timestamp(start) + pd.to_timedelta(np.arange(len(along)) * interval_s, unit="s")
    return gpd.GeoDataFrame({"sequence_id": sequence_id, "captured_at": times, "along_m": along},
                            geometry=gpd.points_from_xy(x, y), crs=UTM).to_crs("EPSG:4326")


def nearest_road(points: gpd.GeoDataFrame, roads_: gpd.GeoDataFrame, max_m: float = 30.0) -> np.ndarray:
    """Baseline without a model: each point on its nearest road (None beyond max_m)."""
    pts, lines = points.geometry.to_crs(UTM).values, roads_.geometry.to_crs(UTM).values
    idx, dist = shapely.STRtree(lines).query_nearest(pts, all_matches=False, return_distance=True)
    out = np.full(len(pts), None, dtype=object)
    keep = dist <= max_m
    out[idx[0][keep]] = roads_["osm_id"].to_numpy()[idx[1][keep]]
    return out
