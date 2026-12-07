"""Area of interest (AOI) from a GeoJSON file: which tiles, roads and points are used.

The matching area is every zoom-12 tile (the tiles of gps-partition) that touches the AOI.
Points in those tiles are matched; roads within ``buffer_m`` of those tiles are kept, so every
point has the roads around it. Points just outside the AOI but in a touching tile are matched
too (at most one tile, ~7 km in Boston); filter them afterwards if needed.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import shapely

from gps_map_matching.tiles import tile_bounds, tile_of

TILE_ZOOM = 12  # the tiles of gps-partition
BUFFER_M = 1500.0  # roads around a tile; = the matcher's longest route search (DELTA_M)


def read_aoi(path: Path) -> shapely.Geometry:
    """All polygon features of the file merged into one (multi)polygon in EPSG:4326 (any input CRS)."""
    frame = gpd.read_file(path)
    if frame.empty:
        raise SystemExit(f"{path}: no features")
    if frame.crs is not None:
        frame = frame.to_crs("EPSG:4326")
    # polygons only: OSM exports often add a point (e.g. the admin_centre node) or lines
    polygons = frame[frame.geom_type.isin(["Polygon", "MultiPolygon"])]
    if polygons.empty:
        raise SystemExit(f"{path}: no polygons")
    return shapely.union_all(shapely.make_valid(polygons.geometry.values))


def tiles_touching(area: shapely.Geometry, zoom: int) -> list[tuple[int, int]]:
    west, south, east, north = area.bounds
    (x0, y0), (x1, y1) = tile_of(west, north, zoom), tile_of(east, south, zoom)
    candidates = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    boxes = shapely.box(*zip(*[tile_bounds(x, y, zoom) for x, y in candidates]))
    shapely.prepare(area)
    return [t for t, hit in zip(candidates, shapely.intersects(area, boxes)) if hit]


def matching_tiles(aoi: shapely.Geometry) -> list[str]:
    """Keys ("12_x_y") of the zoom-12 tiles touching the AOI."""
    return [f"{TILE_ZOOM}_{x}_{y}" for x, y in tiles_touching(aoi, TILE_ZOOM)]


def road_area(aoi: shapely.Geometry, buffer_m: float = BUFFER_M) -> shapely.Geometry:
    """The touching zoom-12 tiles plus ``buffer_m``, in EPSG:4326: roads needed for the AOI."""
    tiles = gpd.GeoSeries([shapely.box(*tile_bounds(x, y, TILE_ZOOM)) for x, y in tiles_touching(aoi, TILE_ZOOM)],
                          crs="EPSG:4326")
    utm = tiles.estimate_utm_crs()
    return gpd.GeoSeries([shapely.union_all(tiles.to_crs(utm).buffer(buffer_m).values)], crs=utm) \
        .to_crs("EPSG:4326").iloc[0]
