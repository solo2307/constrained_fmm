"""Step 1, fallback without the ohsome API: OSM roads from a .osm.pbf extract, as one GeoParquet file in the schema the matcher needs.

Run once. The Massachusetts extract covers all of MAPC (about 300 MB, a few minutes):

    wget https://download.geofabrik.de/north-america/us/massachusetts-latest.osm.pbf
    uv run --extra geofabrik gps-roads-geofabrik madagascar-latest.osm.pbf   # -> cache/osm_roads/roads.parquet

Keeps every way with a highway=* tag, except ways that are not roads in use (the same list as
sv-mirror-pipeline: proposed, construction, abandoned, ...). Output columns: geometry (LineString,
EPSG:4326), osm_id ("way/123"), osm_timestamp, highway, osm_tags (JSON string of all tags).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import osmium
import pandas as pd
import shapely

from gps_map_matching.osm_roads import DOWNLOADED_ROADS, NOT_A_ROAD_HIGHWAYS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("pbf", type=Path, help=".osm.pbf extract, e.g. massachusetts-latest.osm.pbf")
    p.add_argument("output", type=Path, nargs="?", default=DOWNLOADED_ROADS,
                   help=f"GeoParquet file to write (default {DOWNLOADED_ROADS})")
    a = p.parse_args()

    wkb = osmium.geom.WKBFactory()
    rows = []
    # nodes are read for their locations only; the filter runs after the location cache
    processor = osmium.FileProcessor(str(a.pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
    for way in processor.with_filter(osmium.filter.KeyFilter("highway")):
        if not way.is_way():
            continue
        highway = way.tags["highway"]
        if highway in NOT_A_ROAD_HIGHWAYS:
            continue
        try:
            line = wkb.create_linestring(way)
        except (osmium.InvalidLocationError, RuntimeError):  # missing nodes, fewer than 2 points
            continue
        rows.append((line, f"way/{way.id}", way.timestamp, highway, json.dumps(dict(way.tags))))

    roads = pd.DataFrame(rows, columns=["wkb", "osm_id", "osm_timestamp", "highway", "osm_tags"])
    geometry = shapely.from_wkb(roads.pop("wkb").map(bytes.fromhex))
    roads = gpd.GeoDataFrame(roads, geometry=geometry, crs="EPSG:4326")
    roads = roads[roads.geometry.is_valid & ~roads.geometry.is_empty]
    roads["osm_timestamp"] = pd.to_datetime(roads["osm_timestamp"], utc=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    roads.to_parquet(a.output)
    print(f"{len(roads):,} roads -> {a.output}")


if __name__ == "__main__":
    main()
