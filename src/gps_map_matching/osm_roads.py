"""OSM roads: where they live, and reading them in the matcher's schema.

All road files live in ``cache/osm_roads/`` (relative to the project folder, where the commands
are run): dropped in by hand (e.g. shared via cloud storage, or sv-mirror-pipeline's z6 tiles
``x=<x>/osm_tiles_6_<x>_<y>.parquet``) or written there by ``gps-roads`` /
``gps-roads-geofabrik``. ``load_roads`` takes one file or a folder (all ``*.parquet`` in it,
recursively) and reads both kinds of file:

- a raw ohsome extraction (osm_type, osm_id, edit_timestamp, tags, geom, usually bbox), e.g. the
  z6 tiles, whose rows repeat a way for every z10 tile it touches: converted on the fly, every
  way once; with ``area``, only rows whose bbox touches it are read
- a converted roads file (GeoParquet: geometry, osm_id, osm_timestamp, highway, osm_tags)
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import shapely

ROADS_DIR = Path("cache/osm_roads")
DEFAULT_ROADS = ROADS_DIR  # a folder: every parquet file in it
DOWNLOADED_ROADS = ROADS_DIR / "roads.parquet"  # written by gps-roads / gps-roads-geofabrik
OHSOME_CACHE = Path("cache/ohsome_z10")  # raw ohsome responses of gps-roads (outside ROADS_DIR)
OHSOME_COLUMNS = ["osm_type", "osm_id", "edit_timestamp", "tags", "geom"]
# ways that are not roads in use, left out as in sv-mirror-pipeline
NOT_A_ROAD_HIGHWAYS = {"proposed", "construction", "raceway", "abandoned", "razed", "disused", "platform"}


def road_files(path: Path) -> list[Path]:
    path = Path(path)
    return sorted(path.rglob("*.parquet")) if path.is_dir() else ([path] if path.is_file() else [])


def require_roads(path: Path) -> Path:
    """Stop with a clear message if there are no road files (before any long work starts)."""
    if not road_files(path):
        raise SystemExit(f"no roads in {path}. Put the road files into {ROADS_DIR}/ (one file, or "
                         f"tiles such as x=<x>/osm_tiles_6_<x>_<y>.parquet; set ROADS in config.sh), or "
                         f"create them with gps-roads (ohsome download, or --from-file).")
    return Path(path)


def normalize(raw: pd.DataFrame) -> gpd.GeoDataFrame:
    """ohsome features -> one row per road LineString in the matcher's schema."""
    raw = raw.sort_values("edit_timestamp").drop_duplicates(["osm_type", "osm_id"], keep="last")
    tags = [dict(t) if t is not None else {} for t in raw["tags"]]  # map or list of [key, value]
    frame = pd.DataFrame({
        "osm_id": raw["osm_type"].astype(str).to_numpy() + "/" + raw["osm_id"].astype(str).to_numpy(),
        "osm_timestamp": pd.to_datetime(raw["edit_timestamp"], utc=True).to_numpy(),
        "highway": [t.get("highway") for t in tags],
        "osm_tags": [json.dumps(t, ensure_ascii=False, sort_keys=True) for t in tags],
    })
    roads = gpd.GeoDataFrame(frame, geometry=shapely.from_wkb(raw["geom"].to_numpy(), on_invalid="ignore"),
                             crs="EPSG:4326")
    roads = roads[roads["highway"].notna() & ~roads["highway"].isin(NOT_A_ROAD_HIGHWAYS)]
    roads = roads.explode(index_parts=False)  # MultiLineString -> LineStrings
    roads = roads[(roads.geom_type == "LineString") & roads.is_valid & ~roads.is_empty]
    return roads.reset_index(drop=True)


def is_raw_ohsome(path: Path) -> bool:
    return "geom" in pq.read_schema(path).names


def _read_raw(path: Path, area: shapely.Geometry | None) -> pd.DataFrame:
    names = pq.read_schema(path).names
    if area is None or "bbox" not in names:
        return pd.read_parquet(path, columns=OHSOME_COLUMNS)
    west, south, east, north = area.bounds
    def b(name):
        return ds.field("bbox", name)
    rows = ds.dataset(path).to_table(
        columns=OHSOME_COLUMNS,
        filter=(b("xmin") <= east) & (b("xmax") >= west) & (b("ymin") <= north) & (b("ymax") >= south))
    return rows.to_pandas()


def load_roads(path: Path, area: shapely.Geometry | None = None) -> gpd.GeoDataFrame:
    """All roads of a file or folder in the matcher's schema; with ``area`` (EPSG:4326), only
    the roads that touch it (cheap for raw files with a bbox column, such as the z6 tiles)."""
    files = road_files(require_roads(path))
    raw = [f for f in files if is_raw_ohsome(f)]
    converted = [f for f in files if f not in raw]
    parts = []
    if raw:
        parts.append(normalize(pd.concat([_read_raw(f, area) for f in raw], ignore_index=True)))
    for f in converted:
        frame = gpd.read_parquet(f)
        parts.append(frame[frame.intersects(area)] if area is not None else frame)
    roads = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    if raw and converted:  # the same way may come from both kinds of file
        roads = roads.drop_duplicates(subset=["osm_id"]).reset_index(drop=True)
    if area is not None:
        roads = roads[roads.intersects(area)].reset_index(drop=True)
    return gpd.GeoDataFrame(roads, geometry="geometry", crs="EPSG:4326")
