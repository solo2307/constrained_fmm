"""Step 1: OSM roads from HeiGIT's ohsome API v2, as in sv-mirror-pipeline, into one GeoParquet file.

    uv run gps-roads --aoi data/aois/metropolitans/metropolregion_rhein_neckar.geojson
    uv run gps-roads --bbox -71.95 41.95 -70.45 42.90                  # a box (MAPC)
    uv run gps-roads --from-file cache/osm_roads/highways.parquet [--aoi ...]  # convert, no download

Writes cache/osm_roads/roads.parquet (or the output file given first).

The area is an AOI GeoJSON (--aoi, any polygons, merged; the roads needed are those of every
zoom-12 tile touching the AOI plus 1.5 km, see aoi.py) or a box (--bbox).

One request per z10 tile covering that area: all ``highway=* and
geometry:line`` features, whole ways (not clipped), the latest OSM data. Each response is
saved in cache/ohsome_z10/, so a rerun only requests the tiles still missing (the
ohsome API allows 250 requests per key and day). An API key is optional: OHSOME_KEY or HEIGIT_API_KEY (e.g. from .env).
With --from-file, an ohsome extraction saved before (parquet) is converted instead; with --aoi
it is also cut to the roads the AOI needs.

Output columns: geometry (LineString, EPSG:4326; MultiLineStrings split), osm_id ("way/123"),
osm_timestamp (last edit), highway, osm_tags (JSON of all tags). Ways that are not roads in use
(proposed, construction, abandoned, ...) are left out, as in sv-mirror-pipeline.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
import shapely
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from gps_map_matching.aoi import read_aoi, road_area, tiles_touching
from gps_map_matching.osm_roads import DOWNLOADED_ROADS, OHSOME_CACHE, OHSOME_COLUMNS, normalize
from gps_map_matching.tiles import tile_bounds

URL = os.getenv("OHSOME_URL", "https://api.heigit.org/ohsome-api/v2-rc/extraction/features.parquet")
FILTER = "highway=* and geometry:line"
ZOOM = 10


def session() -> requests.Session:
    """Retries like sv-mirror-pipeline's OhsomeApiResource."""
    s = requests.Session()
    retries = Retry(total=5, backoff_factor=10, status_forcelist=[429, 500, 502, 503, 504],
                    allowed_methods=["POST"], respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.mount("http://", HTTPAdapter(max_retries=retries))
    s.headers["User-Agent"] = "HeiGIT/gps-map-matching"
    key = os.getenv("OHSOME_KEY") or os.getenv("HEIGIT_API_KEY")  # as in sv-mirror-pipeline
    if key:
        s.headers["Authorization"] = key
    return s


def download(tiles: list[tuple[int, int]], folder: Path, timeout: float) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    http, paths = session(), []
    for n, (x, y) in enumerate(tiles, start=1):
        path = folder / f"{ZOOM}_{x}_{y}.parquet"
        paths.append(path)
        if path.exists():
            continue
        start = time.time()
        response = http.post(URL, json={"aoi": list(tile_bounds(x, y, ZOOM)), "filter": FILTER,
                                        "time": "latest", "clip": False}, timeout=timeout)
        if response.status_code != 200:
            raise SystemExit(f"ohsome API: HTTP {response.status_code} for tile {ZOOM}_{x}_{y}: "
                             f"{response.text[:300]}\n(tiles already saved are kept; run again to continue)")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(response.content)  # an empty body (no roads) is saved as an empty file
        tmp.rename(path)
        print(f"[{n}/{len(tiles)}] {ZOOM}_{x}_{y}: {len(response.content) / 1e6:.1f} MB in "
              f"{time.time() - start:.0f} s (quota left: {response.headers.get('x-ratelimit-remaining', '?')})",
              flush=True)
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("output", type=Path, nargs="?", default=DOWNLOADED_ROADS,
                   help=f"GeoParquet file to write (default {DOWNLOADED_ROADS})")
    area = p.add_mutually_exclusive_group()
    area.add_argument("--aoi", type=Path, help="GeoJSON (or any file geopandas reads) of the area of interest")
    area.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                      help="a box instead of an AOI, e.g. MAPC: -71.95 41.95 -70.45 42.90")
    p.add_argument("--timeout", type=float, default=1800, help="seconds per request")
    p.add_argument("--from-file", type=Path, nargs="+", default=None,
                   help="ohsome extraction parquet file(s) already downloaded: convert, do not download")
    a = p.parse_args()

    needed = road_area(read_aoi(a.aoi)) if a.aoi else (shapely.box(*a.bbox) if a.bbox else None)
    if a.from_file:
        paths = a.from_file
    elif needed is None:
        raise SystemExit("give --aoi or --bbox (or --from-file)")
    else:
        tiles = tiles_touching(needed, ZOOM)
        print(f"{len(tiles)} z{ZOOM} tiles, {URL}", flush=True)
        paths = download(tiles, OHSOME_CACHE, a.timeout)
    frames = [pd.read_parquet(path, columns=OHSOME_COLUMNS)
              for path in paths if path.stat().st_size]
    roads = normalize(pd.concat(frames, ignore_index=True)) if frames else gpd.GeoDataFrame()
    if a.from_file and a.aoi:
        roads = roads[roads.intersects(needed)].reset_index(drop=True)
    if roads.empty:
        raise SystemExit("no roads")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    roads.to_parquet(a.output)
    print(f"{len(roads):,} roads -> {a.output}")



if __name__ == "__main__":
    main()
