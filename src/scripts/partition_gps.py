"""Step 2: split the GPS points into chunks the matcher can handle, and cut the roads per tile.

    uv run gps-partition cache/gps_data/madagascar.parquet cache/work --id id \
        --sequence sequence_id --time exif_datetime --lon lon --lat lat --roads cache/osm_roads

The column arguments are DuckDB SQL expressions, so they can convert on the fly, e.g.
``--time "to_timestamp(unix_seconds)"`` or ``--sequence "device_id || '_' || CAST(day AS VARCHAR)"``.

1. every point goes to the zoom-12 web-mercator tile it lies in (about 7 x 7 km in Boston);
   a sequence crossing tiles is cut at the tile border
2. inside a tile, whole sequences are spread over ceil(points / --chunk-points) chunks by a
   hash of the sequence id, so all points of a sequence (within that tile) are in one chunk
3. the roads of every tile, plus --buffer-m around it, go to their own small file

Writes into the work folder:
    chunks/tile=12_x_y/chunk=k/*.parquet    point_id, sequence_id, captured_at, lon, lat
    roads_tiles/12_x_y.parquet              the roads the chunks of that tile are matched against
    manifest.parquet                        one row per chunk: tile, chunk, points
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import geopandas as gpd
import shapely

from gps_map_matching.aoi import matching_tiles, read_aoi
from gps_map_matching.osm_roads import DEFAULT_ROADS, load_roads, require_roads
from gps_map_matching.tiles import tile_bounds

ZOOM = 12


def tile_xy_sql(zoom: int) -> tuple[str, str]:
    n = 2 ** zoom
    x = f"CAST(floor((lon + 180) / 360 * {n}) AS INTEGER)"
    y = f"CAST(floor((1 - ln(tan(radians(lat)) + 1 / cos(radians(lat))) / pi()) / 2 * {n}) AS INTEGER)"
    return x, y


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("points", help="GPS parquet file(s), a path or glob, e.g. 'data/*.parquet'")
    p.add_argument("work", type=Path, help="work folder (scratch) for chunks, roads per tile and matches")
    p.add_argument("--id", required=True, help="unique point id, used to join the matches back")
    p.add_argument("--sequence", required=True, help="trip / track id: points of one trip are matched as a path")
    p.add_argument("--time", required=True, help="timestamp (UTC if it has no time zone)")
    p.add_argument("--lon", default="lon")
    p.add_argument("--lat", default="lat")
    p.add_argument("--roads", type=Path, default=DEFAULT_ROADS,
                   help=f"roads: a file or a folder of files (e.g. z6 tiles), converted or raw ohsome "
                        f"(default {DEFAULT_ROADS})")
    p.add_argument("--aoi", type=Path, default=None,
                   help="GeoJSON of the area of interest: only points in zoom-12 tiles touching it are kept")
    p.add_argument("--chunk-points", type=int, default=1_000_000, help="about this many points per chunk")
    p.add_argument("--buffer-m", type=float, default=1500.0, help="roads this far around a tile are kept")
    p.add_argument("--memory-limit", default=None, help="DuckDB memory limit, e.g. 150GB")
    p.add_argument("--temp-dir", default=None, help="DuckDB spill folder (fast local or scratch disk)")
    a = p.parse_args()

    require_roads(a.roads)  # before hours of partitioning, not after
    chunks_dir = a.work / "chunks"
    if chunks_dir.exists():
        raise SystemExit(f"{chunks_dir} exists - delete it to partition again")
    a.work.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    if a.memory_limit:
        con.execute(f"SET memory_limit = '{a.memory_limit}'")
    if a.temp_dir:
        con.execute(f"SET temp_directory = '{a.temp_dir}'")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET TimeZone = 'UTC'")  # timestamps without a time zone are UTC

    tx, ty = tile_xy_sql(ZOOM)
    keep = "lon BETWEEN -180 AND 180 AND lat BETWEEN -85 AND 85"
    if a.aoi:
        aoi = read_aoi(a.aoi)
        allowed = matching_tiles(aoi)
        con.execute("CREATE TABLE aoi_tiles (tile VARCHAR)")
        con.executemany("INSERT INTO aoi_tiles VALUES (?)", [[t] for t in allowed])
        west, south, east, north = (shapely.box(*aoi.bounds).buffer(0.1)).bounds  # cheap pre-filter
        keep += f" AND lon BETWEEN {west} AND {east} AND lat BETWEEN {south} AND {north}"
        print(f"AOI {a.aoi.name}: {len(allowed)} zoom-{ZOOM} tiles", flush=True)
    con.execute(f"""
        CREATE VIEW points AS
        SELECT *, '{ZOOM}_' || {tx} || '_' || {ty} AS tile FROM (
            SELECT {a.id} AS point_id, CAST({a.sequence} AS VARCHAR) AS sequence_id,
                   CAST({a.time} AS TIMESTAMPTZ) AS captured_at,
                   CAST({a.lon} AS DOUBLE) AS lon, CAST({a.lat} AS DOUBLE) AS lat
            FROM read_parquet('{a.points}')
        ) WHERE {keep}""")

    print("counting points per tile ...", flush=True)
    con.execute(f"""
        CREATE TABLE tiles AS
        SELECT tile, count(*) AS points, CAST(ceil(count(*) / {a.chunk_points}) AS UBIGINT) AS chunks
        FROM points GROUP BY tile""")
    if a.aoi:
        outside = con.execute("SELECT coalesce(sum(points), 0) FROM tiles WHERE tile NOT IN (SELECT tile FROM aoi_tiles)").fetchone()[0]
        con.execute("DELETE FROM tiles WHERE tile NOT IN (SELECT tile FROM aoi_tiles)")
        print(f"{outside:,} points near the AOI but in tiles not touching it: left out", flush=True)
    total, n_tiles, n_chunks = con.execute("SELECT sum(points), count(*), sum(chunks) FROM tiles").fetchone()
    if not total:
        raise SystemExit("no points (in the AOI)")
    print(f"{total:,} points in {n_tiles:,} tiles -> {n_chunks:,} chunks", flush=True)

    print(f"writing {chunks_dir} ...", flush=True)
    con.execute(f"""
        COPY (
            SELECT p.point_id, p.sequence_id, p.captured_at, p.lon, p.lat, p.tile,
                   hash(p.sequence_id) % t.chunks AS chunk
            FROM points p JOIN tiles t USING (tile)
        ) TO '{chunks_dir}' (FORMAT parquet, PARTITION_BY (tile, chunk), COMPRESSION zstd)""")
    manifest = con.execute(f"""
        SELECT tile, chunk, count(*) AS points
        FROM read_parquet('{chunks_dir}/*/*/*.parquet', hive_partitioning = true, hive_types_autocast = false)
        GROUP BY tile, chunk ORDER BY points DESC""").df()
    manifest["chunk"] = manifest["chunk"].astype(int)
    manifest.to_parquet(a.work / "manifest.parquet", index=False)

    print(f"reading the roads of {n_tiles:,} tiles (+ {a.buffer_m:g} m) from {a.roads} ...", flush=True)
    tiles = gpd.GeoSeries([shapely.box(*tile_bounds(*(int(v) for v in t.split("_")[1:]), ZOOM))
                           for t in manifest["tile"].unique()], crs="EPSG:4326")
    utm = tiles.estimate_utm_crs()
    needed = gpd.GeoSeries([shapely.union_all(tiles.to_crs(utm).buffer(a.buffer_m).values)], crs=utm) \
        .to_crs("EPSG:4326").iloc[0]
    roads = load_roads(a.roads, area=needed)
    print(f"{len(roads):,} roads; cutting them into tiles ...", flush=True)
    tree = shapely.STRtree(roads.geometry.to_crs(utm).values)
    out = a.work / "roads_tiles"
    out.mkdir(exist_ok=True)
    empty = 0
    for tile in manifest["tile"].unique():
        _, x, y = (int(v) for v in tile.split("_"))
        box = gpd.GeoSeries([shapely.box(*tile_bounds(x, y, ZOOM))], crs="EPSG:4326").to_crs(utm)
        hits = tree.query(box.buffer(a.buffer_m).iloc[0], predicate="intersects")
        empty += len(hits) == 0
        roads.iloc[sorted(hits)].to_parquet(out / f"{tile}.parquet")
    west, south, east, north = roads.total_bounds
    outside = [t for t in manifest["tile"].unique() if not (
        west <= (b := tile_bounds(*(int(v) for v in t.split("_")[1:]), ZOOM))[0] and b[2] <= east
        and south <= b[1] and b[3] <= north)]
    if empty or outside:
        print(f"warning: {len(outside)} tiles reach beyond the downloaded roads ({empty} without any road) - "
              "points there may stay unmatched; use a larger --aoi / --bbox in step 1 if that matters")
    print(f"done: {len(manifest):,} chunks in {a.work / 'manifest.parquet'}")
    largest = int(manifest["points"].max())
    if largest > 2 * a.chunk_points:
        print(f"warning: largest chunk has {largest:,} points - some sequences are very long; "
              "a shorter sequence id (per trip or per device and day) keeps chunks small")


if __name__ == "__main__":
    main()
