"""Step 4: the GPS points with their matches, as GeoParquet in cache/output/.

    uv run gps-export cache/gps_data/madagascar.parquet cache/work cache/output/madagascar_matched.parquet --id id
    uv run gps-export "gps/*.parquet" cache/work cache/output/matched/ --id point_id   # big: a folder of files

Every row of the GPS input with all its columns except the raw coordinates (--lon / --lat),
plus the match columns of gps-match: osm_id, osm_geometry (the point snapped onto the road,
WGS84; the GeoParquet geometry column, empty if unmatched), osm_distance_m, osm_timestamp,
osm_highway, osm_match_method (fmm / unmatched), osm_travel_mode, osm_speed_kmh. Points that were
not matched at all (outside the AOI, invalid coordinates) keep empty match columns.
``--id``, ``--lon``, ``--lat`` are the same as for gps-partition. An output ending in .parquet is one
file; otherwise a folder of files of about 1 GB each (for billions of rows).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

MATCH_COLUMNS = ["osm_id", "osm_geometry", "osm_distance_m", "osm_timestamp", "osm_highway",
                 "osm_match_method", "osm_travel_mode", "osm_speed_kmh"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("points", help="the GPS parquet file(s) given to gps-partition, a path or glob")
    p.add_argument("work", type=Path, help="work folder of gps-partition / gps-match")
    p.add_argument("output", type=Path, help="output: file.parquet, or a folder")
    p.add_argument("--id", required=True, help="point id expression, as for gps-partition")
    p.add_argument("--lon", default="lon", help="raw longitude column, left out of the output")
    p.add_argument("--lat", default="lat", help="raw latitude column, left out of the output")
    p.add_argument("--memory-limit", default=None, help="DuckDB memory limit, e.g. 150GB")
    p.add_argument("--temp-dir", default=None, help="DuckDB spill folder")
    a = p.parse_args()

    manifest = pd.read_parquet(a.work / "manifest.parquet")
    missing = [f"{r.tile} chunk {r.chunk}" for r in manifest.itertuples()
               if not (a.work / "matches" / f"tile={r.tile}" / f"chunk={r.chunk}.parquet").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(manifest)} chunks are not matched yet (e.g. {missing[0]}): "
                         "run gps-match first (finished chunks are skipped)")

    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    if a.memory_limit:
        con.execute(f"SET memory_limit = '{a.memory_limit}'")
    if a.temp_dir:
        con.execute(f"SET temp_directory = '{a.temp_dir}'")
    # osm_geometry as GEOMETRY: DuckDB writes it as a GeoParquet geometry column (WKB + "geo" metadata)
    columns = ", ".join("m.osm_geometry::GEOMETRY AS osm_geometry" if c == "osm_geometry" else f"m.{c}"
                        for c in MATCH_COLUMNS)
    query = f"""
        SELECT g.* EXCLUDE (__point_id, "{a.lon}", "{a.lat}"), {columns}
        FROM (SELECT *, {a.id} AS __point_id FROM read_parquet('{a.points}')) g
        LEFT JOIN read_parquet('{a.work}/matches/*/*.parquet', hive_partitioning = false) m
               ON m.point_id = g.__point_id"""
    single = a.output.suffix == ".parquet"
    a.output.parent.mkdir(parents=True, exist_ok=True) if single else a.output.mkdir(parents=True, exist_ok=True)
    options = "FORMAT parquet, COMPRESSION zstd" + ("" if single else ", FILE_SIZE_BYTES '1GB', OVERWRITE_OR_IGNORE")
    con.execute(f"COPY ({query}) TO '{a.output}' ({options})")

    source = f"'{a.output}'" if single else f"'{a.output}/*.parquet'"
    total, matched, unmatched = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE osm_match_method = 'fmm'),
               count(*) FILTER (WHERE osm_match_method = 'unmatched') FROM read_parquet({source})""").fetchone()
    print(f"{total:,} points -> {a.output}: {matched:,} matched ({matched / max(total, 1):.1%}), "
          f"{unmatched:,} unmatched (too far from a road), {total - matched - unmatched:,} not processed "
          "(outside the AOI or invalid coordinates)")


if __name__ == "__main__":
    main()
