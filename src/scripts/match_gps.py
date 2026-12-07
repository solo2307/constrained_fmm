"""Step 3: map-match the chunks; one Slurm array task takes every n-th chunk of the manifest.

    uv run gps-match cache/work                            # all chunks, one process per core
    uv run gps-match cache/work --travel-mode car          # car data: no foot / bike classification
    uv run gps-match cache/work --task-id 0 --n-tasks 1000 # a small pilot slice (in Slurm: automatic)

Writes work/matches/tile=12_x_y/chunk=k.parquet: point_id plus the matcher's columns (osm_id,
osm_geometry, osm_distance_m, osm_timestamp, osm_highway, osm_match_method, osm_travel_mode,
osm_speed_kmh). A chunk whose output exists is skipped, so a cancelled or timed-out job is
simply submitted again.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import pandas as pd

from gps_map_matching.fmm import MAX_DISTANCE_M, TRAVEL_MODES, map_match_fmm


def match_chunk(work: str, tile: str, chunk: int, travel_mode: str = "auto",
                car_allow: tuple[str, ...] = (), max_distance_m: float = MAX_DISTANCE_M) -> tuple[str, int, int, float]:
    work_dir = Path(work)
    out = work_dir / "matches" / f"tile={tile}" / f"chunk={chunk}.parquet"
    start = time.time()
    points = pd.read_parquet(work_dir / "chunks" / f"tile={tile}" / f"chunk={chunk}")
    images = gpd.GeoDataFrame(points[["sequence_id", "captured_at"]],
                              geometry=gpd.points_from_xy(points["lon"], points["lat"]), crs="EPSG:4326")
    roads = gpd.read_parquet(work_dir / "roads_tiles" / f"{tile}.parquet")
    matches = map_match_fmm(images, roads, travel_mode=travel_mode, car_allow=car_allow,
                            max_distance_m=max_distance_m)
    matches.insert(0, "point_id", points["point_id"].to_numpy())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    matches.to_parquet(tmp, index=False)
    tmp.rename(out)  # complete files only, also after a kill
    return tile, chunk, len(points), time.time() - start


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("work", type=Path, help="work folder from step 2")
    p.add_argument("--task-id", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--n-tasks", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--workers", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    p.add_argument("--travel-mode", choices=TRAVEL_MODES, default="auto",
                   help="auto: classify foot / bike / car per trip; car: every trip is a car (car roads "
                        "only); off: no travel modes, every road is a candidate")
    p.add_argument("--car-allow", nargs="*", default=[], metavar="HIGHWAY",
                   help="highway=* values cars may also use, e.g. track path (unpaved roads mapped "
                        "as tracks / paths, common in rural areas). Default: none")
    p.add_argument("--max-distance", type=float, default=MAX_DISTANCE_M, metavar="M",
                   help="points farther than this from their road stay unmatched; up to 50 "
                        "(the candidate search radius). Default: %(default)s")
    a = p.parse_args()

    manifest = pd.read_parquet(a.work / "manifest.parquet")  # biggest first: even shares, no long tail
    mine = manifest.iloc[a.task_id::a.n_tasks]
    todo = [(r.tile, int(r.chunk), int(r.points)) for r in mine.itertuples()
            if not (a.work / "matches" / f"tile={r.tile}" / f"chunk={r.chunk}.parquet").exists()]
    total = sum(n for *_, n in todo)
    print(f"task {a.task_id}/{a.n_tasks}: {len(todo)} of {len(mine)} chunks to do, {total:,} points, "
          f"{a.workers} workers", flush=True)

    done, failed, start = 0, 0, time.time()
    # no max_tasks_per_child: replacing workers hangs the pool on Python 3.12 (CPython bug)
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(match_chunk, str(a.work), tile, chunk, a.travel_mode, tuple(a.car_allow),
                              a.max_distance): (tile, chunk)
                   for tile, chunk, _ in todo}
        for future in as_completed(futures):
            tile, chunk = futures[future]
            try:
                _, _, n, seconds = future.result()
            except Exception as e:  # report and go on; a rerun picks it up again
                failed += 1
                print(f"FAILED {tile} chunk {chunk}: {type(e).__name__}: {e}", flush=True)
                continue
            done += n
            elapsed = time.time() - start
            print(f"{tile} chunk {chunk}: {n:,} points in {seconds:.0f} s ({n / seconds:,.0f}/s) | "
                  f"task {done:,}/{total:,} points, {elapsed / 60:.0f} min", flush=True)
    print(f"task {a.task_id} finished: {done:,} points, {failed} failed chunks", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
