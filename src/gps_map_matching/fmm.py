"""Assign each street-level image to an OSM road with fast map matching (FMM).

From HeiGIT's svi-road-matching (src/svi_road_matching/map_matching.py), code unchanged except
the ``travel_mode`` option of map_match_fmm (auto / car / off, see there). Note:
the camera-heading helpers below are not wired into the emission (unlike sv-mirror-pipeline's
fmm); GPS points carry no camera heading, so map matching of GPS is not affected.

The same algorithm as sv-mirror-pipeline's ``road_matching.match_images(images, roads,
method="fmm")`` with every other parameter at its default, without the other methods and
options, and without its input cleaning (invalid geometries and construction / proposed / ...
ways must be removed before).

FMM (Yang & Gidofalvi 2018, "Fast map matching, an algorithm integrating hidden Markov model
with precomputation", IJGIS 32(3)): roads are split at junctions into edges. For each image the
8 nearest edges within 50 m are candidates; emission = Gaussian on the distance (sigma 10 m)
minus a camera heading penalty; transition = min(d, l) / max(d, l), d = straight distance
between consecutive images, l = network distance between their candidate positions (scipy
Dijkstra, bounded by 1500 m). Viterbi picks the best path through each sequence.

Sequences: images grouped by ``sequence_id``, ordered by ``captured_at``, split at gaps of more
than 300 s or 250 m.

Travel mode, one per sequence_id from its window speeds (straight-line distance / time over
10 s windows), median v50 and 95th percentile v95 (stored as osm_speed_kmh): foot if v50 < 6
and v95 < 10 km/h, car if v95 > 25 km/h, bike otherwise; car without a usable speed. Each mode
only uses the ways it may use (way_access), unless an image has none of them in reach.

After matching: in foot chains, short excursions to another way and back are put back on the
way (fewer than 4 images or shorter than 30 m); in foot and bike chains, 3+ images in a row
more than 5 m from their way and moving more than 35 deg across it become unmatched; every
image farther than 30 m from its way stays unmatched (``osm_match_method = "unmatched"``).

Input and output schema: see map_match_fmm.
"""

from __future__ import annotations

import json
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from geopandas import GeoDataFrame
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

MATCH_COLUMNS = (
    "osm_id",
    "osm_geometry",
    "osm_distance_m",
    "osm_timestamp",
    "osm_highway",
    "osm_match_method",
    "osm_travel_mode",
    "osm_speed_kmh",
)
FOOT_HIGHWAYS = ("footway", "path", "pedestrian", "steps", "cycleway", "bridleway", "corridor")
VEHICLE_ONLY_HIGHWAYS = ("motorway", "motorway_link", "trunk", "trunk_link")
STREET_HIGHWAYS = ("primary", "secondary", "tertiary", "unclassified", "residential",
                   "primary_link", "secondary_link", "tertiary_link")
NO_BIKE_HIGHWAYS = ("motorway", "motorway_link", "steps", "corridor")

MAX_GAP_S = 300.0  # sequences are split at larger gaps
MAX_GAP_M = 250.0
CANDIDATES = 8  # FMM: k nearest edges ...
RADIUS_M = 50.0  # ... within this radius
SIGMA_M = 10.0  # emission: Gaussian on the distance
DELTA_M = 1500.0  # upper bound of the shortest-path search
HEADING_WEIGHT = 2.0  # emission penalty for a camera looking across the edge
HEADING_TRUST_DEG = 30.0  # a chain's heading is used only if it follows the movement this well
MAX_DISTANCE_M = 30.0  # farther from the chosen way: unmatched
FOOT_MIN_RUN = 4  # foot excursions shorter than this many images ...
FOOT_MIN_RUN_M = 30.0  # ... or metres go back to the way
OFF_WAY_OFFSET_M = 5.0  # foot / bike: farther from the way ...
OFF_WAY_ANGLE_DEG = 35.0  # ... and moving across it: unmatched


TRAVEL_MODES = ("auto", "car", "off")


def map_match_fmm(images: GeoDataFrame, roads: GeoDataFrame, travel_mode: str = "auto",
                  car_allow: tuple[str, ...] = (), max_distance_m: float = MAX_DISTANCE_M) -> pd.DataFrame:
    """Match every image to a road; returns the MATCH_COLUMNS, one row per image.

    travel_mode:
        auto  (default) each sequence is classified foot / bike / car from its speed and only
              matched to the ways that mode may use (way_access)
        car   no classification: every sequence is a car (e.g. car-mounted cameras), matched to
              the ways cars may use only; osm_travel_mode = "car"
        off   no travel modes at all: every way is a candidate for every image (as
              sv-mirror-pipeline's travel_mode=False); osm_travel_mode stays empty
    car_allow:
        highway=* values cars may use in addition to the default car ways, e.g. ("track",
        "path") where cars drive on unpaved tracks and paths (see way_access)
    max_distance_m:
        images farther than this from their chosen way stay unmatched (default 30 m); up to
        RADIUS_M (50 m) makes sense, the candidate roads are searched within that radius

    ``images`` is not changed or copied. Join the result back with ``images.join(matches)``.

    The inputs are expected to be clean: no missing, empty or invalid geometries. Nothing is
    filtered here; every road given is a candidate.

    images: GeoDataFrame, one row per image, unique index
        geometry      Point, any CRS (must be set); projected to the local UTM zone
        sequence_id   hashable; images of one sequence are matched together as a path.
                      Missing (NaN / None): the image is matched on its own
        captured_at   datetime or parseable string; orders a sequence and gives its speed.
                      Naive values are taken as UTC, unparseable ones as missing
        ...           any other columns are ignored

    roads: GeoDataFrame, one row per road line, e.g. from sv-mirror-pipeline's
        road_tiles.load_tile_roads
        geometry      LineString (not MultiLineString), any CRS (must be set)
        osm_id         str, e.g. "way/123"; copied to osm_id
        osm_timestamp datetime; copied to osm_timestamp
        highway       str, the highway=* value; decides travel-mode access, copied to osm_highway
        osm_tags      dict or JSON string of all OSM tags (may be empty); read for access,
                      foot, bicycle, motor_vehicle, motorcar, vehicle, motorroad, sidewalk*,
                      bridge, tunnel, layer, tracktype
        access, layer, bridge, tunnel, tracktype, foot, bicycle, motorroad
                      optional columns; fill tags missing from osm_tags

    Output: a DataFrame with the same index and row order as ``images`` and only these columns

        osm_id            string    osm_id of the matched road; <NA> if unmatched
        osm_geometry      object    WKB bytes: the image snapped onto the road, EPSG:4326; None if unmatched
        osm_distance_m    float64   distance image - road in metres; NaN if unmatched
        osm_timestamp     datetime64, UTC  osm_timestamp of the road; NaT if unmatched
        osm_highway       string    highway of the road; <NA> if unmatched
        osm_match_method  string    "fmm"; "unmatched" if no road fits (see module docstring);
                                    "nearest" only if no road has a usable edge
        osm_travel_mode   string    "foot", "bike" or "car", one per sequence_id
        osm_speed_kmh     float64   95th-percentile speed of the sequence; NaN without one
                                    (single images, missing or equal timestamps)

    With no images or no roads every new column is empty (<NA> / NaN / None / NaT).
    """
    result = pd.DataFrame({column: None for column in MATCH_COLUMNS}, index=images.index, dtype=object)
    result["osm_distance_m"] = np.nan
    result["osm_speed_kmh"] = np.nan

    if images.empty or roads.empty:
        return _finalise(result)
    utm = images.geometry.estimate_utm_crs()
    pts = images.geometry.to_crs(utm).values
    lines = roads.geometry.to_crs(utm).values
    rows = result.index

    if travel_mode not in TRAVEL_MODES:
        raise ValueError(f"travel_mode must be one of {TRAVEL_MODES}, got {travel_mode!r}")
    chains = _sequence_chains(images, pts)
    modes, speed = _travel_modes(images, chains, pts)
    access = way_access(roads, car_allow)
    if travel_mode == "car":
        modes[:] = "car"
    elif travel_mode == "off":
        modes[:] = "any"  # no foot / bike post-processing either
        access = {"any": np.ones(len(roads), dtype=bool)}
    result["osm_travel_mode"] = modes if travel_mode != "off" else None
    result["osm_speed_kmh"] = speed

    road_of, method = _fmm(chains, pts, lines, modes, access)
    _smooth_foot_excursions(road_of, chains, modes, pts, lines)
    _drop_off_way_images(road_of, chains, modes, pts, lines)

    matched = road_of >= 0
    # farther than max_distance_m from the chosen way: probably a way missing in OSM
    # (an unmapped track, a yard, a construction site); better unmatched than forced
    matched[matched] = shapely.distance(pts[matched], lines[road_of[matched]]) <= max_distance_m
    result.loc[rows[~matched], "osm_match_method"] = "unmatched"
    rows, pts, road_of = rows[matched], pts[matched], road_of[matched]
    snapped = shapely.get_point(shapely.shortest_line(pts, lines[road_of]), -1)
    snapped_wgs84 = gpd.GeoSeries(snapped, crs=utm).to_crs("EPSG:4326").values

    result.loc[rows, "osm_id"] = roads["osm_id"].to_numpy()[road_of]
    result.loc[rows, "osm_geometry"] = pd.Series(list(shapely.to_wkb(snapped_wgs84)), index=rows)
    result.loc[rows, "osm_distance_m"] = shapely.distance(pts, lines[road_of])
    result.loc[rows, "osm_timestamp"] = roads["osm_timestamp"].to_numpy()[road_of]
    result.loc[rows, "osm_highway"] = roads["highway"].to_numpy()[road_of]
    result.loc[rows, "osm_match_method"] = method
    return _finalise(result)


# --------------------------------------------------------------------------- #
# input / output
# --------------------------------------------------------------------------- #
def _finalise(result: pd.DataFrame) -> pd.DataFrame:
    for column in ("osm_id", "osm_highway", "osm_match_method", "osm_travel_mode"):
        result[column] = result[column].astype("string")
    result["osm_distance_m"] = result["osm_distance_m"].astype("float64")
    result["osm_speed_kmh"] = pd.to_numeric(result["osm_speed_kmh"], errors="coerce").astype("float64")
    result["osm_timestamp"] = pd.to_datetime(result["osm_timestamp"], errors="coerce", utc=True)
    return result


def _sequence_chains(frame: pd.DataFrame, pts: np.ndarray) -> list[np.ndarray]:
    """Positions (into pts) of each sequence, in capture order, split at large gaps."""
    chains: list[np.ndarray] = []
    order = pd.DataFrame({"sequence": frame["sequence_id"].to_numpy(), "position": np.arange(len(frame))})
    times = pd.to_datetime(frame["captured_at"], errors="coerce", utc=True).to_numpy()
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    for _, group in order.dropna(subset=["sequence"]).groupby("sequence", sort=False):
        positions = group["position"].to_numpy()
        if len(positions) < 2:
            continue
        positions = positions[np.argsort(times[positions], kind="stable")]
        seconds = np.diff(times[positions]).astype("timedelta64[ms]").astype("float64") / 1000
        breaks = (np.hypot(np.diff(x[positions]), np.diff(y[positions])) > MAX_GAP_M) | (
            np.nan_to_num(seconds, nan=0.0) > MAX_GAP_S)
        chains.extend(chain for chain in np.split(positions, np.flatnonzero(breaks) + 1) if len(chain) > 1)
    return chains


# --------------------------------------------------------------------------- #
# travel mode
# --------------------------------------------------------------------------- #
def way_access(roads: pd.DataFrame, car_allow: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Which ways each travel mode may use (bool per road), from highway=* and tags, in the
    spirit of the openrouteservice profiles (foot-walking, cycling-regular, driving-car).

    - foot: everything except ways people may not walk on: motorway/trunk (+ links),
      foot=no / use_sidepath, motorroad=yes, streets whose sidewalk is mapped separately
      (sidewalk=separate / no: the pedestrian is on that sidewalk way), and *_link ramps on a
      bridge, in a tunnel or on another layer without a sidewalk tag. foot=yes/designated/
      permissive always allows.
    - bike: everything except motorway (+ link), steps, corridor, motorroad=yes and
      bicycle=no / use_sidepath; bicycle=yes/designated/permissive always allows.
    - car: everything except footway-type ways (FOOT_HIGHWAYS), tracks that are not
      tracktype=grade1, and motor_vehicle / motorcar = no. Highway values in ``car_allow``
      (e.g. track, path) are car ways too; motor_vehicle / motorcar = no still closes them.
    - access=private / no closes a way for every mode unless the mode is allowed explicitly
      (foot / bicycle / motor_vehicle = yes, designated, permissive).
    """
    highway = roads["highway"].astype(str).to_numpy()
    tags = [_tag_dict(value) for value in roads["osm_tags"]]

    def tag(key: str) -> np.ndarray:
        values = np.array([t.get(key) for t in tags], dtype=object)
        if key in roads:  # promoted tag columns (road_tiles.ROAD_TAG_COLUMNS) fill the gaps
            column = roads[key].astype(object).where(roads[key].notna(), None).to_numpy()
            values = np.where(pd.isna(values), column, values)
        return values

    foot, bicycle, motorroad = tag("foot"), tag("bicycle"), tag("motorroad")
    # access=private / no: closed to the public, contributors cannot enter (unless the mode
    # is allowed explicitly); access=destination / customers / permissive stay open
    closed = np.isin(np.array([str(v).split("|")[0] if v is not None else None for v in tag("access")],
                              dtype=object), ["private", "no"])
    allows = ["yes", "designated", "permissive"]
    motor = np.array([t.get("motor_vehicle") or t.get("motorcar") or t.get("vehicle") for t in tags], dtype=object)
    sidewalk = np.array([t.get("sidewalk") or t.get("sidewalk:both") for t in tags], dtype=object)
    has_sidewalk = np.isin(sidewalk, ["both", "left", "right", "yes"]) | np.array(
        [t.get("sidewalk:left") == "yes" or t.get("sidewalk:right") == "yes" for t in tags], dtype=bool)
    layer = pd.to_numeric(pd.Series(tag("layer")), errors="coerce").fillna(0).to_numpy()
    elevated = (~np.isin(tag("bridge"), [None, "no"])) | (~np.isin(tag("tunnel"), [None, "no"])) | (layer != 0)
    link = np.char.endswith(highway.astype(str), "_link")

    no_walk = (np.isin(highway, VEHICLE_ONLY_HIGHWAYS) | np.isin(foot, ["no", "use_sidepath"])
               | (motorroad == "yes")
               | (np.isin(highway, STREET_HIGHWAYS) & np.isin(sidewalk, ["separate", "no", "none"]))
               | (link & elevated & ~has_sidewalk))
    walk = (~no_walk & ~closed) | np.isin(foot, allows)
    no_bike = (np.isin(highway, NO_BIKE_HIGHWAYS) | (motorroad == "yes")
               | np.isin(bicycle, ["no", "use_sidepath"]))
    bike = (~no_bike & ~closed) | np.isin(bicycle, allows)
    no_car = (((np.isin(highway, FOOT_HIGHWAYS) | ((highway == "track") & (tag("tracktype") != "grade1")))
               & ~np.isin(highway, list(car_allow)))
              | np.isin(np.array([t.get("motor_vehicle") or t.get("motorcar") for t in tags], dtype=object),
                        ["no", "private"]) & ~closed)
    car = ~no_car & (~closed | np.isin(motor, allows))
    return {"foot": walk, "bike": bike, "car": car}


def _tag_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _sequence_members(frame: pd.DataFrame, chains) -> list[np.ndarray]:
    """The chains of each sequence_id joined in their order."""
    sequence = frame["sequence_id"].astype(str).to_numpy()
    members: dict[str, list[np.ndarray]] = {}
    for chain in chains:
        members.setdefault(sequence[chain[0]], []).append(chain)
    return [np.concatenate(parts) for parts in members.values()]


def _travel_modes(frame: pd.DataFrame, chains, pts, window_s: float = 10.0,
                  max_window_s: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Travel mode (foot / bike / car) and 95th-percentile speed (km/h) per image, one per sequence_id.

    Speeds: straight-line distance / time over windows of >= ``window_s`` seconds (robust to
    whole-second timestamps and GPS zigzag); windows longer than ``max_window_s`` span a gap
    and are skipped. foot: v50 < 6 and v95 < 10 km/h; car: v95 > 25 km/h - almost every real
    drive passes 25 km/h at least once; bike: everything else that moves (bikes, scooters,
    joggers); car without a usable speed (single images, equal timestamps).
    """
    modes = np.full(len(pts), "car", dtype=object)
    v95 = np.full(len(pts), np.nan)
    stamps = pd.to_datetime(frame["captured_at"], errors="coerce", utc=True).dt.tz_localize(None).to_numpy()
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    for idx in _sequence_members(frame, chains):
        t = (stamps[idx] - stamps[idx][0]) / np.timedelta64(1, "s")
        if np.isnan(t).any():
            continue
        end = np.searchsorted(t, t + window_s, side="left")
        start = np.flatnonzero(end < len(t))
        end = end[start]
        dt = t[end] - t[start]
        keep = (dt > 0) & (dt <= max_window_s)
        if keep.any():
            kmh = np.hypot(x[idx][end[keep]] - x[idx][start[keep]], y[idx][end[keep]] - y[idx][start[keep]]) / dt[keep] * 3.6
        elif t[-1] > 0:  # shorter than one window
            kmh = np.array([np.hypot(x[idx][-1] - x[idx][0], y[idx][-1] - y[idx][0]) / t[-1] * 3.6])
        else:
            continue
        median, peak = round(float(np.median(kmh)), 1), round(float(np.percentile(kmh, 95)), 1)
        v95[idx] = peak
        if median < 6 and peak < 10:
            modes[idx] = "foot"
        elif peak <= 25:
            modes[idx] = "bike"
    return modes, v95


# --------------------------------------------------------------------------- #
# camera heading
# --------------------------------------------------------------------------- #
def _camera_heading(frame: pd.DataFrame) -> np.ndarray | None:
    """Camera heading in degrees per image, NaN for 360-degree images (no direction)."""
    if "heading" not in frame:
        return None
    heading = pd.to_numeric(frame["heading"], errors="coerce").to_numpy(dtype=float)
    if "is_360" in frame:
        heading = np.where(frame["is_360"].fillna(False).astype(bool).to_numpy(), np.nan, heading)
    return heading


def _movement(chain, x, y, half_window: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Direction of movement per image of a chain: from ``half_window`` images before to after."""
    lo = np.clip(np.arange(len(chain)) - half_window, 0, len(chain) - 1)
    hi = np.clip(np.arange(len(chain)) + half_window, 0, len(chain) - 1)
    return x[chain][hi] - x[chain][lo], y[chain][hi] - y[chain][lo]


def _trusted_heading(heading: np.ndarray, chains, pts, min_move_m: float = 4.0) -> np.ndarray:
    """Keep the heading only for chains where it follows the direction of movement.

    Per chain: the movement bearing (at least ``min_move_m``) is compared with the camera
    heading, direction-free (mod 180, a rear camera counts as fine). If the median difference
    is above HEADING_TRUST_DEG (a wrong or sideways compass, phone in a pocket) the chain's
    heading is set to NaN. Chains with too little movement to check keep their heading.
    """
    out = heading.astype(float).copy()
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    for chain in chains:
        dx, dy = _movement(chain, x, y)
        ok = (np.hypot(dx, dy) >= min_move_m) & ~np.isnan(heading[chain])
        if ok.sum() < 3:
            continue
        move = np.degrees(np.arctan2(dx[ok], dy[ok]))
        diff = np.abs((heading[chain][ok] - move + 90) % 180 - 90)
        if np.median(diff) > HEADING_TRUST_DEG:
            out[chain] = np.nan
    return out


def _bearing(lines, pts, half_m: float, mod: float) -> np.ndarray:
    """Bearing in degrees of each line around the point closest to ``pts``, over +-``half_m``."""
    at = shapely.line_locate_point(lines, pts)
    length = shapely.length(lines)
    a = shapely.line_interpolate_point(lines, np.clip(at - half_m, 0, length))
    b = shapely.line_interpolate_point(lines, np.clip(at + half_m, 0, length))
    return np.degrees(np.arctan2(shapely.get_x(b) - shapely.get_x(a), shapely.get_y(b) - shapely.get_y(a))) % mod


# --------------------------------------------------------------------------- #
# fast map matching
# --------------------------------------------------------------------------- #
def split_at_junctions(lines) -> tuple[np.ndarray, np.ndarray, list, list]:
    """Split road lines at junctions (vertices shared by 2+ roads, and road ends).

    Returns edge lines, the road index of each edge, and the start/end junction
    key of each edge. Coordinates are rounded to 1 cm (projected metres) to find
    shared vertices; ohsome extractions carry no OSM node ids.
    """
    counts: dict[tuple[float, float], int] = {}
    road_coords = []
    for line in lines:
        coords = [(round(x, 2), round(y, 2)) for x, y in line.coords]
        road_coords.append(coords)
        for key in set(coords):
            counts[key] = counts.get(key, 0) + 1

    edges, edge_road = [], []
    starts: list[tuple[float, float]] = []
    ends: list[tuple[float, float]] = []
    for road_index, coords in enumerate(road_coords):
        start = 0
        for i in range(1, len(coords)):
            if i == len(coords) - 1 or counts[coords[i]] > 1:
                piece = coords[start : i + 1]
                if len(piece) >= 2 and piece[0] != piece[-1] or len(piece) > 2:
                    edges.append(shapely.LineString(piece))
                    edge_road.append(road_index)
                    starts.append(piece[0])
                    ends.append(piece[-1])
                start = i
    edge_array = np.empty(len(edges), dtype=object)
    edge_array[:] = edges
    return edge_array, np.array(edge_road, dtype=np.int64), starts, ends


def _fmm(chains, pts, lines, modes, access) -> tuple[np.ndarray, str]:
    """Road index per image and the match method ("nearest" only if no road has a usable edge)."""
    edges, edge_road, starts, ends = split_at_junctions(lines)
    if len(edges) == 0:
        return shapely.STRtree(lines).query_nearest(pts, all_matches=False, return_distance=False)[1], "nearest"
    node_id: dict = {}
    u = np.array([node_id.setdefault(key, len(node_id)) for key in starts])
    v = np.array([node_id.setdefault(key, len(node_id)) for key in ends])
    length = shapely.length(edges)

    # candidates: every edge within RADIUS_M (else the single nearest edge) ...
    tree = shapely.STRtree(edges)
    point_idx, edge_idx = tree.query(pts, predicate="dwithin", distance=RADIUS_M)
    missing = np.setdiff1d(np.arange(len(pts)), point_idx)
    if len(missing):
        nearest = tree.query_nearest(pts[missing], all_matches=False, return_distance=False)
        point_idx = np.concatenate([point_idx, missing[nearest[0]]])
        edge_idx = np.concatenate([edge_idx, nearest[1]])
    distance = shapely.distance(pts[point_idx], edges[edge_idx])
    # ... of the image's travel mode, unless an image would have none left ...
    allowed = np.ones(len(point_idx), dtype=bool)
    for mode, mask in access.items():
        sel = modes[point_idx] == mode
        allowed[sel] = mask[edge_road[edge_idx[sel]]]
    own = np.bincount(point_idx, weights=allowed, minlength=len(pts))
    keep = allowed | (own[point_idx] == 0)
    point_idx, edge_idx, distance = point_idx[keep], edge_idx[keep], distance[keep]
    # ... the CANDIDATES nearest
    order = np.lexsort((distance, point_idx))
    point_idx, edge_idx, distance = point_idx[order], edge_idx[order], distance[order]
    keep = np.arange(len(point_idx)) - np.searchsorted(point_idx, point_idx) < CANDIDATES
    point_idx, edge_idx, distance = point_idx[keep], edge_idx[keep], distance[keep]
    bounds = np.searchsorted(point_idx, np.arange(len(pts) + 1))
    offset = shapely.line_locate_point(edges[edge_idx], pts[point_idx])  # metres from the edge start

    # emission: distance, and the camera looking along the edge (direction-free)
    emission = -0.5 * (distance / SIGMA_M) ** 2

    # single images: best emission; chains: Viterbi
    best = np.array([bounds[p] + int(np.argmax(emission[bounds[p]:bounds[p + 1]])) for p in range(len(pts))])
    graph = _graph(u, v, length, len(node_id))
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    _viterbi(best, chains, bounds, edge_idx, offset, emission, u, v, length, graph, x, y)
    return edge_road[edge_idx[best]], "fmm"


def _graph(u, v, length, n_nodes) -> csr_matrix:
    """Undirected CSR graph of the edge ends; parallel edges keep the shortest length."""
    a, b, w = np.r_[u, v], np.r_[v, u], np.r_[length, length]
    order = np.lexsort((w, b, a))
    a, b, w = a[order], b[order], w[order]
    first = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
    return csr_matrix((np.maximum(w[first], 1e-9), (a[first], b[first])), shape=(n_nodes, n_nodes))


def _viterbi(best, chains, bounds, edge_idx, offset, emission, u, v, length, graph, x, y,
             block_pairs=500_000, row_budget=5_000_000) -> None:
    """FMM Viterbi with every transition from precomputed shortest distances (vectorised).

    Per block of chains: (1) all candidate pairs of consecutive images, (2) the node pairs
    their 4 edge-end combinations need, (3) one bounded Dijkstra per distinct source node
    (in batches), (4) transition = min(d, l) / max(d, l) for every pair at once,
    (5) Viterbi per chain on the ready matrices.
    """
    counts = np.diff(bounds)
    batch = max(1, int(row_budget // max(graph.shape[0], 1)))
    i = 0
    while i < len(chains):  # blocks of chains, so the pair arrays stay small
        block, n_pairs = [], 0
        while i < len(chains) and (not block or n_pairs < block_pairs):
            c = chains[i]
            n_pairs += int((counts[c[:-1]] * counts[c[1:]]).sum())
            block.append(c)
            i += 1
        a_pos = np.concatenate([c[:-1] for c in block])
        b_pos = np.concatenate([c[1:] for c in block])
        nb = counts[b_pos]
        per = counts[a_pos] * nb
        start = np.r_[0, np.cumsum(per)[:-1]]
        step = np.repeat(np.arange(len(a_pos)), per)
        within = np.arange(per.sum()) - start[step]
        ci = bounds[a_pos][step] + within // nb[step]  # candidate of the earlier image
        cj = bounds[b_pos][step] + within % nb[step]   # candidate of the later image
        ea, eb = edge_idx[ci], edge_idx[cj]
        to_u, to_v = offset[ci], length[ea] - offset[ci]
        from_u, from_v = offset[cj], length[eb] - offset[cj]
        src = np.concatenate([u[ea], u[ea], v[ea], v[ea]])
        tgt = np.concatenate([u[eb], v[eb], u[eb], v[eb]])
        sources, row = np.unique(src, return_inverse=True)
        dist = np.full(len(src), np.inf)
        order = np.argsort(row, kind="stable")
        row_sorted = row[order]
        for s0 in range(0, len(sources), batch):
            table = dijkstra(graph, directed=False, indices=sources[s0:s0 + batch], limit=DELTA_M)
            lo, hi = np.searchsorted(row_sorted, [s0, s0 + batch])
            sel = order[lo:hi]
            dist[sel] = table[row[sel] - s0, tgt[sel]]
        n = len(ci)
        uu, uv, vu, vv = dist[:n], dist[n:2 * n], dist[2 * n:3 * n], dist[3 * n:]
        network = np.minimum.reduce([to_u + uu + from_u, to_u + uv + from_v, to_v + vu + from_u, to_v + vv + from_v])
        same = ea == eb
        network[same] = np.abs(offset[cj][same] - offset[ci][same])
        d = np.hypot(x[b_pos] - x[a_pos], y[b_pos] - y[a_pos])[step]
        longer = np.maximum(d, network)
        with np.errstate(divide="ignore", invalid="ignore"):
            tp = np.where(longer == 0, 1.0, np.where(np.isfinite(network), np.minimum(d, network) / longer, 0.0))
        trans = np.log(np.maximum(tp, 1e-6))

        k_step = 0
        for c in block:
            previous = np.arange(bounds[c[0]], bounds[c[0] + 1])
            total = emission[previous].copy()
            back = []
            for b in c[1:]:
                current = np.arange(bounds[b], bounds[b + 1])
                t = trans[start[k_step]:start[k_step] + per[k_step]].reshape(len(previous), len(current))
                scores = total[:, None] + t
                arg = np.argmax(scores, axis=0)
                back.append(arg)
                total = scores[arg, np.arange(len(current))] + emission[current]
                previous = current
                k_step += 1
            k = int(np.argmax(total))
            for j in range(len(c) - 1, -1, -1):
                best[c[j]] = bounds[c[j]] + k
                if j:
                    k = int(back[j - 1][k])


# --------------------------------------------------------------------------- #
# post-processing
# --------------------------------------------------------------------------- #
def _smooth_foot_excursions(road_of, chains, modes, pts, lines) -> None:
    """In foot chains, a short run on way B between two runs on the same way A (A, B, A)
    is put back on A: fewer than FOOT_MIN_RUN images or shorter than FOOT_MIN_RUN_M along
    the walk, and every image of it within MAX_DISTANCE_M of A. A pedestrian on a sidewalk
    does not cross to the road or the other sidewalk for a few metres and come back."""
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    for chain in chains:
        if len(chain) < 3 or modes[chain[0]] != "foot":
            continue
        for _ in range(3):  # a few passes: removing one excursion can reveal the next
            ways = road_of[chain]
            change = np.flatnonzero(np.diff(ways) != 0) + 1
            starts = np.r_[0, change]
            ends = np.r_[change, len(chain)]
            fixed = False
            for i in range(1, len(starts) - 1):
                a, b = starts[i], ends[i]
                before, after = ways[starts[i - 1]], ways[starts[i + 1]]
                if before != after:
                    continue
                run = chain[a:b]
                walked = float(np.hypot(np.diff(x[chain[a - 1:b + 1]]), np.diff(y[chain[a - 1:b + 1]])).sum())
                if len(run) >= FOOT_MIN_RUN and walked >= FOOT_MIN_RUN_M:
                    continue
                if (shapely.distance(pts[run], lines[before]) <= MAX_DISTANCE_M).all():
                    road_of[run] = before
                    fixed = True
            if not fixed:
                break


def _drop_off_way_images(road_of, chains, modes, pts, lines, min_move_m: float = 4.0, min_run: int = 3) -> None:
    """Foot / bike chains: images that do not follow their matched way become unmatched (-1).

    An image is off its way when it is more than OFF_WAY_OFFSET_M from it and its direction of
    movement (at least ``min_move_m``) differs from the way's direction there by more than
    OFF_WAY_ANGLE_DEG (direction-free). Only runs of at least ``min_run`` such images count,
    so a single noisy step does not. A walk parallel to a street at a steady offset (an
    unmapped sidewalk) keeps the street; a path cutting across a courtyard does not.
    """
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    for chain in chains:
        if len(chain) < 7 or modes[chain[0]] not in ("foot", "bike"):
            continue
        dx, dy = _movement(chain, x, y)
        line = lines[road_of[chain]]
        way_bearing = _bearing(line, pts[chain], 3, 360)
        move_bearing = np.degrees(np.arctan2(dx, dy))
        diff = np.abs((move_bearing - way_bearing + 90) % 180 - 90)  # 0..90, direction-free
        off = ((shapely.distance(pts[chain], line) > OFF_WAY_OFFSET_M) & (np.hypot(dx, dy) >= min_move_m)
               & (diff > OFF_WAY_ANGLE_DEG))
        # keep runs of >= min_run off images
        change = np.flatnonzero(np.diff(off.astype(int)) != 0) + 1
        for s0, e0 in zip(np.r_[0, change], np.r_[change, len(off)]):
            if off[s0] and e0 - s0 >= min_run:
                road_of[chain[s0:e0]] = -1
