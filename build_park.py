#!/usr/bin/env python3
"""
build_park.py — Full-Scale 3D MuJoCo 4.0 Highams Park Builder (OSM + DEFRA 1m LiDAR DTM)

Builds a clean, true 1:1 full-scale 3D MuJoCo representation of Highams Park strictly
clipped to the real park boundary from `mapping data/*.osm` and real 3D elevation from
the DEFRA 1m LiDAR DTM `.tif` in `mapping data/`. Does NOT use any raw satellite photo.

Exports:
  - park.xml               : MuJoCo 4.0 MJCF with full-scale 3D <hfield> & matte stylized texture
  - park_ground_tex.png    : 2048x2048 procedural satellite-style OSM top-down map texture
  - park_heightfield.npy   : float32 (nrow, ncol) world elevation grid (north-to-south)
  - park_heightfield.json  : heightfield bounds, resolution, z_min/z_max/z_lake metadata
  - park_litter.json       : 50-60 clustered, walkable, terrain-snapped litter items
  - park_bins.json         : 15 colour-coded sorting bins (5 hubs x 3 categories)
  - park_obstacles.json    : park boundary polygons, full lake polygons/circles, woodland/fences/props

Usage:
    python build_park.py
    python build_park.py --litter 56 --tex-size 2048
"""

from __future__ import annotations

import argparse
import json
import math
import random
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Image.MAX_IMAGE_PIXELS = None

try:
    from scipy import ndimage as _scipy_ndimage
    _HAS_SCIPY = True
except ImportError:
    _scipy_ndimage = None
    _HAS_SCIPY = False

Point2D = Tuple[float, float]
Segment2D = Tuple[Point2D, Point2D]

DEFAULT_MAPPING_DIR = Path("mapping data")
DEFAULT_NUM_LITTER = 56          # 50-60 clustered litter items across walkable park areas
DEFAULT_TEX_SIZE = 2048          # Crisp 2048x2048 procedural stylized satellite texture
DEFAULT_HFIELD_MAX_RES = 257     # High-resolution non-square <hfield> (~3.9m grid spacing)
DEFAULT_PARK_MARGIN_M = 28.0     # Clean muted framing border around full park silhouette
LAKE_WATER_Z = 0.0               # Flat Highams Park Lake surface datum in MuJoCo world meters

# Map internal bin style keys to canonical fleet/AI categories
BIN_CATEGORY_MAP: Dict[str, str] = {
    "recycling": "RECYCLABLE",
    "nonrecycling": "NON_RECYCLABLE",
    "hazardous": "HAZARDOUS",
}

# Photorealistic Google Scanned Objects litter catalog (assets/litter/gso_*.obj + *_tex.png)
LITTER_CATALOG: List[Dict[str, Any]] = [
    {
        "stem": "gso_medicine_bottle",
        "obj": "assets/litter/gso_medicine_bottle.obj",
        "tex": "assets/litter/gso_medicine_bottle_tex.png",
        "category": "HAZARDOUS",
        "scale": 1.25,
    },
    {
        "stem": "gso_ewaste_mouse",
        "obj": "assets/litter/gso_ewaste_mouse.obj",
        "tex": "assets/litter/gso_ewaste_mouse_tex.png",
        "category": "HAZARDOUS",
        "scale": 1.35,
    },
    {
        "stem": "gso_glass_bottle",
        "obj": "assets/litter/gso_glass_bottle.obj",
        "tex": "assets/litter/gso_glass_bottle_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.20,
    },
    {
        "stem": "gso_metal_coffee_can",
        "obj": "assets/litter/gso_metal_coffee_can.obj",
        "tex": "assets/litter/gso_metal_coffee_can_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.35,
    },
    {
        "stem": "gso_glass_coffee_jar",
        "obj": "assets/litter/gso_glass_coffee_jar.obj",
        "tex": "assets/litter/gso_glass_coffee_jar_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.20,
    },
    {
        "stem": "gso_cardboard_box",
        "obj": "assets/litter/gso_cardboard_box.obj",
        "tex": "assets/litter/gso_cardboard_box_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.15,
    },
    {
        "stem": "gso_disposable_cup",
        "obj": "assets/litter/gso_disposable_cup.obj",
        "tex": "assets/litter/gso_disposable_cup_tex.png",
        "category": "NON_RECYCLABLE",
        "scale": 1.65,
    },
    {
        "stem": "gso_candy_wrapper",
        "obj": "assets/litter/gso_candy_wrapper.obj",
        "tex": "assets/litter/gso_candy_wrapper_tex.png",
        "category": "NON_RECYCLABLE",
        "scale": 1.35,
    },
]


# ---------------------------------------------------------------------------
# Auto-Discovery of OSM & DEFRA LiDAR DTM inside `mapping data/`
# ---------------------------------------------------------------------------

def discover_mapping_assets(
    mapping_dir: Path,
    osm_override: Optional[Path] = None,
) -> Dict[str, Optional[Path]]:
    """
    Scan `mapping data/` recursively for the `.osm` file, DEFRA 1m LiDAR DTM
    `.tif` (+ sibling `.tfw`), and optional satellite reference image (used ONLY
    to detect real unmapped meadow tree locations — never draped onto terrain).
    """
    found: Dict[str, Optional[Path]] = {
        "osm": None,
        "dtm_tif": None,
        "dtm_tfw": None,
        "sat_ref": None,
    }
    if osm_override is not None and osm_override.exists():
        found["osm"] = osm_override

    if mapping_dir.exists() and mapping_dir.is_dir():
        all_files = sorted(mapping_dir.rglob("*"))
        if found["osm"] is None:
            osm_files = [p for p in all_files if p.is_file() and p.suffix.lower() == ".osm"]
            if osm_files:
                osm_files.sort(key=lambda p: (0 if "highams" in p.name.lower() else 1, -p.stat().st_size))
                found["osm"] = osm_files[0]

        tif_files = [p for p in all_files if p.is_file() and p.suffix.lower() in (".tif", ".tiff")]
        if tif_files:
            tif_files.sort(key=lambda p: (0 if "dtm" in p.name.lower() else 1, -p.stat().st_size))
            found["dtm_tif"] = tif_files[0]
            tfw_cand = found["dtm_tif"].with_suffix(".tfw")
            if tfw_cand.exists():
                found["dtm_tfw"] = tfw_cand

        sat_files = [
            p for p in all_files
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg") and "tex" not in p.stem.lower()
        ]
        if sat_files:
            sat_files.sort(key=lambda p: (0 if "highams" in p.name.lower() else 1, -p.stat().st_size))
            found["sat_ref"] = sat_files[0]

    if found["osm"] is None and Path("highams_park.osm").exists():
        found["osm"] = Path("highams_park.osm")
    return found


def detect_meadow_trees_from_reference(
    sat_path: Optional[Path],
    osm_bounds: Tuple[float, float, float, float],
    meadow_polys_ll: Sequence[Sequence[Tuple[float, float]]],
    meadow_paths_ll: Sequence[Sequence[Tuple[float, float]]],
    excl_polys_ll: Sequence[Sequence[Tuple[float, float]]],
    center_lat: float,
    center_lon: float,
) -> List[Tuple[float, float, float]]:
    """
    Detect real specimen trees & copses inside the open Highams Park meadow from
    the reference aerial image (OSM only maps 1 tree node in the meadow).
    The raw photo is NEVER draped — only dark-canopy blob coordinates are extracted.
    Returns list of `(world_x, world_y, canopy_radius_m)`.
    """
    if sat_path is None or not sat_path.exists() or not meadow_polys_ll or not _HAS_SCIPY or _scipy_ndimage is None:
        return []

    im = Image.open(sat_path).convert("RGB")
    W, H = im.size
    arr = np.asarray(im, dtype=np.float32)

    lat_ref, lon_ref = 51.610, 0.010
    m_lat = 110540.0
    m_lon = 111320.0 * math.cos(math.radians(51.611))

    # 1. Align reference image to OSM meadow footpaths (fast vectorized search)
    b_minlat, b_minlon, b_maxlat, b_maxlon = osm_bounds
    mpp_init = ((b_maxlat - b_minlat) * m_lat) / max(1, H)
    cx_init = W * 0.5 + (lon_ref - 0.5 * (b_minlon + b_maxlon)) * m_lon / mpp_init
    cy_init = H * 0.5 - (lat_ref - 0.5 * (b_minlat + b_maxlat)) * m_lat / mpp_init
    cx_px, cy_px, mpp = cx_init, cy_init, mpp_init

    sample_pts: List[Tuple[float, float]] = []
    for pts in meadow_paths_ll:
        for i in range(len(pts) - 1):
            la0, lo0 = pts[i]
            la1, lo1 = pts[i + 1]
            x0, y0 = (lo0 - lon_ref) * m_lon, (la0 - lat_ref) * m_lat
            x1, y1 = (lo1 - lon_ref) * m_lon, (la1 - lat_ref) * m_lat
            if x0 < 70.0 and x1 < 70.0:
                continue
            L = math.hypot(x1 - x0, y1 - y0)
            n_sub = max(1, int(L / 2.5))
            for k in range(n_sub + 1):
                t = k / n_sub
                sample_pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    if len(sample_pts) >= 40:
        pts_np = np.asarray(sample_pts, dtype=np.float64)
        bright = arr.mean(axis=2)
        sat = arr.max(axis=2) - arr.min(axis=2)
        score_img = np.clip((bright - 130.0) / 80.0, 0.0, 1.0) * np.clip((45.0 - sat) / 35.0, 0.0, 1.0)
        emask = np.zeros((H, W), dtype=np.float32)
        emask[int(H * 0.30):int(H * 0.93), int(W * 0.35):int(W * 0.86)] = 1.0
        score_img *= emask

        best_s = -1.0
        best_p = (cx_px, cy_px, mpp)
        for cand_mpp in np.linspace(mpp_init * 0.90, mpp_init * 1.10, 17):
            for dcx in np.linspace(-45.0, 25.0, 15):
                for dcy in np.linspace(-35.0, 35.0, 15):
                    px = np.round(cx_init + dcx + pts_np[:, 0] / cand_mpp).astype(np.int32)
                    py = np.round(cy_init + dcy - pts_np[:, 1] / cand_mpp).astype(np.int32)
                    val = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                    if val.sum() < 30:
                        continue
                    s = float(score_img[py[val], px[val]].mean())
                    if s > best_s:
                        best_s = s
                        best_p = (cx_init + dcx, cy_init + dcy, float(cand_mpp))
        cx0, cy0, mpp0 = best_p
        for cand_mpp in np.linspace(mpp0 - 0.02, mpp0 + 0.02, 17):
            for dcx in np.linspace(-4.0, 4.0, 17):
                for dcy in np.linspace(-4.0, 4.0, 17):
                    px = np.round(cx0 + dcx + pts_np[:, 0] / cand_mpp).astype(np.int32)
                    py = np.round(cy0 + dcy - pts_np[:, 1] / cand_mpp).astype(np.int32)
                    val = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                    if val.sum() < 30:
                        continue
                    s = float(score_img[py[val], px[val]].mean())
                    if s > best_s:
                        best_s = s
                        best_p = (cx0 + dcx, cy0 + dcy, float(cand_mpp))
        if best_s > 0.05:
            cx_px, cy_px, mpp = best_p

    def ll_to_px(lat: float, lon: float) -> Tuple[float, float]:
        return (cx_px + (lon - lon_ref) * m_lon / mpp, cy_px - (lat - lat_ref) * m_lat / mpp)

    # 2. Build open-meadow mask excluding playgrounds, cafe, buildings, and footpaths
    meadow_im = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(meadow_im)
    for poly in meadow_polys_ll:
        pts = [ll_to_px(la, lo) for la, lo in poly]
        if len(pts) >= 3:
            dm.polygon(pts, fill=255)

    excl_im = Image.new("L", (W, H), 0)
    de = ImageDraw.Draw(excl_im)
    for poly in excl_polys_ll:
        pts = [ll_to_px(la, lo) for la, lo in poly]
        if len(pts) >= 3:
            de.polygon(pts, fill=255)
            de.line(pts + [pts[0]], fill=255, width=10)
    for pts_ll in meadow_paths_ll:
        pts = [ll_to_px(la, lo) for la, lo in pts_ll]
        if len(pts) >= 2:
            de.line(pts, fill=255, width=7)

    meadow_mask = (np.asarray(meadow_im) > 128) & (np.asarray(excl_im) < 128)
    meadow_mask = _scipy_ndimage.binary_erosion(meadow_mask, iterations=3)
    if not meadow_mask.any():
        return []

    # 3. Fast local grass-baseline subtraction to detect dark tree canopies & copses
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # Estimate local sunlit grass luminance cleanly via masked Gaussian dilation + smooth
    # (100x faster than 35x35 percentile_filter, < 25ms!)
    grass_high = _scipy_ndimage.maximum_filter(lum, size=15)
    grass_base = _scipy_ndimage.gaussian_filter(grass_high, sigma=12.0)
    darkness = grass_base - lum
    dark_smooth = _scipy_ndimage.gaussian_filter(darkness, sigma=1.6)

    # Catch both green oak/beech canopies and dark copper-beech/deep-shadow canopies
    is_canopy = meadow_mask & (dark_smooth > 28.0) & (lum < 136.0) & ((g - b) >= -10.0)
    is_canopy = _scipy_ndimage.binary_opening(is_canopy, iterations=1)

    max_filt = _scipy_ndimage.maximum_filter(dark_smooth, size=9)
    peaks = is_canopy & (dark_smooth == max_filt) & (dark_smooth > 32.0)
    pys, pxs = np.where(peaks)

    order = np.argsort(-dark_smooth[pys, pxs])
    detected_px: List[Tuple[float, float, float]] = []
    for idx in order:
        px, py = float(pxs[idx]), float(pys[idx])
        if any(math.hypot(px - dx, py - dy) < 7.8 for dx, dy, _ in detected_px):
            continue
        strength = float(dark_smooth[int(py), int(px)])
        rad_m = (3.4 + min(3.4, (strength - 32.0) * 0.065)) * mpp
        detected_px.append((px, py, rad_m))

    # Convert pixel detections back to world meters relative to (center_lat, center_lon)
    m_lon_c = 111320.0 * math.cos(math.radians(center_lat))
    out_world: List[Tuple[float, float, float]] = []
    for px, py, rad_m in detected_px:
        lon = lon_ref + (px - cx_px) * mpp / m_lon
        lat = lat_ref + (cy_px - py) * mpp / m_lat
        wx = (lon - center_lon) * m_lon_c
        wy = (lat - center_lat) * m_lat
        out_world.append((wx, wy, rad_m))

    return out_world


# ---------------------------------------------------------------------------
# 2D Geometry Utilities
# ---------------------------------------------------------------------------

def signed_area(poly: Sequence[Point2D]) -> float:
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def clean_polygon(poly: Sequence[Point2D], eps: float = 1e-3) -> List[Point2D]:
    if not poly:
        return []
    out: List[Point2D] = []
    for p in poly:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > eps:
            out.append(p)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps:
        out.pop()
    return out


def point_in_polygon(pt: Point2D, poly: Sequence[Point2D]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def point_to_segment_dist(pt: Point2D, a: Point2D, b: Point2D) -> float:
    px, py = pt
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_to_polygon_edge_dist(pt: Point2D, poly: Sequence[Point2D]) -> float:
    n = len(poly)
    if n < 2:
        return float("inf")
    best = float("inf")
    for i in range(n):
        d = point_to_segment_dist(pt, poly[i], poly[(i + 1) % n])
        if d < best:
            best = d
    return best


def nearest_point_on_segments(
    pt: Point2D, segments: Sequence[Segment2D]
) -> Tuple[float, Point2D, Tuple[float, float]]:
    best_dist = float("inf")
    best_pt = pt
    best_tan = (1.0, 0.0)
    px, py = pt
    for a, b in segments:
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            continue
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (seg_len * seg_len)))
        cx, cy = ax + t * dx, ay + t * dy
        d = math.hypot(px - cx, py - cy)
        if d < best_dist:
            best_dist = d
            best_pt = (cx, cy)
            best_tan = (dx / seg_len, dy / seg_len)
    return best_dist, best_pt, best_tan


def _point_in_triangle(p: Point2D, a: Point2D, b: Point2D, c: Point2D) -> bool:
    def sign(p1: Point2D, p2: Point2D, p3: Point2D) -> float:
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1 = sign(p, a, b)
    d2 = sign(p, b, c)
    d3 = sign(p, c, a)
    has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
    has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
    return not (has_neg and has_pos)


def triangulate_polygon(poly: Sequence[Point2D]) -> Tuple[List[Point2D], List[Tuple[int, int, int]]]:
    pts = clean_polygon(poly)
    if len(pts) < 3:
        return [], []
    if signed_area(pts) < 0:
        pts = list(reversed(pts))

    filtered: List[Point2D] = []
    n = len(pts)
    for i in range(n):
        a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-7:
            filtered.append(b)
    pts = filtered
    if len(pts) < 3:
        return [], []

    indices = list(range(len(pts)))
    triangles: List[Tuple[int, int, int]] = []
    guard = 0
    max_iters = len(indices) * len(indices) + 50
    while len(indices) > 3 and guard < max_iters:
        guard += 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            ia, ib, ic = indices[(i - 1) % m], indices[i], indices[(i + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-9:
                continue
            if any(
                indices[j] not in (ia, ib, ic) and _point_in_triangle(pts[indices[j]], a, b, c)
                for j in range(m)
            ):
                continue
            triangles.append((ia, ib, ic))
            indices.pop(i)
            ear_found = True
            break
        if not ear_found:
            best_i = 0
            best_cross = -1e18
            for i in range(m):
                ia, ib, ic = indices[(i - 1) % m], indices[i], indices[(i + 1) % m]
                a, b, c = pts[ia], pts[ib], pts[ic]
                cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if cross > best_cross:
                    best_cross = cross
                    best_i = i
            ia, ib, ic = indices[(best_i - 1) % m], indices[best_i], indices[(best_i + 1) % m]
            if best_cross > 1e-12:
                triangles.append((ia, ib, ic))
            indices.pop(best_i)

    if len(indices) == 3:
        triangles.append((indices[0], indices[1], indices[2]))
    return pts, triangles


def make_prism_mesh_data(
    poly: Sequence[Point2D], z_bottom: float, z_top: float
) -> Optional[Tuple[str, str]]:
    pts, tris = triangulate_polygon(poly)
    if len(pts) < 3 or not tris:
        return None
    n = len(pts)
    verts = [f"{x:.4f} {y:.4f} {z_bottom:.4f}" for x, y in pts] + [
        f"{x:.4f} {y:.4f} {z_top:.4f}" for x, y in pts
    ]
    faces: List[str] = []
    for a, b, c in tris:
        faces.append(f"{n + a} {n + b} {n + c}")
    for a, b, c in tris:
        faces.append(f"{a} {c} {b}")
    for i in range(n):
        j = (i + 1) % n
        faces.append(f"{i} {j} {n + j}")
        faces.append(f"{i} {n + j} {n + i}")
    return "  ".join(verts), "  ".join(faces)


def polygon_obb(poly: Sequence[Point2D]) -> Tuple[float, float, float, float, float]:
    pts = clean_polygon(poly)
    if len(pts) < 3:
        cx = sum(p[0] for p in pts) / max(1, len(pts))
        cy = sum(p[1] for p in pts) / max(1, len(pts))
        return cx, cy, 1.0, 1.0, 0.0
    best_area = float("inf")
    best = (0.0, 0.0, 1.0, 1.0, 0.0)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        if math.hypot(dx, dy) < 1e-6:
            continue
        ang = math.atan2(dy, dx)
        ca, sa = math.cos(-ang), math.sin(-ang)
        rx = [p[0] * ca - p[1] * sa for p in pts]
        ry = [p[0] * sa + p[1] * ca for p in pts]
        minx, maxx = min(rx), max(rx)
        miny, maxy = min(ry), max(ry)
        w, h = maxx - minx, maxy - miny
        if w * h < best_area:
            best_area = w * h
            rcx, rcy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
            c2, s2 = math.cos(ang), math.sin(ang)
            best = (rcx * c2 - rcy * s2, rcx * s2 + rcy * c2, w, h, ang)
    return best


def obb_corners(cx: float, cy: float, width: float, depth: float, yaw: float) -> List[Point2D]:
    hx, hy = width * 0.5, depth * 0.5
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + lx * c - ly * s, cy + lx * s + ly * c) for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def point_in_obb(
    pt: Point2D, cx: float, cy: float, half_x: float, half_y: float, yaw: float, margin: float = 0.0
) -> bool:
    dx, dy = pt[0] - cx, pt[1] - cy
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= (half_x + margin) and abs(ly) <= (half_y + margin)


def lookat_xyaxes(pos: Tuple[float, float, float], target: Tuple[float, float, float]) -> str:
    fx, fy, fz = target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx / fn, fy / fn, fz / fn
    rx, ry, rz = fy, -fx, 0.0
    rn = math.hypot(rx, ry)
    rx, ry = (1.0, 0.0) if rn < 1e-6 else (rx / rn, ry / rn)
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    return f"{rx:.5f} {ry:.5f} 0.00000 {ux / un:.5f} {uy / un:.5f} {uz / un:.5f}"


def yaw_to_quat(yaw: float) -> str:
    return f"{math.cos(0.5 * yaw):.5f} 0 0 {math.sin(0.5 * yaw):.5f}"


def stitch_way_chains(way_node_lists: List[List[str]]) -> List[List[str]]:
    chains = [list(w) for w in way_node_lists if len(w) >= 2]
    rings: List[List[str]] = []
    while chains:
        curr = chains.pop(0)
        changed = True
        while changed and curr[0] != curr[-1]:
            changed = False
            for idx, cand in enumerate(chains):
                if curr[-1] == cand[0]:
                    curr.extend(cand[1:]); chains.pop(idx); changed = True; break
                if curr[-1] == cand[-1]:
                    curr.extend(reversed(cand[:-1])); chains.pop(idx); changed = True; break
                if curr[0] == cand[-1]:
                    curr = cand[:-1] + curr; chains.pop(idx); changed = True; break
                if curr[0] == cand[0]:
                    curr = list(reversed(cand[1:])) + curr; chains.pop(idx); changed = True; break
        rings.append(curr)
    return rings


# ---------------------------------------------------------------------------
# Geospatial Conversion (WGS84 -> OSGB36) & Real 3D Terrain Heightfield
# ---------------------------------------------------------------------------

def wgs84_to_osgb36(lat_deg: float, lon_deg: float) -> Tuple[float, float]:
    """WGS84 (lat, lon) -> OSGB36 British National Grid (Easting, Northing) in meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)

    a1, b1 = 6378137.0, 6356752.3141
    e2_1 = 1.0 - (b1 * b1) / (a1 * a1)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)
    nu1 = a1 / math.sqrt(1.0 - e2_1 * sin_lat * sin_lat)
    x1 = nu1 * cos_lat * cos_lon
    y1 = nu1 * cos_lat * sin_lon
    z1 = (1.0 - e2_1) * nu1 * sin_lat

    tx, ty, tz = -446.448, 125.157, -542.060
    s = 20.4894e-6
    rx = math.radians(-0.1502 / 3600.0)
    ry = math.radians(-0.2470 / 3600.0)
    rz = math.radians(-0.8421 / 3600.0)
    x2 = tx + (1.0 + s) * x1 - rz * y1 + ry * z1
    y2 = ty + rz * x1 + (1.0 + s) * y1 - rx * z1
    z2 = tz - ry * x1 + rx * y1 + (1.0 + s) * z1

    a2, b2 = 6377563.396, 6356256.909
    e2_2 = 1.0 - (b2 * b2) / (a2 * a2)
    p = math.hypot(x2, y2)
    lat2 = math.atan2(z2, p * (1.0 - e2_2))
    for _ in range(8):
        nu2 = a2 / math.sqrt(1.0 - e2_2 * math.sin(lat2) ** 2)
        lat2 = math.atan2(z2 + e2_2 * nu2 * math.sin(lat2), p)
    lon2 = math.atan2(y2, x2)

    F0 = 0.9996012717
    lat0, lon0 = math.radians(49.0), math.radians(-2.0)
    N0, E0 = -100000.0, 400000.0
    n = (a2 - b2) / (a2 + b2)
    n2, n3 = n * n, n * n * n

    sin_phi, cos_phi, tan_phi = math.sin(lat2), math.cos(lat2), math.tan(lat2)
    nu = a2 * F0 / math.sqrt(1.0 - e2_2 * sin_phi * sin_phi)
    rho = a2 * F0 * (1.0 - e2_2) / ((1.0 - e2_2 * sin_phi * sin_phi) ** 1.5)
    eta2 = nu / rho - 1.0

    Ma = (1.0 + n + 1.25 * n2 + 1.25 * n3) * (lat2 - lat0)
    Mb = (3.0 * n + 3.0 * n2 + 2.625 * n3) * math.sin(lat2 - lat0) * math.cos(lat2 + lat0)
    Mc = (1.875 * n2 + 1.875 * n3) * math.sin(2.0 * (lat2 - lat0)) * math.cos(2.0 * (lat2 + lat0))
    Md = (35.0 / 24.0) * n3 * math.sin(3.0 * (lat2 - lat0)) * math.cos(3.0 * (lat2 + lat0))
    M = b2 * F0 * (Ma - Mb + Mc - Md)

    I = M + N0
    II = (nu / 2.0) * sin_phi * cos_phi
    III = (nu / 24.0) * sin_phi * (cos_phi ** 3) * (5.0 - tan_phi ** 2 + 9.0 * eta2)
    IIIA = (nu / 720.0) * sin_phi * (cos_phi ** 5) * (61.0 - 58.0 * tan_phi ** 2 + tan_phi ** 4)
    IV = nu * cos_phi
    V = (nu / 6.0) * (cos_phi ** 3) * (nu / rho - tan_phi ** 2)
    VI = (nu / 120.0) * (cos_phi ** 5) * (
        5.0 - 18.0 * tan_phi ** 2 + tan_phi ** 4 + 14.0 * eta2 - 58.0 * (tan_phi ** 2) * eta2
    )

    dlon = lon2 - lon0
    return (
        E0 + IV * dlon + V * (dlon ** 3) + VI * (dlon ** 5),
        I + II * (dlon ** 2) + III * (dlon ** 4) + IIIA * (dlon ** 6),
    )


def _gaussian_smooth_2d(arr: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    if sigma <= 0.0:
        return arr.copy()
    if _HAS_SCIPY and _scipy_ndimage is not None:
        return _scipy_ndimage.gaussian_filter(arr, sigma=sigma, mode="nearest").astype(np.float32)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    kx = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (kx / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    padded2 = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), 0, padded2).astype(np.float32)


def _read_dtm_raster(
    tif_path: Path, tfw_path: Optional[Path]
) -> Optional[Tuple[np.ndarray, float, float, float, float]]:
    try:
        import rasterio  # type: ignore
        with rasterio.open(str(tif_path)) as src:
            arr = src.read(1).astype(np.float32)
            t = src.transform
            dx, dy = float(t.a), float(t.e)
            e0, n0 = float(t.c) + 0.5 * dx, float(t.f) + 0.5 * dy
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            return arr, dx, dy, e0, n0
    except Exception:
        pass

    tfw_vals: Optional[Tuple[float, float, float, float]] = None
    if tfw_path is not None and tfw_path.exists():
        lines = [float(ln.strip()) for ln in tfw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) >= 6:
            tfw_vals = (lines[0], lines[3], lines[4], lines[5])

    try:
        import tifffile  # type: ignore
        arr = tifffile.imread(str(tif_path)).astype(np.float32)
        if tfw_vals is not None:
            return arr, tfw_vals[0], tfw_vals[1], tfw_vals[2], tfw_vals[3]
    except Exception:
        pass

    if tfw_vals is not None:
        try:
            arr = np.array(Image.open(tif_path), dtype=np.float32)
            return arr, tfw_vals[0], tfw_vals[1], tfw_vals[2], tfw_vals[3]
        except Exception:
            pass
    return None


class TerrainField:
    """
    Non-square 2D heightfield matching MuJoCo `<hfield>` convention:
      - `heights`: float32 `(nrow, ncol)` in world meters
      - `row = 0` is `y = ymax` (North), `row = nrow - 1` is `y = ymin` (South)
      - `col = 0` is `x = xmin` (West),  `col = ncol - 1` is `x = xmax` (East)
    """

    def __init__(
        self,
        heights: np.ndarray,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        z_lake: float,
        source: str,
    ) -> None:
        self.heights = np.asarray(heights, dtype=np.float32)
        self.nrow, self.ncol = self.heights.shape
        self.xmin, self.xmax = float(xmin), float(xmax)
        self.ymin, self.ymax = float(ymin), float(ymax)
        self.z_lake = float(z_lake)
        self.source = source
        self.z_min = float(np.min(self.heights))
        self.z_max = float(np.max(self.heights))
        if self.z_max - self.z_min < 1e-4:
            self.z_max = self.z_min + 0.1

        dx = (self.xmax - self.xmin) / max(1, self.ncol - 1)
        dy = (self.ymax - self.ymin) / max(1, self.nrow - 1)
        gy, gx = np.gradient(self.heights, dy, dx)
        self.slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    def get_height(self, x: float, y: float) -> float:
        u = (x - self.xmin) / (self.xmax - self.xmin) * (self.ncol - 1)
        v = (self.ymax - y) / (self.ymax - self.ymin) * (self.nrow - 1)
        u = max(0.0, min(float(self.ncol - 1), u))
        v = max(0.0, min(float(self.nrow - 1), v))
        c0, r0 = int(math.floor(u)), int(math.floor(v))
        c1, r1 = min(self.ncol - 1, c0 + 1), min(self.nrow - 1, r0 + 1)
        fc, fr = u - c0, v - r0
        return (
            float(self.heights[r0, c0]) * (1.0 - fc) * (1.0 - fr)
            + float(self.heights[r0, c1]) * fc * (1.0 - fr)
            + float(self.heights[r1, c0]) * (1.0 - fc) * fr
            + float(self.heights[r1, c1]) * fc * fr
        )

    def get_slope_deg(self, x: float, y: float) -> float:
        u = (x - self.xmin) / (self.xmax - self.xmin) * (self.ncol - 1)
        v = (self.ymax - y) / (self.ymax - self.ymin) * (self.nrow - 1)
        c = max(0, min(self.ncol - 1, int(round(u))))
        r = max(0, min(self.nrow - 1, int(round(v))))
        return float(self.slope_deg[r, c])

    def normalized_elevation_string(self) -> str:
        span = self.z_max - self.z_min
        norm = np.clip((self.heights - self.z_min) / span, 0.0, 1.0)
        return " ".join(f"{float(v):.5f}" for v in norm.ravel())


def rasterize_polygons_mask(
    polys: Sequence[Sequence[Point2D]],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    nrow: int,
    ncol: int,
) -> np.ndarray:
    """Fast PIL-based rasterization of world polygons onto a `(nrow, ncol)` north-to-south bool mask."""
    im = Image.new("L", (ncol, nrow), 0)
    draw = ImageDraw.Draw(im)
    sx = (ncol - 1) / max(1e-6, xmax - xmin)
    sy = (nrow - 1) / max(1e-6, ymax - ymin)
    for poly in polys:
        if len(poly) < 3:
            continue
        pts = [((x - xmin) * sx, (ymax - y) * sy) for x, y in poly]
        draw.polygon(pts, fill=1)
    return np.asarray(im, dtype=bool)


def build_terrain_field(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    center_lat: float,
    center_lon: float,
    park_mask_polys: Sequence[Sequence[Point2D]],
    lake_outers: Sequence[Sequence[Point2D]],
    lake_islands: Sequence[Sequence[Point2D]],
    dtm_tif: Optional[Path],
    dtm_tfw: Optional[Path],
    max_res: int = DEFAULT_HFIELD_MAX_RES,
) -> TerrainField:
    """
    Build the full-scale 1:1 3D terrain heightfield from DEFRA 1m LiDAR DTM
    (falling back to a smooth lakeside hillside if unavailable).
    """
    span_x = xmax - xmin
    span_y = ymax - ymin
    if span_y >= span_x:
        nrow = max_res
        ncol = max(65, int(round(max_res * (span_x / span_y))) | 1)
    else:
        ncol = max_res
        nrow = max(65, int(round(max_res * (span_y / span_x))) | 1)

    m_per_deg_lat = 110540.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat))

    lats = center_lat + np.linspace(ymax, ymin, nrow, dtype=np.float64) / m_per_deg_lat
    lons = center_lon + np.linspace(xmin, xmax, ncol, dtype=np.float64) / m_per_deg_lon

    in_lake = rasterize_polygons_mask(lake_outers, xmin, xmax, ymin, ymax, nrow, ncol)
    in_island = rasterize_polygons_mask(lake_islands, xmin, xmax, ymin, ymax, nrow, ncol)
    water_only = in_lake & (~in_island)

    raw_grid: Optional[np.ndarray] = None
    source = "procedural_fallback"

    if dtm_tif is not None and dtm_tif.exists():
        loaded = _read_dtm_raster(dtm_tif, dtm_tfw)
        if loaded is not None:
            dtm_arr, dx_t, dy_t, e0_px, n0_px = loaded
            h_dtm, w_dtm = dtm_arr.shape
            sampled = np.full((nrow, ncol), np.nan, dtype=np.float32)
            for r in range(nrow):
                la = float(lats[r])
                for c in range(ncol):
                    lo = float(lons[c])
                    easting, northing = wgs84_to_osgb36(la, lo)
                    col_f = (easting - e0_px) / dx_t
                    row_f = (northing - n0_px) / dy_t
                    if 0.0 <= col_f <= w_dtm - 1.001 and 0.0 <= row_f <= h_dtm - 1.001:
                        c0, r0 = int(math.floor(col_f)), int(math.floor(row_f))
                        fc, fr = col_f - c0, row_f - r0
                        v00 = float(dtm_arr[r0, c0])
                        v01 = float(dtm_arr[r0, c0 + 1])
                        v10 = float(dtm_arr[r0 + 1, c0])
                        v11 = float(dtm_arr[r0 + 1, c0 + 1])
                        vals = [v for v in (v00, v01, v10, v11) if not math.isnan(v) and v > -100.0]
                        if len(vals) == 4:
                            sampled[r, c] = (
                                v00 * (1.0 - fc) * (1.0 - fr)
                                + v01 * fc * (1.0 - fr)
                                + v10 * (1.0 - fc) * fr
                                + v11 * fc * fr
                            )
                        elif vals:
                            sampled[r, c] = sum(vals) / len(vals)
            valid = np.isfinite(sampled) & (sampled > -100.0)
            if valid.mean() > 0.85:
                if not valid.all():
                    sampled[~valid] = float(np.median(sampled[valid]))
                raw_grid = sampled
                source = f"defra_lidar_1m:{dtm_tif.name}"

    if raw_grid is not None:
        z_lake_aod = float(np.percentile(raw_grid[water_only], 25)) if water_only.any() else float(np.percentile(raw_grid, 5))
        # True 1:1 elevation relative to flat lake surface (0.0m)
        z_world = (raw_grid - z_lake_aod).astype(np.float32)

        # Lightly smooth to remove LiDAR micro-spikes while preserving real topography
        heights = _gaussian_smooth_2d(z_world, sigma=1.1)

        # Keep exterior backdrop gently smoothed so the park sits cleanly in its landscape
        in_park = rasterize_polygons_mask(park_mask_polys, xmin, xmax, ymin, ymax, nrow, ncol)
        if (~in_park).any():
            ext_smooth = _gaussian_smooth_2d(heights, sigma=3.5)
            heights[~in_park] = ext_smooth[~in_park]

        # Ensure land outside the lake stays above flat water surface
        land_mask = ~water_only
        heights[land_mask] = np.maximum(heights[land_mask], LAKE_WATER_Z + 0.18)
        if in_island.any():
            heights[in_island] = np.maximum(heights[in_island], LAKE_WATER_Z + 0.65)

        # Carve clean lakebed beneath the flat water surface
        if water_only.any():
            if _HAS_SCIPY and _scipy_ndimage is not None:
                shore_dist = _scipy_ndimage.distance_transform_edt(water_only)
                depth_factor = np.clip(shore_dist / 3.0, 0.30, 1.0)
            else:
                depth_factor = np.ones_like(heights)
            heights[water_only] = LAKE_WATER_Z - 0.85 * depth_factor[water_only]
    else:
        xs_w = np.linspace(xmin, xmax, ncol)
        ys_w = np.linspace(ymax, ymin, nrow)
        heights = np.zeros((nrow, ncol), dtype=np.float32)
        for r in range(nrow):
            wy = float(ys_w[r])
            for c in range(ncol):
                wx = float(xs_w[c])
                if water_only[r, c]:
                    heights[r, c] = LAKE_WATER_Z - 0.85
                elif in_island[r, c]:
                    heights[r, c] = LAKE_WATER_Z + 0.70
                else:
                    east_rise = max(0.0, (wx + 60.0) * 0.065)
                    north_rise = max(0.0, (wy + 200.0) * 0.012)
                    undul = 0.75 * math.sin(wx * 0.015) * math.cos(wy * 0.012)
                    heights[r, c] = max(LAKE_WATER_Z + 0.20, 0.30 + east_rise + north_rise + undul)
        heights = _gaussian_smooth_2d(heights, sigma=1.2)
        if water_only.any():
            heights[water_only] = LAKE_WATER_Z - 0.85

    return TerrainField(heights, xmin, xmax, ymin, ymax, LAKE_WATER_Z, source)


# ---------------------------------------------------------------------------
# Procedural High-Res "Satellite-Style" Ground Texture (`park_ground_tex.png`)
# ---------------------------------------------------------------------------

def _make_organic_noise(h: int, w: int, seed: int = 17) -> np.ndarray:
    """Fast multi-octave smooth organic texture in [-1, +1] for realistic turf/woodland grain."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    for grid_sz, weight in ((64, 0.45), (192, 0.35), (512, 0.20)):
        coarse = rng.uniform(-1.0, 1.0, size=(grid_sz, grid_sz)).astype(np.float32)
        im_n = Image.fromarray(((coarse + 1.0) * 127.5).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        acc += ((np.asarray(im_n, dtype=np.float32) / 127.5) - 1.0) * weight
    return acc


def render_procedural_ground_texture(
    out_path: Path,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    park_meadow_polys: Sequence[Sequence[Point2D]],
    park_woodland_regions: Sequence[Tuple[List[Point2D], List[List[Point2D]]]],
    lake_outers: Sequence[Sequence[Point2D]],
    lake_islands: Sequence[Sequence[Point2D]],
    streams: Sequence[Segment2D],
    plaza_polys: Sequence[Tuple[str, List[Point2D]]],
    playgrounds: Sequence[Tuple[str, List[Point2D]]],
    footpath_segments: Sequence[Tuple[str, Segment2D, str, float]],
    bridges: Sequence[Tuple[str, Segment2D]],
    tex_size: int = DEFAULT_TEX_SIZE,
) -> np.ndarray:
    """
    Programmatically draw a crisp 2048x2048 stylized satellite-map ground texture
    directly from parsed OSM polygons (NO raw satellite photo).
    Returns a downsampled park-interior boolean mask (for strict park-only clipping).
    """
    W = H = int(tex_size)
    sx = (W - 1) / max(1e-6, xmax - xmin)
    sy = (H - 1) / max(1e-6, ymax - ymin)
    px_per_m = 0.5 * (sx + sy)

    def to_px(pt: Point2D) -> Tuple[float, float]:
        return ((pt[0] - xmin) * sx, (ymax - pt[1]) * sy)

    # 1. Build clean boolean layer masks via PIL
    im_park = Image.new("L", (W, H), 0)
    d_park = ImageDraw.Draw(im_park)

    im_wood = Image.new("L", (W, H), 0)
    d_wood = ImageDraw.Draw(im_wood)

    im_water = Image.new("L", (W, H), 0)
    d_water = ImageDraw.Draw(im_water)

    im_island = Image.new("L", (W, H), 0)
    d_island = ImageDraw.Draw(im_island)

    # Paint woodland outer polygons into BOTH park mask & woodland mask
    for outer, inners in park_woodland_regions:
        pts = [to_px(p) for p in outer]
        if len(pts) >= 3:
            d_park.polygon(pts, fill=255)
            d_wood.polygon(pts, fill=255)
        # Inner holes inside woodland (e.g. lakeside grassy clearings) stay IN the park as open grass!
        for hole in inners:
            hpts = [to_px(p) for p in hole]
            if len(hpts) >= 3:
                d_wood.polygon(hpts, fill=0)

    # Paint open grass/meadow polygons (`leisure=park`, `landuse=grass/meadow`)
    for poly in park_meadow_polys:
        pts = [to_px(p) for p in poly]
        if len(pts) >= 3:
            d_park.polygon(pts, fill=255)
            # Where explicit meadow overlaps woodland edge, meadow wins cleanly
            d_wood.polygon(pts, fill=0)

    # Paint lake & island
    for poly in lake_outers:
        pts = [to_px(p) for p in poly]
        if len(pts) >= 3:
            d_park.polygon(pts, fill=255)
            d_water.polygon(pts, fill=255)
    for poly in lake_islands:
        pts = [to_px(p) for p in poly]
        if len(pts) >= 3:
            d_island.polygon(pts, fill=255)
            d_water.polygon(pts, fill=0)
            d_wood.polygon(pts, fill=255)

    # Paint plazas into park mask so Cafe entrance apron is seamlessly inside the park
    for _, poly in plaza_polys:
        pts = [to_px(p) for p in poly]
        if len(pts) >= 3:
            d_park.polygon(pts, fill=255)

    # Clean morphological closing (~12m) on the park mask closes narrow footpath/dam slivers
    # between lake, south dam, SE grove, and meadow without expanding the outer boundary!
    park_mask = np.asarray(im_park, dtype=bool)
    if _HAS_SCIPY and _scipy_ndimage is not None:
        close_rad = max(4, int(round(12.0 * px_per_m)))
        # Perform morphological closing on a 4x downsampled grid for speed (< 30ms!)
        small_im = im_park.resize((W // 4, H // 4), Image.Resampling.NEAREST)
        small_m = np.asarray(small_im, dtype=bool)
        cr = max(3, close_rad // 4)
        yy, xx = np.ogrid[-cr : cr + 1, -cr : cr + 1]
        disk = (xx * xx + yy * yy) <= cr * cr
        closed_small = _scipy_ndimage.binary_closing(small_m, structure=disk)
        closed_im = Image.fromarray((closed_small.astype(np.uint8) * 255), mode="L").resize(
            (W, H), Image.Resampling.BILINEAR
        )
        park_mask = np.asarray(closed_im, dtype=np.uint8) >= 128

    wood_mask = np.asarray(im_wood, dtype=bool) & park_mask
    water_mask = np.asarray(im_water, dtype=bool) & park_mask
    island_mask = np.asarray(im_island, dtype=bool) & park_mask

    # 2. Compose base RGB canvas with rich organic noise grain (zero plastic flat colours)
    noise = _make_organic_noise(H, W, seed=42)
    noise2 = _make_organic_noise(H, W, seed=99)

    canvas = np.zeros((H, W, 3), dtype=np.float32)

    # Subtle muted sage-slate backdrop outside park perimeter (calibrated for MuJoCo daylight, never white glare)
    canvas[:, :, 0] = 128.0 + noise * 5.0
    canvas[:, :, 1] = 132.0 + noise * 5.0
    canvas[:, :, 2] = 124.0 + noise * 5.0

    # Subtle darkened perimeter border halo right outside the park edge
    if _HAS_SCIPY and _scipy_ndimage is not None:
        small_p = np.asarray(
            Image.fromarray((park_mask.astype(np.uint8) * 255), mode="L").resize((W // 4, H // 4), Image.Resampling.NEAREST),
            dtype=bool,
        )
        dist_out_small = _scipy_ndimage.distance_transform_edt(~small_p).astype(np.float32)
        dist_out = np.asarray(
            Image.fromarray(np.clip(dist_out_small * 4.0, 0, 255).astype(np.uint8), mode="L").resize((W, H), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        border_band = (~park_mask) & (dist_out < 14.0)
        fade = np.clip(1.0 - dist_out / 14.0, 0.0, 1.0)
        for ch in range(3):
            canvas[:, :, ch] -= border_band * fade * 26.0

    # Open Park Grass / Meadows (rich natural British park green with subtle dappled turf)
    grass_mask = park_mask & (~wood_mask) & (~water_mask)
    canvas[grass_mask, 0] = 86.0 + noise[grass_mask] * 14.0 + noise2[grass_mask] * 6.0
    canvas[grass_mask, 1] = 142.0 + noise[grass_mask] * 18.0 + noise2[grass_mask] * 5.0
    canvas[grass_mask, 2] = 66.0 + noise[grass_mask] * 10.0

    # Woodland Floor (darker mossy/earthy green with warm dappled leaf-litter mottling)
    canvas[wood_mask, 0] = 52.0 + noise[wood_mask] * 11.0 + noise2[wood_mask] * 7.0
    canvas[wood_mask, 1] = 88.0 + noise[wood_mask] * 14.0 + noise2[wood_mask] * 5.0
    canvas[wood_mask, 2] = 44.0 + noise[wood_mask] * 8.0

    # Highams Park Lake (deep natural blue with darker center bathymetry + warm shoreline rim)
    if water_mask.any():
        if _HAS_SCIPY and _scipy_ndimage is not None:
            small_w = np.asarray(
                Image.fromarray((water_mask.astype(np.uint8) * 255), mode="L").resize((W // 4, H // 4), Image.Resampling.NEAREST),
                dtype=bool,
            )
            dist_in_s = _scipy_ndimage.distance_transform_edt(small_w).astype(np.float32)
            dist_shore_s = _scipy_ndimage.distance_transform_edt(~small_w).astype(np.float32)
            dist_in = np.asarray(
                Image.fromarray(np.clip(dist_in_s * 6.0, 0, 255).astype(np.uint8), mode="L").resize((W, H), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            dist_shore = np.asarray(
                Image.fromarray(np.clip(dist_shore_s * 4.0, 0, 255).astype(np.uint8), mode="L").resize((W, H), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            # Subtle natural bank edge around the lake
            bank_mask = (~water_mask) & park_mask & (dist_shore < 6.0)
            bank_w = np.clip(1.0 - dist_shore / 6.0, 0.0, 1.0) * 0.55
            canvas[bank_mask, 0] = canvas[bank_mask, 0] * (1.0 - bank_w[bank_mask]) + 114.0 * bank_w[bank_mask]
            canvas[bank_mask, 1] = canvas[bank_mask, 1] * (1.0 - bank_w[bank_mask]) + 106.0 * bank_w[bank_mask]
            canvas[bank_mask, 2] = canvas[bank_mask, 2] * (1.0 - bank_w[bank_mask]) + 82.0 * bank_w[bank_mask]
        else:
            dist_in = np.full((H, W), 0.5, dtype=np.float32)

        canvas[water_mask, 0] = 28.0 - dist_in[water_mask] * 10.0 + noise[water_mask] * 3.0
        canvas[water_mask, 1] = 82.0 - dist_in[water_mask] * 18.0 + noise[water_mask] * 4.0
        canvas[water_mask, 2] = 128.0 - dist_in[water_mask] * 20.0 + noise[water_mask] * 4.0

    # Wooded island on top of water
    canvas[island_mask, 0] = 56.0 + noise[island_mask] * 10.0
    canvas[island_mask, 1] = 94.0 + noise[island_mask] * 12.0
    canvas[island_mask, 2] = 46.0 + noise[island_mask] * 7.0

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # 3. Draw River Ching streams strictly inside the park
    stream_w = max(3, int(round(1.8 * px_per_m)))
    for a, b in streams:
        draw.line([to_px(a), to_px(b)], fill=(30, 82, 126), width=stream_w)

    # 4. Draw Playgrounds & Cafe Plaza
    for _, poly in playgrounds:
        pts = [to_px(p) for p in poly]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(172, 146, 108), outline=(126, 104, 74))
    for _, poly in plaza_polys:
        pts = [to_px(p) for p in poly]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(186, 182, 174), outline=(146, 142, 134))

    # 5. Draw crisp in-park footpaths (two-pass: darker edge outline + clean light grey/gravel core)
    # Pass 1: subtle footpath edging
    for _, (a, b), mat, width_m in footpath_segments:
        w_px = max(4, int(round((width_m + 1.0) * px_per_m)))
        edge_col = (118, 116, 110) if mat == "mat_asphalt" else (112, 102, 84)
        pa, pb = to_px(a), to_px(b)
        draw.line([pa, pb], fill=edge_col, width=w_px)
        r = w_px * 0.5
        draw.ellipse([pa[0] - r, pa[1] - r, pa[0] + r, pa[1] + r], fill=edge_col)
        draw.ellipse([pb[0] - r, pb[1] - r, pb[0] + r, pb[1] + r], fill=edge_col)

    # Pass 2: clean light grey / gravel inner trail surface
    for _, (a, b), mat, width_m in footpath_segments:
        w_px = max(3, int(round(width_m * px_per_m)))
        if mat == "mat_dirt":
            fill_col = (158, 142, 116)
        elif mat == "mat_gravel":
            fill_col = (182, 174, 158)
        else:
            fill_col = (176, 178, 174)
        pa, pb = to_px(a), to_px(b)
        draw.line([pa, pb], fill=fill_col, width=w_px)
        r = w_px * 0.5
        draw.ellipse([pa[0] - r, pa[1] - r, pa[0] + r, pa[1] + r], fill=fill_col)
        draw.ellipse([pb[0] - r, pb[1] - r, pb[0] + r, pb[1] + r], fill=fill_col)

    # Pass 3: subtle timber bridge marker on texture beneath 3D footbridges
    for _, (a, b) in bridges:
        w_px = max(4, int(round(2.4 * px_per_m)))
        draw.line([to_px(a), to_px(b)], fill=(154, 118, 78), width=w_px)

    # Very subtle 0.6px anti-alias softening so diagonal footpaths look razor-clean without jaggies
    img = img.filter(ImageFilter.GaussianBlur(radius=0.55))
    img.save(out_path, format="PNG", optimize=True)
    return park_mask


# ---------------------------------------------------------------------------
# Park-Only Mask Query & Perimeter Fence Generator
# ---------------------------------------------------------------------------

class ParkMaskLookup:
    """Fast O(1) lookup on the rasterized full-park mask for strict park-only clipping."""

    def __init__(self, mask: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> None:
        self.mask = mask
        self.H, self.W = mask.shape
        self.xmin, self.xmax = xmin, xmax
        self.ymin, self.ymax = ymin, ymax

    def contains(self, x: float, y: float) -> bool:
        if x < self.xmin or x > self.xmax or y < self.ymin or y > self.ymax:
            return False
        c = int(round((x - self.xmin) / (self.xmax - self.xmin) * (self.W - 1)))
        r = int(round((self.ymax - y) / (self.ymax - self.ymin) * (self.H - 1)))
        c = max(0, min(self.W - 1, c))
        r = max(0, min(self.H - 1, r))
        return bool(self.mask[r, c])


def add_geom(parent: ET.Element, **attrs) -> ET.Element:
    return ET.SubElement(parent, "geom", {k: str(v) for k, v in attrs.items() if v is not None})


def add_fence_segment(
    parent: ET.Element,
    name: str,
    a: Point2D,
    b: Point2D,
    terrain: TerrainField,
    height: float = 1.15,
    post_spacing: float = 2.8,
) -> Optional[Dict[str, Any]]:
    """Build a terrain-conforming 3D wooden post-and-rail fence panel from `a` to `b`."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 0.45:
        return None
    mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    za, zb = terrain.get_height(a[0], a[1]), terrain.get_height(b[0], b[1])
    mz = 0.5 * (za + zb)
    yaw = math.atan2(dy, dx)
    pitch = -math.atan2(zb - za, length)

    f_body = ET.SubElement(
        parent,
        "body",
        {"name": name, "pos": f"{mx:.3f} {my:.3f} {mz:.3f}", "euler": f"0 {pitch:.4f} {yaw:.4f}"},
    )
    # Dual horizontal timber rails
    add_geom(f_body, type="box", pos=f"0 0 {height * 0.86:.3f}", size=f"{length * 0.5:.3f} 0.045 0.055", material="mat_fence_wood")
    add_geom(f_body, type="box", pos=f"0 0 {height * 0.44:.3f}", size=f"{length * 0.5:.3f} 0.045 0.055", material="mat_fence_wood")
    # Vertical posts grounded -0.35m below terrain so sloped banks never show gaps
    n_posts = max(2, int(length / post_spacing) + 1)
    post_hh = (height + 0.35) * 0.5
    post_cz = height - post_hh
    for k in range(n_posts):
        px = -length * 0.5 + (k / (n_posts - 1)) * length
        add_geom(f_body, type="box", pos=f"{px:.3f} 0 {post_cz:.3f}", size=f"0.06 0.06 {post_hh:.3f}", material="mat_fence_post")

    return {
        "id": name,
        "type": "fence",
        "x": round(mx, 3),
        "y": round(my, 3),
        "half_x": round(length * 0.5, 3),
        "half_y": 0.18,
        "yaw": round(yaw, 4),
    }


def add_bench(parent: ET.Element, name: str, x: float, y: float, z_base: float, yaw: float) -> None:
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} {z_base:.3f}", "quat": yaw_to_quat(yaw)})
    add_geom(body, name=f"{name}_seat", type="box", pos="0 0 0.44", size="0.85 0.24 0.035", material="mat_bench_wood")
    add_geom(body, name=f"{name}_back", type="box", pos="0 -0.22 0.72", size="0.85 0.030 0.16", euler="-0.16 0 0", material="mat_bench_wood")
    for side, lx in (("l", -0.70), ("r", 0.70)):
        add_geom(body, name=f"{name}_leg_{side}_f", type="box", pos=f"{lx:.3f} 0.16 0.08", size="0.035 0.035 0.34", material="mat_bench_iron")
        add_geom(body, name=f"{name}_leg_{side}_b", type="box", pos=f"{lx:.3f} -0.18 0.24", size="0.035 0.035 0.48", material="mat_bench_iron")
        add_geom(body, name=f"{name}_arm_{side}", type="box", pos=f"{lx:.3f} -0.01 0.56", size="0.035 0.22 0.02", material="mat_bench_iron")


def add_tree(
    parent: ET.Element,
    name: str,
    x: float,
    y: float,
    z_base: float,
    height: float,
    trunk_r: float,
    canopy_r: float,
    foliage_mat: str,
    rng: random.Random,
) -> None:
    """Full-scale deciduous woodland tree with deep root embed and organic multi-lobe canopy."""
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} {z_base:.3f}"})
    trunk_h = height * rng.uniform(0.40, 0.48)
    root_embed = 0.60
    total_trunk = trunk_h + root_embed
    add_geom(
        body,
        name=f"{name}_trunk",
        type="cylinder",
        pos=f"0 0 {trunk_h - total_trunk * 0.5:.3f}",
        size=f"{trunk_r:.3f} {total_trunk * 0.5:.3f}",
        material="mat_wood_trunk",
    )
    crown_z = trunk_h + canopy_r * 0.48
    add_geom(
        body,
        name=f"{name}_crown_main",
        type="ellipsoid",
        pos=f"0 0 {crown_z:.3f}",
        size=f"{canopy_r:.3f} {canopy_r * rng.uniform(0.88, 1.12):.3f} {canopy_r * rng.uniform(0.82, 1.08):.3f}",
        material=foliage_mat,
        contype="0",
        conaffinity="0",
    )
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0) + rng.uniform(-0.45, 0.45)
        off = canopy_r * rng.uniform(0.36, 0.58)
        ox, oy = off * math.cos(ang), off * math.sin(ang)
        oz = crown_z + canopy_r * rng.uniform(-0.22, 0.28)
        sub_r = canopy_r * rng.uniform(0.52, 0.72)
        add_geom(
            body,
            name=f"{name}_crown_{k}",
            type="sphere",
            pos=f"{ox:.3f} {oy:.3f} {oz:.3f}",
            size=f"{sub_r:.3f}",
            material=foliage_mat,
            contype="0",
            conaffinity="0",
        )


def add_waste_bin(
    parent: ET.Element, name: str, category: str, x: float, y: float, z_base: float, yaw: float
) -> None:
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} {z_base:.3f}", "quat": yaw_to_quat(yaw)})
    if category == "recycling":
        mat_body, mat_lid, mat_accent = "mat_bin_recycling", "mat_bin_recycling_lid", "mat_bin_recycling_lid"
        slot_rgba = "0.05 0.14 0.25 1"
    elif category == "nonrecycling":
        mat_body, mat_lid, mat_accent = "mat_bin_nonrecycling", "mat_bin_nonrecycling_lid", "mat_bin_nonrecycling_lid"
        slot_rgba = "0.05 0.05 0.06 1"
    else:
        mat_body, mat_lid, mat_accent = "mat_bin_hazardous", "mat_bin_hazardous_accent", "mat_bin_hazardous_accent"
        slot_rgba = "0.08 0.04 0.04 1"

    add_geom(body, name=f"{name}_base", type="box", pos="0 0 -0.06", size="0.27 0.25 0.14", material="mat_bench_iron")
    add_geom(body, name=f"{name}_body", type="box", pos="0 0 0.45", size="0.25 0.23 0.37", material=mat_body)
    add_geom(body, name=f"{name}_stripe", type="box", pos="0 0.233 0.56", size="0.22 0.008 0.09", material=mat_accent, contype="0", conaffinity="0")
    if category == "hazardous":
        add_geom(body, name=f"{name}_collar", type="box", pos="0 0 0.80", size="0.262 0.242 0.045", material="mat_bin_hazardous_accent", contype="0", conaffinity="0")
        add_geom(body, name=f"{name}_batt_body", type="box", pos="0 0.243 0.555", size="0.055 0.005 0.07", material="mat_bin_nonrecycling", contype="0", conaffinity="0")
        add_geom(body, name=f"{name}_batt_cap", type="box", pos="0 0.243 0.635", size="0.025 0.005 0.012", material="mat_bin_nonrecycling", contype="0", conaffinity="0")
    elif category == "recycling":
        add_geom(body, name=f"{name}_emblem", type="cylinder", pos="0 0.242 0.56", size="0.065 0.005", euler="1.5708 0 0", rgba="0.92 0.96 1.0 1", contype="0", conaffinity="0")
    else:
        add_geom(body, name=f"{name}_emblem", type="box", pos="0 0.242 0.56", size="0.11 0.005 0.035", rgba="0.72 0.74 0.76 1", contype="0", conaffinity="0")

    add_geom(body, name=f"{name}_hood_back", type="box", pos="0 -0.03 0.94", size="0.26 0.22 0.12", material=mat_lid)
    add_geom(body, name=f"{name}_roof", type="box", pos="0 0.02 1.06", size="0.275 0.27 0.025", euler="0.08 0 0", material=mat_lid)
    add_geom(body, name=f"{name}_slot", type="box", pos="0 0.195 0.91", size="0.17 0.04 0.07", rgba=slot_rgba, contype="0", conaffinity="0")
    ET.SubElement(body, "site", {"name": f"{name}_drop_site", "pos": "0 0.30 0.91", "size": "0.04", "rgba": "1 1 1 0.0"})


def add_bike_rack(parent: ET.Element, name: str, x: float, y: float, z_base: float, yaw: float, stands: int = 4) -> None:
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} {z_base:.3f}", "quat": yaw_to_quat(yaw)})
    spacing = 0.75
    start_x = -0.5 * (stands - 1) * spacing
    for i in range(stands):
        sx = start_x + i * spacing
        add_geom(body, name=f"{name}_{i}_p1", type="cylinder", pos=f"{sx:.3f} -0.34 0.26", size="0.028 0.50", material="mat_metal")
        add_geom(body, name=f"{name}_{i}_p2", type="cylinder", pos=f"{sx:.3f} 0.34 0.26", size="0.028 0.50", material="mat_metal")
        add_geom(body, name=f"{name}_{i}_top", type="capsule", fromto=f"{sx:.3f} -0.34 0.76 {sx:.3f} 0.34 0.76", size="0.030", material="mat_metal")


def add_cafe_building(
    parent: ET.Element, name: str, poly: Sequence[Point2D], terrain: TerrainField, face_target: Optional[Point2D] = None
) -> None:
    cx, cy, w, d, yaw = polygon_obb(poly)
    w = max(w, 6.0)
    d = max(d, 6.0)
    if face_target is not None:
        tx, ty = face_target[0] - cx, face_target[1] - cy
        best_dot, best_rot = -1e9, 0
        for rot in range(4):
            cand_yaw = yaw + rot * (math.pi * 0.5)
            dot = tx * (-math.sin(cand_yaw)) + ty * math.cos(cand_yaw)
            if dot > best_dot:
                best_dot, best_rot = dot, rot
        yaw += best_rot * (math.pi * 0.5)
        if best_rot % 2 == 1:
            w, d = d, w

    z_base = terrain.get_height(cx, cy)
    wall_h = 3.8
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} {z_base:.3f}", "quat": yaw_to_quat(yaw)})
    add_geom(body, name=f"{name}_plinth", type="box", pos="0 0 -0.55", size=f"{w * 0.52:.3f} {d * 0.52:.3f} 0.90", material="mat_bench_iron")
    add_geom(body, name=f"{name}_walls", type="box", pos=f"0 0 {wall_h * 0.5:.3f}", size=f"{w * 0.5:.3f} {d * 0.5:.3f} {wall_h * 0.5:.3f}", material="mat_cafe_wall")
    add_geom(body, name=f"{name}_roof_eave", type="box", pos=f"0 0 {wall_h + 0.16:.3f}", size=f"{w * 0.56:.3f} {d * 0.56:.3f} 0.18", material="mat_cafe_roof")
    add_geom(body, name=f"{name}_roof_cap", type="box", pos=f"0 0 {wall_h + 0.56:.3f}", size=f"{w * 0.44:.3f} {d * 0.44:.3f} 0.28", material="mat_cafe_roof")
    add_geom(body, name=f"{name}_win_f", type="box", pos=f"{-w * 0.16:.3f} {d * 0.502:.3f} 1.95", size=f"{w * 0.24:.3f} 0.03 0.78", material="mat_glass", contype="0", conaffinity="0")
    add_geom(body, name=f"{name}_door_f", type="box", pos=f"{w * 0.24:.3f} {d * 0.502:.3f} 1.25", size="0.65 0.03 1.25", material="mat_bench_wood", contype="0", conaffinity="0")
    add_geom(body, name=f"{name}_win_s1", type="box", pos=f"{-w * 0.502:.3f} 0 1.95", size=f"0.03 {d * 0.30:.3f} 0.72", material="mat_glass", contype="0", conaffinity="0")
    add_geom(body, name=f"{name}_win_s2", type="box", pos=f"{w * 0.502:.3f} 0 1.95", size=f"0.03 {d * 0.30:.3f} 0.72", material="mat_glass", contype="0", conaffinity="0")
    add_geom(body, name=f"{name}_awning", type="box", pos=f"0 {d * 0.5 + 0.75:.3f} 2.95", size=f"{w * 0.46:.3f} 0.85 0.05", euler="0.22 0 0", material="mat_cafe_awning", contype="0", conaffinity="0")


def add_cafe_table(parent: ET.Element, name: str, x: float, y: float, z_base: float) -> None:
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} {z_base:.3f}"})
    add_geom(body, type="cylinder", pos="0 0 0.28", size="0.05 0.48", material="mat_bench_iron")
    add_geom(body, type="cylinder", pos="0 0 -0.06", size="0.28 0.10", material="mat_bench_iron")
    add_geom(body, type="cylinder", pos="0 0 0.76", size="0.54 0.032", material="mat_bench_wood")
    for sx in (-0.78, 0.78):
        add_geom(body, type="cylinder", pos=f"{sx:.2f} 0 0.14", size="0.035 0.32", material="mat_bench_iron")
        add_geom(body, type="cylinder", pos=f"{sx:.2f} 0 0.46", size="0.20 0.025", material="mat_bench_wood")


def add_shed_building(parent: ET.Element, name: str, poly: Sequence[Point2D], terrain: TerrainField) -> None:
    cx, cy, w, d, yaw = polygon_obb(poly)
    w, d = max(w, 3.5), max(d, 3.5)
    z_base = terrain.get_height(cx, cy)
    wall_h = 3.0
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} {z_base:.3f}", "quat": yaw_to_quat(yaw)})
    add_geom(body, name=f"{name}_base", type="box", pos="0 0 -0.50", size=f"{w * 0.51:.3f} {d * 0.51:.3f} 0.65", material="mat_bench_iron")
    add_geom(body, name=f"{name}_walls", type="box", pos=f"0 0 {wall_h * 0.5:.3f}", size=f"{w * 0.5:.3f} {d * 0.5:.3f} {wall_h * 0.5:.3f}", material="mat_shed_wall")
    add_geom(body, name=f"{name}_roof_1", type="box", pos=f"0 0 {wall_h + 0.14:.3f}", size=f"{w * 0.54:.3f} {d * 0.54:.3f} 0.14", material="mat_shed_roof")
    add_geom(body, name=f"{name}_roof_2", type="box", pos=f"0 0 {wall_h + 0.38:.3f}", size=f"{w * 0.38:.3f} {d * 0.38:.3f} 0.18", material="mat_shed_roof")


def add_pier(parent: ET.Element, name: str, poly: Sequence[Point2D], z_water: float) -> None:
    cx, cy, w, d, yaw = polygon_obb(poly)
    w, d = max(w, 2.5), max(d, 3.5)
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} {z_water:.3f}", "quat": yaw_to_quat(yaw)})
    add_geom(body, name=f"{name}_deck", type="box", pos="0 0 0.28", size=f"{w * 0.5:.3f} {d * 0.5:.3f} 0.07", material="mat_pier_wood")
    for ix, sx in enumerate((-w * 0.44, w * 0.44)):
        for iy, sy in enumerate((-d * 0.44, d * 0.44)):
            add_geom(body, name=f"{name}_post_{ix}_{iy}", type="cylinder", pos=f"{sx:.3f} {sy:.3f} -0.15", size="0.09 0.72", material="mat_wood_trunk")


def add_playground_equipment(parent: ET.Element, name: str, poly: Sequence[Point2D], terrain: TerrainField) -> None:
    cx, cy, w, d, yaw = polygon_obb(poly)
    area = abs(signed_area(poly))
    z_base = terrain.get_height(cx, cy)
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} {z_base:.3f}", "quat": yaw_to_quat(yaw)})
    if area < 90.0:
        beam_len = max(3.0, min(max(w, d) * 0.72, 10.0))
        if d > w:
            body.attrib["quat"] = yaw_to_quat(yaw + math.pi * 0.5)
        add_geom(body, name=f"{name}_beam", type="capsule", fromto=f"{-beam_len * 0.5:.3f} 0 0.45 {beam_len * 0.5:.3f} 0 0.45", size="0.11", material="mat_bench_wood")
        for sx in (-beam_len * 0.42, 0.0, beam_len * 0.42):
            add_geom(body, type="cylinder", pos=f"{sx:.3f} 0 0.05", size="0.08 0.42", material="mat_wood_trunk")
        return

    px, py = -w * 0.16, d * 0.10
    for dx in (-1.2, 1.2):
        for dy in (-1.2, 1.2):
            add_geom(body, type="cylinder", pos=f"{px + dx:.3f} {py + dy:.3f} 1.0", size="0.09 1.80", material="mat_bench_wood")
    add_geom(body, name=f"{name}_deck", type="box", pos=f"{px:.3f} {py:.3f} 1.65", size="1.35 1.35 0.08", material="mat_pier_wood")
    add_geom(body, name=f"{name}_roof", type="box", pos=f"{px:.3f} {py:.3f} 3.10", size="1.50 1.50 0.12", material="mat_cafe_awning")
    add_geom(body, name=f"{name}_slide", type="box", pos=f"{px + 2.35:.3f} {py:.3f} 0.85", size="1.45 0.42 0.05", euler="0 0.54 0", material="mat_bin_recycling")

    sx, sy = w * 0.18, -d * 0.12
    add_geom(body, name=f"{name}_swing_bar", type="capsule", fromto=f"{sx - 2.2:.3f} {sy:.3f} 3.0 {sx + 2.2:.3f} {sy:.3f} 3.0", size="0.065", material="mat_metal")
    for side in (-2.2, 2.2):
        add_geom(body, type="capsule", fromto=f"{sx + side:.3f} {sy:.3f} 3.0 {sx + side:.3f} {sy - 1.25:.3f} -0.60", size="0.055", material="mat_metal")
        add_geom(body, type="capsule", fromto=f"{sx + side:.3f} {sy:.3f} 3.0 {sx + side:.3f} {sy + 1.25:.3f} -0.60", size="0.055", material="mat_metal")
    for seat_x in (-0.85, 0.85):
        add_geom(body, type="box", pos=f"{sx + seat_x:.3f} {sy:.3f} 0.72", size="0.30 0.14 0.035", material="mat_bin_hazardous", contype="0", conaffinity="0")
        add_geom(body, type="capsule", fromto=f"{sx + seat_x - 0.24:.3f} {sy:.3f} 0.76 {sx + seat_x - 0.24:.3f} {sy:.3f} 2.98", size="0.018", material="mat_metal", contype="0", conaffinity="0")
        add_geom(body, type="capsule", fromto=f"{sx + seat_x + 0.24:.3f} {sy:.3f} 0.76 {sx + seat_x + 0.24:.3f} {sy:.3f} 2.98", size="0.018", material="mat_metal", contype="0", conaffinity="0")


# ---------------------------------------------------------------------------
# Lake Exclusion Circles & Reachable Grid
# ---------------------------------------------------------------------------

def build_lake_exclusion_circles(
    lake_outers: Sequence[Sequence[Point2D]], spacing: float = 12.0
) -> List[Dict[str, Any]]:
    circles: List[Dict[str, Any]] = []
    cid = 0
    for poly in lake_outers:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        gx = min(xs) + spacing * 0.5
        while gx <= max(xs):
            gy = min(ys) + spacing * 0.5
            while gy <= max(ys):
                if point_in_polygon((gx, gy), poly):
                    d_edge = point_to_polygon_edge_dist((gx, gy), poly)
                    rad = max(3.5, min(spacing * 0.85, d_edge + 1.0))
                    circles.append({"id": f"lake_zone_{cid}", "type": "water", "x": round(gx, 2), "y": round(gy, 2), "radius": round(rad, 2)})
                    cid += 1
                gy += spacing
            gx += spacing
    return circles


def build_reachable_grid(
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    park_lookup: ParkMaskLookup,
    obstacles: Dict[str, Any],
    terrain: TerrainField,
    resolution: float = 2.0,
    robot_radius: float = 0.65,
    lake_buffer: float = 2.0,
    max_walkable_slope_deg: float = 22.0,
    seed_candidates: Sequence[Point2D] = (),
) -> Tuple[int, int, float, Set[Tuple[int, int]]]:
    nx = int(round((xmax - xmin) / resolution))
    ny = int(round((ymax - ymin) / resolution))

    xs = xmin + (np.arange(nx) + 0.5) * resolution
    ys = ymin + (np.arange(ny) + 0.5) * resolution
    blocked = np.zeros((nx, ny), dtype=bool)

    for ix in range(nx):
        wx = float(xs[ix])
        for iy in range(ny):
            wy = float(ys[iy])
            if not park_lookup.contains(wx, wy) or terrain.get_slope_deg(wx, wy) > max_walkable_slope_deg:
                blocked[ix, iy] = True

    def mark_poly(poly: Sequence[Sequence[float]], buf: float) -> None:
        if len(poly) < 3:
            return
        pxs = [p[0] for p in poly]
        pys = [p[1] for p in poly]
        ix0 = max(0, int(math.floor((min(pxs) - buf - xmin) / resolution)))
        ix1 = min(nx - 1, int(math.ceil((max(pxs) + buf - xmin) / resolution)))
        iy0 = max(0, int(math.floor((min(pys) - buf - ymin) / resolution)))
        iy1 = min(ny - 1, int(math.ceil((max(pys) + buf - ymin) / resolution)))
        poly_t = [(float(p[0]), float(p[1])) for p in poly]
        for ix in range(ix0, ix1 + 1):
            wx = float(xs[ix])
            for iy in range(iy0, iy1 + 1):
                if blocked[ix, iy]:
                    continue
                pt = (wx, float(ys[iy]))
                if point_in_polygon(pt, poly_t) or point_to_polygon_edge_dist(pt, poly_t) < buf:
                    blocked[ix, iy] = True

    for lp in obstacles["lake_polygons"]:
        mark_poly(lp["polygon"], lake_buffer)
    for po in obstacles["polygons"]:
        mark_poly(po["polygon"], robot_radius)
    for st in obstacles["stream_segments"]:
        p0, p1 = tuple(st["p0"]), tuple(st["p1"])
        buf = float(st["half_width"]) + robot_radius
        ix0 = max(0, int(math.floor((min(p0[0], p1[0]) - buf - xmin) / resolution)))
        ix1 = min(nx - 1, int(math.ceil((max(p0[0], p1[0]) + buf - xmin) / resolution)))
        iy0 = max(0, int(math.floor((min(p0[1], p1[1]) - buf - ymin) / resolution)))
        iy1 = min(ny - 1, int(math.ceil((max(p0[1], p1[1]) + buf - ymin) / resolution)))
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                if not blocked[ix, iy] and point_to_segment_dist((float(xs[ix]), float(ys[iy])), p0, p1) < buf:
                    blocked[ix, iy] = True
    for bo in obstacles["boxes"]:
        bx, by = float(bo["x"]), float(bo["y"])
        hx, hy, yaw = float(bo["half_x"]), float(bo["half_y"]), float(bo["yaw"])
        rad_bb = math.hypot(hx, hy) + robot_radius + 0.2
        ix0 = max(0, int(math.floor((bx - rad_bb - xmin) / resolution)))
        ix1 = min(nx - 1, int(math.ceil((bx + rad_bb - xmin) / resolution)))
        iy0 = max(0, int(math.floor((by - rad_bb - ymin) / resolution)))
        iy1 = min(ny - 1, int(math.ceil((by + rad_bb - ymin) / resolution)))
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                if not blocked[ix, iy] and point_in_obb((float(xs[ix]), float(ys[iy])), bx, by, hx, hy, yaw, margin=robot_radius):
                    blocked[ix, iy] = True
    for co in obstacles["circles"]:
        cx, cy = float(co["x"]), float(co["y"])
        rr = float(co["radius"]) + robot_radius
        ix0 = max(0, int(math.floor((cx - rr - xmin) / resolution)))
        ix1 = min(nx - 1, int(math.ceil((cx + rr - xmin) / resolution)))
        iy0 = max(0, int(math.floor((cy - rr - ymin) / resolution)))
        iy1 = min(ny - 1, int(math.ceil((cy + rr - ymin) / resolution)))
        if ix0 <= ix1 and iy0 <= iy1:
            dx2 = (xs[ix0 : ix1 + 1] - cx) ** 2
            dy2 = (ys[iy0 : iy1 + 1] - cy) ** 2
            blocked[ix0 : ix1 + 1, iy0 : iy1 + 1] |= (dx2[:, None] + dy2[None, :]) < rr * rr

    def xy_to_cell(x: float, y: float) -> Tuple[int, int]:
        return (
            max(0, min(nx - 1, int(math.floor((x - xmin) / resolution)))),
            max(0, min(ny - 1, int(math.floor((y - ymin) / resolution)))),
        )

    best_comp: Set[Tuple[int, int]] = set()
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for sx, sy in seed_candidates:
        sc = xy_to_cell(sx, sy)
        if blocked[sc[0], sc[1]] or sc in best_comp:
            continue
        vis: Set[Tuple[int, int]] = {sc}
        q: deque[Tuple[int, int]] = deque([sc])
        while q:
            cx, cy = q.popleft()
            for dx, dy in nbrs:
                nx_, ny_ = cx + dx, cy + dy
                if 0 <= nx_ < nx and 0 <= ny_ < ny and not blocked[nx_, ny_]:
                    if dx != 0 and dy != 0 and (blocked[cx + dx, cy] or blocked[cx, cy + dy]):
                        continue
                    nxt = (nx_, ny_)
                    if nxt not in vis:
                        vis.add(nxt)
                        q.append(nxt)
        if len(vis) > len(best_comp):
            best_comp = vis

    return nx, ny, resolution, best_comp


# ---------------------------------------------------------------------------
# Main Full-Scale Park Builder
# ---------------------------------------------------------------------------

def build_park(
    mapping_dir: Path = DEFAULT_MAPPING_DIR,
    osm_override: Optional[Path] = None,
    out_path: Path = Path("park.xml"),
    num_litter: int = DEFAULT_NUM_LITTER,
    tex_size: int = DEFAULT_TEX_SIZE,
    hfield_max_res: int = DEFAULT_HFIELD_MAX_RES,
    seed: int = 42,
) -> None:
    assets_found = discover_mapping_assets(mapping_dir, osm_override=osm_override)
    osm_path = assets_found["osm"]
    if osm_path is None or not osm_path.exists():
        raise FileNotFoundError(f"No .osm file found in '{mapping_dir}' or workspace root.")

    rng = random.Random(seed)
    out_dir = out_path.parent

    # 1. Parse raw OSM in WGS84 lat/lon first to determine the exact full Highams Park boundary
    tree = ET.parse(osm_path)
    root = tree.getroot()
    b_el = root.find("bounds")
    osm_minlat = float(b_el.attrib["minlat"]) if b_el is not None else 51.6083
    osm_maxlat = float(b_el.attrib["maxlat"]) if b_el is not None else 51.6172
    osm_minlon = float(b_el.attrib["minlon"]) if b_el is not None else 0.0070
    osm_maxlon = float(b_el.attrib["maxlon"]) if b_el is not None else 0.0172

    nodes_ll: Dict[str, Tuple[float, float]] = {}
    node_tags: Dict[str, Dict[str, str]] = {}
    for n in root.findall("node"):
        nid = n.attrib["id"]
        nodes_ll[nid] = (float(n.attrib["lat"]), float(n.attrib["lon"]))
        tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
        if tags:
            node_tags[nid] = tags

    ways: Dict[str, Tuple[List[str], Dict[str, str]]] = {}
    for w in root.findall("way"):
        ways[w.attrib["id"]] = (
            [nd.attrib["ref"] for nd in w.findall("nd")],
            {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")},
        )

    relations: Dict[str, Tuple[List[Tuple[str, str, str]], Dict[str, str]]] = {}
    for r in root.findall("relation"):
        relations[r.attrib["id"]] = (
            [(m.attrib["type"], m.attrib["ref"], m.attrib.get("role", "")) for m in r.findall("member")],
            {t.attrib["k"]: t.attrib["v"] for t in r.findall("tag")},
        )

    # Identify core Highams Park polygons in lat/lon:
    #   - The Highams Park (`leisure=park`, Highams Park)
    #   - Highams Park Boating Lake (`natural=water`, `water=lake`)
    #   - Adjacent park woodland polygons that stay cleanly within the OSM Highams Park extract
    #     (excludes vast external Epping Forest ways extending >1km outside the OSM bounds)
    def ring_within_extract(ring_nids: Sequence[str], pad_lat: float = 0.0005, pad_lon: float = 0.0008) -> bool:
        pts = [nodes_ll[nid] for nid in ring_nids if nid in nodes_ll]
        if len(pts) < 3:
            return False
        lats = [p[0] for p in pts]
        lons = [p[1] for p in pts]
        return (
            min(lats) >= osm_minlat - pad_lat
            and max(lats) <= osm_maxlat + pad_lat
            and min(lons) >= osm_minlon - pad_lon
            and max(lons) <= osm_maxlon + pad_lon
        )

    core_park_nids: List[List[str]] = []
    lake_outer_nids: List[List[str]] = []
    lake_island_nids: List[List[str]] = []
    woodland_candidate_nids: List[Tuple[List[str], List[List[str]]]] = []
    grass_meadow_nids: List[List[str]] = []

    for wid, (nds, tags) in ways.items():
        if tags.get("leisure") == "park" and len(nds) >= 4:
            if "highams" in tags.get("name", "").lower() or ring_within_extract(nds):
                core_park_nids.append(nds)
        elif tags.get("landuse") in ("grass", "meadow") and len(nds) >= 4 and ring_within_extract(nds):
            grass_meadow_nids.append(nds)
        elif (tags.get("natural") == "wood" or tags.get("landuse") == "forest") and len(nds) >= 4:
            if ring_within_extract(nds):
                woodland_candidate_nids.append((nds, []))

    for rid, (members, tags) in relations.items():
        if tags.get("natural") == "water" or tags.get("water") in ("lake", "pond"):
            ow = [ways[mid][0] for mt, mid, role in members if mt == "way" and role == "outer" and mid in ways]
            iw = [ways[mid][0] for mt, mid, role in members if mt == "way" and role == "inner" and mid in ways]
            for ring in stitch_way_chains(ow):
                if ring_within_extract(ring):
                    lake_outer_nids.append(ring)
            for ring in stitch_way_chains(iw):
                if ring_within_extract(ring):
                    lake_island_nids.append(ring)
        elif tags.get("natural") == "wood" or tags.get("landuse") == "forest":
            ow = [ways[mid][0] for mt, mid, role in members if mt == "way" and role == "outer" and mid in ways]
            iw = [ways[mid][0] for mt, mid, role in members if mt == "way" and role == "inner" and mid in ways]
            inners = [ring for ring in stitch_way_chains(iw) if len(ring) >= 3]
            for ring in stitch_way_chains(ow):
                if ring_within_extract(ring):
                    woodland_candidate_nids.append((ring, inners))

    # Keep ONLY woodland polygons directly touching/bordering The Highams Park or Highams Park Lake
    # (rejects detached external woodland parcels separated by residential roads)
    ref_lat0 = 51.6115
    ref_m_lat = 110540.0
    ref_m_lon = 111320.0 * math.cos(math.radians(ref_lat0))
    ref_anchor_pts = [
        (nodes_ll[nid][1] * ref_m_lon, nodes_ll[nid][0] * ref_m_lat)
        for r in (core_park_nids + lake_outer_nids)
        for nid in r
        if nid in nodes_ll
    ]

    selected_woodland_nids: List[Tuple[List[str], List[List[str]]]] = []
    for outer, inners in woodland_candidate_nids:
        pts_m = [(nodes_ll[nid][1] * ref_m_lon, nodes_ll[nid][0] * ref_m_lat) for nid in outer if nid in nodes_ll]
        if len(pts_m) < 3:
            continue
        # Must come within 25m of The Highams Park meadow or Highams Park Boating Lake
        min_d = min(
            math.hypot(px - ax, py - ay)
            for px, py in pts_m
            for ax, ay in ref_anchor_pts
        )
        if min_d <= 25.0:
            selected_woodland_nids.append((outer, inners))

    # Compute true 1:1 full-park geographic center & bounding box
    all_park_ll: List[Tuple[float, float]] = []
    for ring in core_park_nids + lake_outer_nids + [o for o, _ in selected_woodland_nids]:
        for nid in ring:
            if nid in nodes_ll:
                all_park_ll.append(nodes_ll[nid])

    center_lat = 0.5 * (min(p[0] for p in all_park_ll) + max(p[0] for p in all_park_ll))
    center_lon = 0.5 * (min(p[1] for p in all_park_ll) + max(p[1] for p in all_park_ll))
    m_per_deg_lat = 110540.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat))

    # Project EVERY node at true 1:1 scale (1.0 m in OSM = 1.0 m in MuJoCo!)
    nodes_xy: Dict[str, Point2D] = {
        nid: ((lon - center_lon) * m_per_deg_lon, (lat - center_lat) * m_per_deg_lat)
        for nid, (lat, lon) in nodes_ll.items()
    }

    park_meadow_polys: List[List[Point2D]] = [
        clean_polygon([nodes_xy[nid] for nid in ring if nid in nodes_xy])
        for ring in core_park_nids
    ]
    lake_outers: List[List[Point2D]] = [
        clean_polygon([nodes_xy[nid] for nid in ring if nid in nodes_xy])
        for ring in lake_outer_nids
    ]
    lake_islands: List[List[Point2D]] = [
        clean_polygon([nodes_xy[nid] for nid in ring if nid in nodes_xy])
        for ring in lake_island_nids
    ]
    park_woodland_regions: List[Tuple[List[Point2D], List[List[Point2D]]]] = []
    for outer, inners in selected_woodland_nids:
        o_pts = clean_polygon([nodes_xy[nid] for nid in outer if nid in nodes_xy])
        i_pts = [clean_polygon([nodes_xy[nid] for nid in h if nid in nodes_xy]) for h in inners]
        i_pts = [h for h in i_pts if len(h) >= 3]
        if len(o_pts) >= 3:
            park_woodland_regions.append((o_pts, i_pts))

    # Include any explicit landuse=grass/meadow polygons strictly inside the main park
    for ring in grass_meadow_nids:
        pts = clean_polygon([nodes_xy[nid] for nid in ring if nid in nodes_xy])
        if len(pts) >= 3:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            if any(point_in_polygon((cx, cy), mp) for mp in park_meadow_polys):
                park_meadow_polys.append(pts)

    # Full-park world bounding box (symmetric around (0, 0) for MuJoCo <hfield>!)
    all_park_xy = (
        [p for poly in park_meadow_polys for p in poly]
        + [p for poly in lake_outers for p in poly]
        + [p for outer, _ in park_woodland_regions for p in outer]
    )
    half_x = math.ceil(max(abs(p[0]) for p in all_park_xy) + DEFAULT_PARK_MARGIN_M)
    half_y = math.ceil(max(abs(p[1]) for p in all_park_xy) + DEFAULT_PARK_MARGIN_M)
    xmin, xmax = -float(half_x), float(half_x)
    ymin, ymax = -float(half_y), float(half_y)

    # Preliminary coarse park mask (used for strict park-only clipping of footpaths/props)
    park_union_polys: List[List[Point2D]] = (
        list(park_meadow_polys)
        + list(lake_outers)
        + [outer for outer, _ in park_woodland_regions]
    )

    def _in_raw_park(pt: Point2D, tol: float = 4.0) -> bool:
        for poly in park_union_polys:
            if point_in_polygon(pt, poly) or point_to_polygon_edge_dist(pt, poly) <= tol:
                return True
        return False

    # 2. Extract ONLY in-park footpaths, plazas, bridges, streams, playgrounds, pier, buildings, fences, trees
    footpath_segments: List[Tuple[str, Segment2D, str, float]] = []
    all_path_segs_only: List[Segment2D] = []
    plaza_polys: List[Tuple[str, List[Point2D]]] = []
    bridges: List[Tuple[str, Segment2D]] = []
    streams: List[Segment2D] = []
    playgrounds: List[Tuple[str, List[Point2D]]] = []
    piers: List[Tuple[str, List[Point2D]]] = []
    osm_fences: List[Segment2D] = []
    cafe_buildings: List[Tuple[str, List[Point2D]]] = []
    shed_buildings: List[Tuple[str, List[Point2D]]] = []
    osm_tree_row_pts: List[Point2D] = []

    for wid, (nds, tags) in ways.items():
        pts = [nodes_xy[nid] for nid in nds if nid in nodes_xy]
        if len(pts) < 2:
            continue

        hw = tags.get("highway", "")
        surface = tags.get("surface", "")

        # Mapped tree rows inside park
        if tags.get("natural") == "tree_row":
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                steps = max(1, int(L / 10.0))
                for k in range(steps + 1):
                    t = k / steps
                    p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                    if _in_raw_park(p, tol=2.0):
                        osm_tree_row_pts.append(p)
            continue

        # Pedestrian area / Cafe plaza
        if hw == "pedestrian" and tags.get("area") == "yes" and len(pts) >= 3:
            cxy = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            if _in_raw_park(cxy, tol=8.0):
                plaza_polys.append((wid, clean_polygon(pts)))
            continue

        # Footpaths / trails / tracks / cycleways / bridges — strictly inside park!
        if hw in ("footway", "path", "bridleway", "cycleway", "track", "pedestrian", "steps"):
            if tags.get("footway") == "crossing":
                continue
            is_bridge = tags.get("bridge") == "yes"
            if surface in ("dirt", "unpaved", "earth", "mud"):
                mat, width = "mat_dirt", 2.0
            elif surface in ("gravel", "compacted", "fine_gravel"):
                mat, width = "mat_gravel", 2.4
            else:
                mat, width = "mat_asphalt", 2.8
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.25:
                    continue
                mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
                if not (_in_raw_park(mid, tol=5.5) and (_in_raw_park(a, tol=8.0) or _in_raw_park(b, tol=8.0))):
                    continue
                seg = (a, b)
                if is_bridge:
                    bridges.append((wid, seg))
                else:
                    footpath_segments.append((wid, seg, mat, width))
                all_path_segs_only.append(seg)
            continue

        # Streams (River Ching) strictly inside park & outside lake
        if tags.get("waterway") == "stream" and tags.get("tunnel") != "culvert":
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
                if _in_raw_park(mid, tol=2.0) and not any(point_in_polygon(mid, lp) for lp in lake_outers):
                    streams.append((a, b))
            continue

        # Pier
        if tags.get("man_made") == "pier" and len(pts) >= 3:
            cxy = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            if _in_raw_park(cxy, tol=5.0):
                piers.append((wid, clean_polygon(pts)))
            continue

        # Playgrounds strictly inside park
        if tags.get("leisure") == "playground" and len(pts) >= 3:
            cxy = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            if _in_raw_park(cxy, tol=2.0):
                playgrounds.append((wid, clean_polygon(pts)))
            continue

        # OSM barrier=fence strictly inside/bordering park
        if tags.get("barrier") == "fence":
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
                if _in_raw_park(mid, tol=6.0):
                    osm_fences.append((a, b))
            continue

        # Park Buildings ONLY (Humphry's Cafe, Boat Center, in-park sheds — ZERO external houses!)
        if "building" in tags and len(pts) >= 3:
            poly_c = clean_polygon(pts)
            if len(poly_c) < 3:
                continue
            cx = sum(p[0] for p in poly_c) / len(poly_c)
            cy = sum(p[1] for p in poly_c) / len(poly_c)
            if tags.get("amenity") == "cafe" or "humphry" in tags.get("name", "").lower():
                cafe_buildings.append((wid, poly_c))
            elif (tags.get("building") == "shed" or "boat" in tags.get("name", "").lower()) and _in_raw_park((cx, cy), tol=8.0):
                shed_buildings.append((wid, poly_c))
            elif any(point_in_polygon((cx, cy), mp) for mp in park_meadow_polys):
                shed_buildings.append((wid, poly_c))

    # Extract strictly in-park OSM point features
    osm_benches: List[Tuple[str, Point2D]] = []
    osm_trees: List[Tuple[str, Point2D]] = []
    osm_bike_racks: List[Tuple[str, Point2D]] = []
    for nid, tags in node_tags.items():
        pt = nodes_xy[nid]
        if not _in_raw_park(pt, tol=4.0):
            continue
        if tags.get("amenity") == "bench":
            osm_benches.append((nid, pt))
        elif tags.get("natural") == "tree":
            osm_trees.append((nid, pt))
        elif tags.get("amenity") == "bicycle_parking":
            osm_bike_racks.append((nid, pt))

    # 2.5 Detect real unmapped specimen trees & copses inside the open Highams Park meadow
    #     from the aerial reference in `mapping data/` (never draping the raw photo)
    meadow_polys_ll = [
        [nodes_ll[nid] for nid in ring if nid in nodes_ll]
        for ring in core_park_nids
    ]
    meadow_paths_ll: List[List[Tuple[float, float]]] = []
    excl_polys_ll: List[List[Tuple[float, float]]] = []
    for wid, (nds, tags) in ways.items():
        pts_ll = [nodes_ll[nid] for nid in nds if nid in nodes_ll]
        if len(pts_ll) < 2:
            continue
        if tags.get("highway") in ("footway", "path", "bridleway", "cycleway", "pedestrian", "track"):
            meadow_paths_ll.append(pts_ll)
        if (tags.get("amenity") == "cafe" or tags.get("leisure") == "playground" or "building" in tags) and len(pts_ll) >= 3:
            excl_polys_ll.append(pts_ll)

    detected_meadow_trees: List[Tuple[float, float, float]] = detect_meadow_trees_from_reference(
        sat_path=assets_found["sat_ref"],
        osm_bounds=(osm_minlat, osm_minlon, osm_maxlat, osm_maxlon),
        meadow_polys_ll=meadow_polys_ll,
        meadow_paths_ll=meadow_paths_ll,
        excl_polys_ll=excl_polys_ll,
        center_lat=center_lat,
        center_lon=center_lon,
    )

    # 3. Procedurally render crisp 2048x2048 stylized satellite ground texture (`park_ground_tex.png`)
    ground_tex_path = out_dir / "park_ground_tex.png"
    park_mask_2d = render_procedural_ground_texture(
        out_path=ground_tex_path,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        park_meadow_polys=park_meadow_polys,
        park_woodland_regions=park_woodland_regions,
        lake_outers=lake_outers,
        lake_islands=lake_islands,
        streams=streams,
        plaza_polys=plaza_polys,
        playgrounds=playgrounds,
        footpath_segments=footpath_segments,
        bridges=bridges,
        tex_size=tex_size,
    )
    park_lookup = ParkMaskLookup(park_mask_2d, xmin, xmax, ymin, ymax)

    # 4. Build real 3D Terrain Heightfield from DEFRA 1m LiDAR DTM
    terrain = build_terrain_field(
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        center_lat=center_lat,
        center_lon=center_lon,
        park_mask_polys=park_union_polys,
        lake_outers=lake_outers,
        lake_islands=lake_islands,
        dtm_tif=assets_found["dtm_tif"],
        dtm_tfw=assets_found["dtm_tfw"],
        max_res=hfield_max_res,
    )

    hfield_npy_path = out_dir / "park_heightfield.npy"
    hfield_json_path = out_dir / "park_heightfield.json"
    np.save(hfield_npy_path, terrain.heights)
    hfield_meta = {
        "file": hfield_npy_path.name,
        "row_order": "north_to_south",
        "nrow": terrain.nrow,
        "ncol": terrain.ncol,
        "xmin": round(xmin, 3),
        "xmax": round(xmax, 3),
        "ymin": round(ymin, 3),
        "ymax": round(ymax, 3),
        "z_min": round(terrain.z_min, 4),
        "z_max": round(terrain.z_max, 4),
        "z_lake": round(terrain.z_lake, 4),
        "width_m": round(xmax - xmin, 2),
        "height_m": round(ymax - ymin, 2),
        "scale": 1.0,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "source": terrain.source,
    }
    hfield_json_path.write_text(json.dumps(hfield_meta, indent=2) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # Assemble MuJoCo 4.0 MJCF XML
    # -----------------------------------------------------------------------
    mjcf = ET.Element("mujoco", {"model": "highams_park_full"})
    ET.SubElement(mjcf, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(mjcf, "option", {"gravity": "0 0 -9.81", "timestep": "0.002"})

    max_span = max(xmax - xmin, ymax - ymin)
    mid_z = 0.5 * (terrain.z_min + terrain.z_max)

    visual = ET.SubElement(mjcf, "visual")
    ET.SubElement(visual, "global", {"azimuth": "128", "elevation": "-32", "offwidth": "1920", "offheight": "1080"})
    ET.SubElement(visual, "headlight", {"ambient": "0.30 0.31 0.30", "diffuse": "0.42 0.42 0.40", "specular": "0.05 0.05 0.05"})
    ET.SubElement(visual, "rgba", {"haze": "0.78 0.87 0.96 1"})
    ET.SubElement(visual, "quality", {"shadowsize": "4096"})
    ET.SubElement(visual, "map", {"znear": "0.00025", "zfar": "12", "fogstart": "1400", "fogend": "3200"})
    ET.SubElement(mjcf, "statistic", {"center": f"0 0 {mid_z:.2f}", "extent": f"{max_span * 0.56:.1f}"})

    asset = ET.SubElement(mjcf, "asset")
    ET.SubElement(
        asset,
        "texture",
        {"type": "skybox", "builtin": "gradient", "rgb1": "0.46 0.72 0.95", "rgb2": "0.87 0.93 0.99", "width": "512", "height": "512"},
    )

    # Full-scale 3D Terrain <hfield>
    z_span = terrain.z_max - terrain.z_min
    ET.SubElement(
        asset,
        "hfield",
        {
            "name": "park_hfield",
            "nrow": str(terrain.nrow),
            "ncol": str(terrain.ncol),
            "elevation": terrain.normalized_elevation_string(),
            "size": f"{half_x:.3f} {half_y:.3f} {z_span:.5f} 2.0",
        },
    )

    # Matte procedural satellite-style ground texture draped 1:1 on <hfield>
    ET.SubElement(asset, "texture", {"name": "tex_ground", "type": "2d", "file": ground_tex_path.name})

    materials = [
        ("mat_terrain", {"texture": "tex_ground", "rgba": "0.68 0.70 0.68 1", "texrepeat": "1 1", "texuniform": "false", "specular": "0", "shininess": "0", "reflectance": "0"}),
        ("mat_water", {"rgba": "0.10 0.30 0.48 0.88", "specular": "0.28", "shininess": "0.35", "reflectance": "0.08"}),
        ("mat_wood_trunk", {"rgba": "0.33 0.22 0.14 1", "specular": "0.04", "shininess": "0.06"}),
        ("mat_fence_wood", {"rgba": "0.44 0.31 0.19 1", "specular": "0.05", "shininess": "0.08"}),
        ("mat_fence_post", {"rgba": "0.35 0.24 0.14 1", "specular": "0.05", "shininess": "0.08"}),
        # Natural varied British woodland green canopy shades
        ("mat_foliage_1", {"rgba": "0.11 0.29 0.11 1", "specular": "0.03", "shininess": "0.06"}),
        ("mat_foliage_2", {"rgba": "0.15 0.36 0.14 1", "specular": "0.04", "shininess": "0.08"}),
        ("mat_foliage_3", {"rgba": "0.20 0.42 0.16 1", "specular": "0.04", "shininess": "0.08"}),
        ("mat_foliage_4", {"rgba": "0.18 0.33 0.13 1", "specular": "0.03", "shininess": "0.06"}),
        ("mat_foliage_5", {"rgba": "0.26 0.44 0.17 1", "specular": "0.04", "shininess": "0.08"}),
        ("mat_foliage_6", {"rgba": "0.14 0.31 0.15 1", "specular": "0.03", "shininess": "0.06"}),
        ("mat_bench_wood", {"rgba": "0.48 0.31 0.16 1", "specular": "0.10", "shininess": "0.16"}),
        ("mat_bench_iron", {"rgba": "0.17 0.19 0.21 1", "specular": "0.35", "shininess": "0.4"}),
        ("mat_cafe_wall", {"rgba": "0.82 0.76 0.66 1", "specular": "0.06", "shininess": "0.10"}),
        ("mat_cafe_roof", {"rgba": "0.24 0.27 0.32 1", "specular": "0.16", "shininess": "0.22"}),
        ("mat_cafe_awning", {"rgba": "0.72 0.20 0.17 1", "specular": "0.10", "shininess": "0.14"}),
        ("mat_shed_wall", {"rgba": "0.38 0.28 0.19 1", "specular": "0.06", "shininess": "0.10"}),
        ("mat_shed_roof", {"rgba": "0.22 0.24 0.23 1", "specular": "0.14", "shininess": "0.20"}),
        ("mat_glass", {"rgba": "0.18 0.31 0.41 0.92", "specular": "0.70", "shininess": "0.8", "reflectance": "0.25"}),
        ("mat_pier_wood", {"rgba": "0.52 0.38 0.24 1", "specular": "0.08", "shininess": "0.12"}),
        ("mat_metal", {"rgba": "0.54 0.57 0.60 1", "specular": "0.55", "shininess": "0.65"}),
        ("mat_bin_pad", {"rgba": "0.48 0.49 0.50 1", "specular": "0.04", "shininess": "0.08"}),
        ("mat_bin_recycling", {"rgba": "0.10 0.44 0.84 1", "specular": "0.25", "shininess": "0.35"}),
        ("mat_bin_recycling_lid", {"rgba": "0.24 0.60 0.94 1", "specular": "0.30", "shininess": "0.40"}),
        ("mat_bin_nonrecycling", {"rgba": "0.18 0.19 0.21 1", "specular": "0.20", "shininess": "0.30"}),
        ("mat_bin_nonrecycling_lid", {"rgba": "0.30 0.32 0.35 1", "specular": "0.25", "shininess": "0.35"}),
        ("mat_bin_hazardous", {"rgba": "0.84 0.15 0.13 1", "specular": "0.30", "shininess": "0.40"}),
        ("mat_bin_hazardous_accent", {"rgba": "0.95 0.78 0.06 1", "specular": "0.30", "shininess": "0.40"}),
    ]
    for mat_name, mat_attrs in materials:
        ET.SubElement(asset, "material", {"name": mat_name, **mat_attrs})

    # Register Google Scanned Objects litter meshes & textures
    for item in LITTER_CATALOG:
        stem, sc = item["stem"], item["scale"]
        ET.SubElement(asset, "texture", {"name": f"tex_litter_{stem}", "type": "2d", "file": item["tex"]})
        ET.SubElement(asset, "material", {"name": f"mat_litter_{stem}", "texture": f"tex_litter_{stem}", "specular": "0.20", "shininess": "0.30"})
        ET.SubElement(asset, "mesh", {"name": f"mesh_litter_{stem}", "file": item["obj"], "scale": f"{sc:.3f} {sc:.3f} {sc:.3f}"})

    # Flat reflective lake water surface mesh at exact `LAKE_WATER_Z = 0.0`
    lake_mesh_names: List[str] = []
    for idx, poly in enumerate(lake_outers):
        mdata = make_prism_mesh_data(poly, z_bottom=LAKE_WATER_Z - 0.25, z_top=LAKE_WATER_Z)
        if mdata:
            mname = f"lake_mesh_{idx}"
            ET.SubElement(asset, "mesh", {"name": mname, "vertex": mdata[0], "face": mdata[1]})
            lake_mesh_names.append(mname)

    # -----------------------------------------------------------------------
    # Worldbody
    # -----------------------------------------------------------------------
    world = ET.SubElement(mjcf, "worldbody")

    # Balanced soft daylight (matte terrain won't wash out or glare)
    ET.SubElement(
        world,
        "light",
        {
            "name": "sun_main",
            "directional": "true",
            "castshadow": "true",
            "pos": "300 -350 480",
            "dir": "-0.42 0.46 -0.78",
            "diffuse": "0.76 0.74 0.69",
            "specular": "0.18 0.18 0.16",
            "ambient": "0.22 0.24 0.25",
        },
    )
    ET.SubElement(
        world,
        "light",
        {
            "name": "sky_fill",
            "directional": "true",
            "castshadow": "false",
            "pos": "-260 280 400",
            "dir": "0.30 -0.35 -0.89",
            "diffuse": "0.20 0.24 0.30",
            "specular": "0.0 0.0 0.0",
            "ambient": "0.08 0.09 0.11",
        },
    )

    # Wide full-park overview & bird's-eye cameras
    overview_pos = (420.0, -560.0, 320.0)
    overview_target = (0.0, -40.0, mid_z)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "overview",
            "mode": "fixed",
            "pos": f"{overview_pos[0]:.1f} {overview_pos[1]:.1f} {overview_pos[2]:.1f}",
            "xyaxes": lookat_xyaxes(overview_pos, overview_target),
            "fovy": "50",
        },
    )
    ET.SubElement(
        world,
        "camera",
        {
            "name": "top_down",
            "mode": "fixed",
            "pos": f"0.0 0.0 {max_span * 1.15:.1f}",
            "xyaxes": "1 0 0 0 1 0",
            "fovy": "50",
        },
    )

    # Full-scale 3D Terrain <hfield> with matte procedural satellite texture
    add_geom(
        world,
        name="ground_terrain",
        type="hfield",
        hfield="park_hfield",
        pos=f"0 0 {terrain.z_min:.5f}",
        material="mat_terrain",
        friction="0.9 0.005 0.0001",
    )

    # Flat lake water surface
    water_body = ET.SubElement(world, "body", {"name": "highams_park_lake"})
    for mname in lake_mesh_names:
        add_geom(water_body, name=f"geom_{mname}", type="mesh", mesh=mname, material="mat_water", contype="0", conaffinity="0")

    # Raised wooden footbridges
    paths_body = ET.SubElement(world, "body", {"name": "footbridges"})
    for idx, (wid, (a, b)) in enumerate(bridges):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(math.hypot(dx, dy), 3.0)
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        zb = max(terrain.get_height(mx, my), LAKE_WATER_Z + 0.15)
        yaw = math.atan2(dy, dx)
        b_body = ET.SubElement(paths_body, "body", {"name": f"footbridge_{idx}", "pos": f"{mx:.3f} {my:.3f} {zb:.3f}", "quat": yaw_to_quat(yaw)})
        add_geom(b_body, name=f"bridge_deck_{idx}", type="box", pos="0 0 0.18", size=f"{length * 0.5:.3f} 1.35 0.07", material="mat_pier_wood")
        for side_y in (-1.30, 1.30):
            add_geom(b_body, type="box", pos=f"0 {side_y:.2f} 0.92", size=f"{length * 0.5:.3f} 0.05 0.05", material="mat_fence_wood")
            for px in (-length * 0.45, 0.0, length * 0.45):
                add_geom(b_body, type="cylinder", pos=f"{px:.3f} {side_y:.2f} 0.30", size="0.06 0.72", material="mat_fence_post")

    # Structured obstacle & park boundary metadata
    lake_circles = build_lake_exclusion_circles(lake_outers, spacing=12.0)
    obstacles_data: Dict[str, Any] = {
        "world_bounds": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax},
        "terrain": {
            "heightfield_npy": hfield_npy_path.name,
            "heightfield_json": hfield_json_path.name,
            "ground_texture": ground_tex_path.name,
            "z_min": round(terrain.z_min, 4),
            "z_max": round(terrain.z_max, 4),
            "z_lake": round(terrain.z_lake, 4),
            "source": terrain.source,
        },
        "park_boundary_polygons": [
            {"id": f"park_zone_{idx}", "polygon": [[round(x, 2), round(y, 2)] for x, y in poly]}
            for idx, poly in enumerate(park_union_polys)
        ],
        "lake_polygons": [
            {
                "id": f"lake_{idx}",
                "type": "water",
                "recommended_buffer_m": 1.8,
                "polygon": [[round(x, 2), round(y, 2)] for x, y in poly],
            }
            for idx, poly in enumerate(lake_outers)
        ],
        "lake_circles": lake_circles,
        "stream_segments": [
            {
                "id": f"river_ching_{idx}",
                "type": "water",
                "p0": [round(a[0], 2), round(a[1], 2)],
                "p1": [round(b[0], 2), round(b[1], 2)],
                "half_width": 0.9,
            }
            for idx, (a, b) in enumerate(streams)
            if math.hypot(b[0] - a[0], b[1] - a[1]) >= 0.4
        ],
        "polygons": [],
        "boxes": [],
        "circles": [],
    }

    # -----------------------------------------------------------------------
    # Park Buildings & Features (Humphry's Cafe, Boat Center, Pier, Playgrounds, Bike Racks)
    # -----------------------------------------------------------------------
    buildings_body = ET.SubElement(world, "body", {"name": "park_buildings_and_features"})
    plaza_center: Optional[Point2D] = None
    if plaza_polys:
        p0 = plaza_polys[0][1]
        plaza_center = (sum(p[0] for p in p0) / len(p0), sum(p[1] for p in p0) / len(p0))
        for ti, (ox, oy) in enumerate(((-2.4, 1.0), (2.4, 1.2), (0.0, 3.2))):
            tx, ty = plaza_center[0] + ox, plaza_center[1] + oy
            add_cafe_table(buildings_body, f"cafe_table_{ti}", tx, ty, terrain.get_height(tx, ty))
            obstacles_data["circles"].append({"id": f"cafe_table_{ti}", "type": "cafe_table", "x": round(tx, 2), "y": round(ty, 2), "radius": 1.15})

    cafe_xy: Point2D = (0.0, -300.0)
    for idx, (wid, poly) in enumerate(cafe_buildings):
        add_cafe_building(buildings_body, f"humphrys_cafe_{idx}", poly, terrain, face_target=plaza_center)
        cx, cy, w, d, yaw = polygon_obb(poly)
        cafe_xy = (cx, cy)
        corners = obb_corners(cx, cy, max(w, 6.0) + 0.6, max(d, 6.0) + 0.6, yaw)
        obstacles_data["polygons"].append({"id": f"humphrys_cafe_{idx}", "type": "building", "polygon": [[round(x, 2), round(y, 2)] for x, y in corners]})

    for idx, (wid, poly) in enumerate(shed_buildings):
        add_shed_building(buildings_body, f"boathouse_shed_{idx}", poly, terrain)
        cx, cy, w, d, yaw = polygon_obb(poly)
        corners = obb_corners(cx, cy, max(w, 3.5) + 0.5, max(d, 3.5) + 0.5, yaw)
        obstacles_data["polygons"].append({"id": f"boathouse_shed_{idx}", "type": "building", "polygon": [[round(x, 2), round(y, 2)] for x, y in corners]})

    pier_xy: Point2D = (-100.0, -250.0)
    for idx, (wid, poly) in enumerate(piers):
        add_pier(buildings_body, f"lakeside_pier_{idx}", poly, z_water=LAKE_WATER_Z)
        cx, cy, w, d, yaw = polygon_obb(poly)
        pier_xy = (cx, cy)
        corners = obb_corners(cx, cy, max(w, 2.5), max(d, 3.5), yaw)
        obstacles_data["polygons"].append({"id": f"lakeside_pier_{idx}", "type": "pier", "polygon": [[round(x, 2), round(y, 2)] for x, y in corners]})

    for idx, (wid, poly) in enumerate(playgrounds):
        add_playground_equipment(buildings_body, f"playground_equip_{idx}", poly, terrain)
        obstacles_data["polygons"].append(
            {"id": f"playground_{idx}", "type": "playground", "polygon": [[round(x, 2), round(y, 2)] for x, y in poly]}
        )

    for idx, (nid, (bx, by)) in enumerate(osm_bike_racks):
        _, _, tan = nearest_point_on_segments((bx, by), all_path_segs_only)
        yaw = math.atan2(tan[1], tan[0])
        add_bike_rack(buildings_body, f"bike_rack_{idx}", bx, by, terrain.get_height(bx, by), yaw, stands=4)
        obstacles_data["boxes"].append({"id": f"bike_rack_{idx}", "type": "bike_rack", "x": round(bx, 2), "y": round(by, 2), "half_x": 1.3, "half_y": 0.48, "yaw": round(yaw, 4)})

    # -----------------------------------------------------------------------
    # 3D Park Fences (OSM barrier=fence + Playground Enclosures + Park Perimeter)
    # -----------------------------------------------------------------------
    fences_body = ET.SubElement(world, "body", {"name": "park_fences"})
    fence_counter = 0

    def emit_subdivided_fence(a: Point2D, b: Point2D, panel_len: float = 12.0, check_path_gap: bool = True, height: float = 1.15) -> None:
        nonlocal fence_counter
        total_len = math.hypot(b[0] - a[0], b[1] - a[1])
        if total_len < 0.8:
            return
        n_panels = max(1, int(math.ceil(total_len / panel_len)))
        for k in range(n_panels):
            t0 = k / n_panels
            t1 = (k + 1) / n_panels
            p0 = (a[0] + t0 * (b[0] - a[0]), a[1] + t0 * (b[1] - a[1]))
            p1 = (a[0] + t1 * (b[0] - a[0]), a[1] + t1 * (b[1] - a[1]))
            mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
            if check_path_gap:
                d_path, _, _ = nearest_point_on_segments(mid, all_path_segs_only)
                if d_path < 3.2:
                    continue
            if any(point_in_polygon(mid, lp) for lp in lake_outers):
                continue
            obs = add_fence_segment(fences_body, f"fence_{fence_counter}", p0, p1, terrain, height=height)
            if obs is not None:
                obstacles_data["boxes"].append(obs)
                fence_counter += 1

    # 1. Explicit OSM barrier=fence ways
    for a, b in osm_fences:
        emit_subdivided_fence(a, b, panel_len=10.0, check_path_gap=False, height=1.15)

    # 2. Playground enclosure fences (leaving an entrance opening on the footpath side)
    for _, poly in playgrounds:
        if abs(signed_area(poly)) < 80.0:
            continue  # Skip narrow linear trim-trail strips
        n_v = len(poly)
        # Find edge closest to footpath to leave an open pedestrian entrance
        best_ei = 0
        best_d = 1e9
        for i in range(n_v):
            a, b = poly[i], poly[(i + 1) % n_v]
            mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
            d_p, _, _ = nearest_point_on_segments(mid, all_path_segs_only)
            if d_p < best_d:
                best_d, best_ei = d_p, i
        for i in range(n_v):
            a, b = poly[i], poly[(i + 1) % n_v]
            if i == best_ei:
                # Leave a clean 3.5m gate opening in the middle of the footpath-facing side
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                if L > 6.0:
                    gap_frac = 1.75 / L
                    p_left = (a[0] + (0.5 - gap_frac) * (b[0] - a[0]), a[1] + (0.5 - gap_frac) * (b[1] - a[1]))
                    p_right = (a[0] + (0.5 + gap_frac) * (b[0] - a[0]), a[1] + (0.5 + gap_frac) * (b[1] - a[1]))
                    emit_subdivided_fence(a, p_left, panel_len=8.0, check_path_gap=False, height=1.05)
                    emit_subdivided_fence(p_right, b, panel_len=8.0, check_path_gap=False, height=1.05)
                continue
            emit_subdivided_fence(a, b, panel_len=8.0, check_path_gap=False, height=1.05)

    # 3. Park perimeter fence along external edges bordering roads or residential areas
    #    (automatically skips internal meadow-to-woodland seams and footpath entrances!)
    perimeter_source_polys = list(park_meadow_polys[:1]) + [outer for outer, _ in park_woodland_regions]
    for poly in perimeter_source_polys:
        pts_ccw = clean_polygon(poly)
        if len(pts_ccw) < 3:
            continue
        if signed_area(pts_ccw) < 0:
            pts_ccw = list(reversed(pts_ccw))
        n_v = len(pts_ccw)
        for i in range(n_v):
            a, b = pts_ccw[i], pts_ccw[(i + 1) % n_v]
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy)
            if L < 2.0:
                continue
            # Outward normal for CCW polygon is (+dy/L, -dx/L)
            nx_out, ny_out = dy / L, -dx / L
            # Subdivide long perimeter edges so partially internal edges only fence external portions
            n_sub = max(1, int(math.ceil(L / 18.0)))
            for k in range(n_sub):
                t0, t1 = k / n_sub, (k + 1) / n_sub
                p0 = (a[0] + t0 * dx, a[1] + t0 * dy)
                p1 = (a[0] + t1 * dx, a[1] + t1 * dy)
                mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                probe_out = (mid[0] + nx_out * 9.0, mid[1] + ny_out * 9.0)
                if not park_lookup.contains(probe_out[0], probe_out[1]):
                    emit_subdivided_fence(p0, p1, panel_len=16.0, check_path_gap=True, height=1.20)

    # -----------------------------------------------------------------------
    # 15 Colour-Coded Waste Sorting Bins (5 Hubs x 3 Categories Along Footpaths)
    # -----------------------------------------------------------------------
    bins_body = ET.SubElement(world, "body", {"name": "waste_sorting_bins"})
    bins_metadata: List[Dict[str, Any]] = []
    placed_bin_positions: List[Point2D] = []

    # Compute meadow & lake landmark anchor hints dynamically from actual full-scale coordinates
    meadow_pts = [p for poly in park_meadow_polys[:1] for p in poly]
    mx_min, mx_max = min(p[0] for p in meadow_pts), max(p[0] for p in meadow_pts)
    my_min, my_max = min(p[1] for p in meadow_pts), max(p[1] for p in meadow_pts)
    m_cx, m_cy = 0.5 * (mx_min + mx_max), 0.5 * (my_min + my_max)

    lake_pts = [p for poly in lake_outers for p in poly]
    lx_max = max(p[0] for p in lake_pts)
    ly_min, ly_max = min(p[1] for p in lake_pts), max(p[1] for p in lake_pts)

    station_specs = [
        ("station1_lakeside", (pier_xy[0] + 18.0, pier_xy[1] + 25.0)),             # East lakeside promenade near pier
        ("station2_cafe", (cafe_xy[0] + 14.0, cafe_xy[1] + 28.0)),                 # Humphry's Cafe & south meadow walk
        ("station3_playground", (m_cx - 45.0, m_cy - 55.0)),                       # Central meadow / playground junction
        ("station4_east_meadow", (mx_max - 75.0, m_cy + 10.0)),                    # Upper curving eastern meadow footpath
        ("station5_north_meadow", (m_cx - 25.0, my_max - 55.0)),                   # North meadow / northern lake approach
    ]
    bin_categories = ("recycling", "nonrecycling", "hazardous")
    station1_pos: Point2D = (pier_xy[0] + 18.0, pier_xy[1] + 25.0)

    for st_idx, (st_name, anchor_hint) in enumerate(station_specs):
        _, closest_pt, tan = nearest_point_on_segments(anchor_hint, all_path_segs_only)
        tx, ty = tan
        nx, ny = -ty, tx
        if (anchor_hint[0] - closest_pt[0]) * nx + (anchor_hint[1] - closest_pt[1]) * ny < 0:
            nx, ny = -nx, -ny
            tx, ty = -tx, -ty

        st_x = closest_pt[0] + nx * 2.6
        st_y = closest_pt[1] + ny * 2.6
        if (
            not park_lookup.contains(st_x, st_y)
            or any(point_in_polygon((st_x, st_y), lp) or point_to_polygon_edge_dist((st_x, st_y), lp) < 2.5 for lp in lake_outers)
        ):
            nx, ny = -nx, -ny
            tx, ty = -tx, -ty
            st_x = closest_pt[0] + nx * 2.6
            st_y = closest_pt[1] + ny * 2.6

        if st_idx == 0:
            station1_pos = (st_x, st_y)
        st_z = terrain.get_height(st_x, st_y)
        bin_yaw = math.atan2(-ny, -nx) - math.pi * 0.5
        pad_yaw = math.atan2(ty, tx)

        add_geom(
            bins_body,
            name=f"{st_name}_pad",
            type="box",
            pos=f"{st_x:.3f} {st_y:.3f} {st_z - 0.08:.3f}",
            size="1.40 0.55 0.12",
            quat=yaw_to_quat(pad_yaw),
            material="mat_bin_pad",
            contype="0",
            conaffinity="0",
        )
        obstacles_data["boxes"].append(
            {"id": f"{st_name}_hub", "type": "bin_hub", "x": round(st_x, 2), "y": round(st_y, 2), "half_x": 1.40, "half_y": 0.45, "yaw": round(pad_yaw, 4)}
        )

        for b_idx, cat in enumerate(bin_categories):
            lateral = (b_idx - 1) * 0.82
            bx = st_x + tx * lateral
            by = st_y + ty * lateral
            bz = terrain.get_height(bx, by)
            bin_id = f"bin_{st_name}_{cat}"
            add_waste_bin(bins_body, bin_id, cat, bx, by, bz, bin_yaw)
            placed_bin_positions.append((bx, by))
            app_x = bx - nx * 1.80
            app_y = by - ny * 1.80
            bins_metadata.append(
                {
                    "id": bin_id,
                    "hub": st_name,
                    "category": BIN_CATEGORY_MAP[cat],
                    "x": round(bx, 2),
                    "y": round(by, 2),
                    "z": round(bz, 3),
                    "approach_x": round(app_x, 2),
                    "approach_y": round(app_y, 2),
                    "drop_site": f"{bin_id}_drop_site",
                }
            )

    # Feature cameras snapped to full-scale landmarks
    s1_z = terrain.get_height(station1_pos[0], station1_pos[1])
    bcam_pos = (station1_pos[0] + 6.0, station1_pos[1] - 5.5, s1_z + 3.2)
    bcam_tgt = (station1_pos[0], station1_pos[1], s1_z + 0.8)
    ET.SubElement(world, "camera", {"name": "lakeside_bins", "mode": "fixed", "pos": f"{bcam_pos[0]:.1f} {bcam_pos[1]:.1f} {bcam_pos[2]:.1f}", "xyaxes": lookat_xyaxes(bcam_pos, bcam_tgt), "fovy": "48"})

    cafe_z = terrain.get_height(cafe_xy[0], cafe_xy[1])
    ccam_pos = (cafe_xy[0] - 20.0, cafe_xy[1] + 22.0, cafe_z + 11.0)
    ccam_tgt = (cafe_xy[0], cafe_xy[1], cafe_z + 2.0)
    ET.SubElement(world, "camera", {"name": "cafe_plaza", "mode": "fixed", "pos": f"{ccam_pos[0]:.1f} {ccam_pos[1]:.1f} {ccam_pos[2]:.1f}", "xyaxes": lookat_xyaxes(ccam_pos, ccam_tgt), "fovy": "48"})

    ridge_pos = (mx_max - 40.0, m_cy + 30.0, terrain.get_height(mx_max - 40.0, m_cy + 30.0) + 28.0)
    ridge_tgt = (lx_max - 30.0, 0.5 * (ly_min + ly_max), 2.0)
    ET.SubElement(world, "camera", {"name": "meadow_ridge", "mode": "fixed", "pos": f"{ridge_pos[0]:.1f} {ridge_pos[1]:.1f} {ridge_pos[2]:.1f}", "xyaxes": lookat_xyaxes(ridge_pos, ridge_tgt), "fovy": "52"})

    # -----------------------------------------------------------------------
    # Benches along In-Park Footpaths
    # -----------------------------------------------------------------------
    benches_body = ET.SubElement(world, "body", {"name": "park_benches"})
    bench_positions: List[Point2D] = []

    for idx, (nid, (bx, by)) in enumerate(osm_benches):
        _, closest_pt, tan = nearest_point_on_segments((bx, by), all_path_segs_only)
        vx, vy = closest_pt[0] - bx, closest_pt[1] - by
        yaw = math.atan2(tan[1], tan[0]) if math.hypot(vx, vy) < 0.3 else math.atan2(vy, vx) - math.pi * 0.5
        add_bench(benches_body, f"bench_osm_{idx}", bx, by, terrain.get_height(bx, by), yaw)
        bench_positions.append((bx, by))
        obstacles_data["boxes"].append({"id": f"bench_osm_{idx}", "type": "bench", "x": round(bx, 2), "y": round(by, 2), "half_x": 0.95, "half_y": 0.38, "yaw": round(yaw, 4)})

    curated_bench_hints = [
        (pier_xy[0] + 22.0, pier_xy[1] - 40.0),
        (pier_xy[0] + 22.0, pier_xy[1] + 95.0),
        (cafe_xy[0] + 8.0, cafe_xy[1] + 80.0),
        (m_cx + 15.0, m_cy - 10.0),
        (m_cx + 80.0, m_cy - 30.0),
        (m_cx + 25.0, m_cy + 120.0),
        (lx_max + 20.0, ly_max - 60.0),
        (lx_max - 95.0, 0.5 * (ly_min + ly_max)),
    ]
    for idx, hint in enumerate(curated_bench_hints):
        _, closest_pt, tan = nearest_point_on_segments(hint, all_path_segs_only)
        tx, ty = tan
        nx, ny = -ty, tx
        if (hint[0] - closest_pt[0]) * nx + (hint[1] - closest_pt[1]) * ny < 0:
            nx, ny = -nx, -ny
        bx, by = closest_pt[0] + nx * 2.4, closest_pt[1] + ny * 2.4
        if not park_lookup.contains(bx, by):
            continue
        if any(point_in_polygon((bx, by), lp) or point_to_polygon_edge_dist((bx, by), lp) < 2.2 for lp in lake_outers):
            continue
        if any(math.hypot(bx - px, by - py) < 5.0 for px, py in placed_bin_positions + bench_positions):
            continue
        yaw = math.atan2(-ny, -nx) - math.pi * 0.5
        add_bench(benches_body, f"bench_park_{idx}", bx, by, terrain.get_height(bx, by), yaw)
        bench_positions.append((bx, by))
        obstacles_data["boxes"].append({"id": f"bench_park_{idx}", "type": "bench", "x": round(bx, 2), "y": round(by, 2), "half_x": 0.95, "half_y": 0.38, "yaw": round(yaw, 4)})

    # -----------------------------------------------------------------------
    # Accurate 3D Trees (STRICTLY inside OSM Woodland Polygons + Mapped tree/tree_row ONLY)
    # Zero random trees on open meadow or footpaths!
    # -----------------------------------------------------------------------
    trees_body = ET.SubElement(world, "body", {"name": "woodland_trees"})
    foliage_mats = ("mat_foliage_1", "mat_foliage_2", "mat_foliage_3", "mat_foliage_4", "mat_foliage_5", "mat_foliage_6")
    placed_trees: List[Point2D] = []
    building_polys = (
        [p for _, p in cafe_buildings]
        + [p for _, p in shed_buildings]
        + [p for _, p in playgrounds]
        + [p for _, p in plaza_polys]
        + [p for _, p in piers]
    )

    def is_in_woodland(pt: Point2D) -> bool:
        for outer, inners in park_woodland_regions:
            if point_in_polygon(pt, outer) and not any(point_in_polygon(pt, h) for h in inners):
                return True
        return False

    def is_valid_tree_spot(pt: Point2D, allow_island: bool = False, min_spacing: float = 11.5) -> bool:
        x, y = pt
        if not park_lookup.contains(x, y):
            return False
        on_island = any(point_in_polygon(pt, ip) for ip in lake_islands)
        if any(point_in_polygon(pt, lp) for lp in lake_outers) and not (allow_island and on_island):
            return False
        if not on_island:
            if any(point_to_polygon_edge_dist(pt, lp) < 2.2 for lp in lake_outers):
                return False
            d_path, _, _ = nearest_point_on_segments(pt, all_path_segs_only)
            if d_path < 3.6:
                return False
            for bp in building_polys:
                if point_in_polygon(pt, bp) or point_to_polygon_edge_dist(pt, bp) < 3.5:
                    return False
            if any(math.hypot(x - px, y - py) < 4.5 for px, py in placed_bin_positions + bench_positions):
                return False
        if any(math.hypot(x - tx, y - ty) < min_spacing for tx, ty in placed_trees):
            return False
        return True

    tree_counter = 0

    # 1. Explicit OSM natural=tree nodes & natural=tree_row points
    for pt in [p for _, p in osm_trees] + osm_tree_row_pts:
        if is_valid_tree_spot(pt, min_spacing=6.0):
            h = rng.uniform(9.0, 14.0)
            tr = rng.uniform(0.28, 0.42)
            add_tree(trees_body, f"tree_osm_{tree_counter}", pt[0], pt[1], terrain.get_height(pt[0], pt[1]), h, tr, rng.uniform(3.2, 4.8), rng.choice(foliage_mats), rng)
            obstacles_data["circles"].append({"id": f"tree_osm_{tree_counter}", "type": "tree", "x": round(pt[0], 2), "y": round(pt[1], 2), "radius": round(tr + 0.25, 2)})
            placed_trees.append(pt)
            tree_counter += 1

    # 2. Wooded island trees inside Highams Park Lake
    for island_poly in lake_islands:
        xs_i = [p[0] for p in island_poly]
        ys_i = [p[1] for p in island_poly]
        for _ in range(35):
            cand = (rng.uniform(min(xs_i), max(xs_i)), rng.uniform(min(ys_i), max(ys_i)))
            if point_in_polygon(cand, island_poly) and is_valid_tree_spot(cand, allow_island=True, min_spacing=5.5):
                add_tree(trees_body, f"tree_island_{tree_counter}", cand[0], cand[1], terrain.get_height(cand[0], cand[1]), rng.uniform(7.5, 11.5), rng.uniform(0.22, 0.34), rng.uniform(2.6, 3.8), rng.choice(foliage_mats), rng)
                placed_trees.append(cand)
                tree_counter += 1

    # 3. Dense woodland forest ONLY inside OSM natural=wood / landuse=forest polygons
    #    (strictly excluding open meadows and woodland inner grassy clearings!)
    wood_grid_step = 13.5
    gx = xmin + 8.0
    while gx <= xmax - 8.0:
        gy = ymin + 8.0
        while gy <= ymax - 8.0:
            cand = (gx + rng.uniform(-4.5, 4.5), gy + rng.uniform(-4.5, 4.5))
            if is_in_woodland(cand) and not any(point_in_polygon(cand, mp) for mp in park_meadow_polys):
                if is_valid_tree_spot(cand, min_spacing=10.2):
                    h = rng.uniform(8.5, 15.2)
                    tr = rng.uniform(0.26, 0.44)
                    add_tree(
                        trees_body,
                        f"tree_wood_{tree_counter}",
                        cand[0],
                        cand[1],
                        terrain.get_height(cand[0], cand[1]),
                        height=h,
                        trunk_r=tr,
                        canopy_r=rng.uniform(3.4, 5.4),
                        foliage_mat=rng.choice(foliage_mats),
                        rng=rng,
                    )
                    obstacles_data["circles"].append(
                        {"id": f"tree_wood_{tree_counter}", "type": "tree", "x": round(cand[0], 2), "y": round(cand[1], 2), "radius": round(tr + 0.25, 2)}
                    )
                    placed_trees.append(cand)
                    tree_counter += 1
            gy += wood_grid_step
        gx += wood_grid_step

    # 4. Real meadow specimen trees & copses detected from aerial reference inside The Highams Park
    meadow_tree_count = 0
    for wx, wy, rad_m in detected_meadow_trees:
        pt = (wx, wy)
        if not any(point_in_polygon(pt, mp) for mp in park_meadow_polys):
            continue
        if is_valid_tree_spot(pt, min_spacing=6.8):
            canopy_r = max(3.2, min(6.2, rad_m * rng.uniform(0.95, 1.12)))
            h = max(8.0, min(16.5, canopy_r * rng.uniform(2.2, 2.7)))
            tr = max(0.24, min(0.46, canopy_r * 0.085))
            add_tree(
                trees_body,
                f"tree_meadow_{tree_counter}",
                wx,
                wy,
                terrain.get_height(wx, wy),
                height=h,
                trunk_r=tr,
                canopy_r=canopy_r,
                foliage_mat=rng.choice(foliage_mats),
                rng=rng,
            )
            obstacles_data["circles"].append(
                {"id": f"tree_meadow_{tree_counter}", "type": "tree", "x": round(wx, 2), "y": round(wy, 2), "radius": round(tr + 0.25, 2)}
            )
            placed_trees.append(pt)
            tree_counter += 1
            meadow_tree_count += 1

    # -----------------------------------------------------------------------
    # Clustered Litter Spawning (50-60 Items, Strictly In-Park Walkable Ground)
    # Excludes: outside park, lake (+2.5m), streams, fenced playgrounds, dense woodland interiors
    # -----------------------------------------------------------------------
    litter_rng = random.Random(seed + 101)
    meadow_seed_pts = [
        (m_cx, m_cy),
        (cafe_xy[0] + 20.0, cafe_xy[1] + 45.0),
        (m_cx + 45.0, m_cy + 20.0),
        (pier_xy[0] + 25.0, pier_xy[1] + 35.0),
    ]
    nx_r, ny_r, res_r, reachable_cells = build_reachable_grid(
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        park_lookup=park_lookup,
        obstacles=obstacles_data,
        terrain=terrain,
        resolution=2.0,
        robot_radius=0.65,
        lake_buffer=2.2,
        max_walkable_slope_deg=22.0,
        seed_candidates=meadow_seed_pts,
    )

    def is_cell_reachable(x: float, y: float) -> bool:
        ix = int(math.floor((x - xmin) / res_r))
        iy = int(math.floor((y - ymin) / res_r))
        return (ix, iy) in reachable_cells

    # Realistic walkable park litter clusters across the full park (open meadows, cafe lawn,
    # footpaths, lakeside promenades, open lakeside clearings — zero dense woodland interiors!)
    litter_cluster_centers: List[Tuple[float, float, float]] = [
        (cafe_xy[0] + 18.0, cafe_xy[1] + 35.0, 18.0),    # Humphry's Cafe & south picnic lawn
        (cafe_xy[0] + 38.0, cafe_xy[1] + 85.0, 20.0),    # South-central green meadow
        (pier_xy[0] + 24.0, pier_xy[1] + 28.0, 12.0),    # East lakeside promenade near pier
        (pier_xy[0] + 28.0, pier_xy[1] + 105.0, 12.0),   # Mid-east lakeside grassy clearing
        (m_cx - 30.0, m_cy - 45.0, 22.0),                # Playground surround & lower meadow
        (m_cx + 15.0, m_cy, 28.0),                       # Central Highams Park open meadow
        (m_cx + 85.0, m_cy - 15.0, 24.0),                # East meadow footpath & lawn
        (m_cx + 35.0, m_cy + 95.0, 25.0),                # Upper curving meadow footpath
        (m_cx - 25.0, m_cy + 145.0, 22.0),               # North open meadow
        (mx_max - 65.0, m_cy + 15.0, 22.0),              # Far east corner meadow
        (m_cx - 60.0, m_cy + 40.0, 18.0),                # West meadow edge footpath
        (m_cx + 65.0, m_cy + 65.0, 22.0),                # Northeast ridge meadow
    ]

    n_haz = round(num_litter * 0.30)
    n_nonrec = round(num_litter * 0.30)
    n_rec = num_litter - n_haz - n_nonrec
    rec_items = [it for it in LITTER_CATALOG if it["category"] == "RECYCLABLE"]
    haz_items = [it for it in LITTER_CATALOG if it["category"] == "HAZARDOUS"]
    nonrec_items = [it for it in LITTER_CATALOG if it["category"] == "NON_RECYCLABLE"]

    litter_plan: List[Dict[str, Any]] = (
        [haz_items[i % len(haz_items)] for i in range(n_haz)]
        + [nonrec_items[i % len(nonrec_items)] for i in range(n_nonrec)]
        + [rec_items[i % len(rec_items)] for i in range(n_rec)]
    )
    litter_rng.shuffle(litter_plan)

    def is_valid_litter_spot(pt: Point2D, placed: Sequence[Point2D]) -> bool:
        x, y = pt
        # 1. Strictly inside Highams Park boundary (with 3m margin from perimeter fences)
        if not park_lookup.contains(x, y):
            return False
        for ox, oy in ((3.0, 0), (-3.0, 0), (0, 3.0), (0, -3.0)):
            if not park_lookup.contains(x + ox, y + oy):
                return False
        # 2. Strictly outside lake (+ 2.5m safety buffer)
        for lp in lake_outers:
            if point_in_polygon(pt, lp) or point_to_polygon_edge_dist(pt, lp) < 2.5:
                return False
        # 3. Exclude dense woodland interiors (allow only open meadow/clearings or within 3.5m of footpath)
        if is_in_woodland(pt) and not any(point_in_polygon(pt, mp) for mp in park_meadow_polys):
            d_path, _, _ = nearest_point_on_segments(pt, all_path_segs_only)
            if d_path > 3.5:
                return False
        # 4. Keep clear of streams & steep slopes
        for st in obstacles_data["stream_segments"]:
            if point_to_segment_dist(pt, tuple(st["p0"]), tuple(st["p1"])) < st["half_width"] + 2.0:
                return False
        if terrain.get_slope_deg(x, y) > 16.0:
            return False
        # 5. Keep clear of fenced playgrounds, buildings, pier
        for po in obstacles_data["polygons"]:
            poly = po["polygon"]
            if point_in_polygon(pt, poly) or point_to_polygon_edge_dist(pt, poly) < 2.0:
                return False
        # 6. Keep clear of fences, benches, bins, bike racks
        for bo in obstacles_data["boxes"]:
            margin = 2.0 if bo["type"] in ("bin_hub", "fence") else 1.4
            if point_in_obb(pt, bo["x"], bo["y"], bo["half_x"], bo["half_y"], bo["yaw"], margin=margin):
                return False
        # 7. Keep clear of trees & cafe tables
        for co in obstacles_data["circles"]:
            if math.hypot(x - co["x"], y - co["y"]) < co["radius"] + 1.5:
                return False
        # 8. Minimum spacing between litter items
        if any(math.hypot(x - px, y - py) < 2.5 for px, py in placed):
            return False
        # 9. Guaranteed A*-reachable
        if not is_cell_reachable(x, y):
            return False
        return True

    litter_metadata: List[Dict[str, Any]] = []
    placed_litter_xy: List[Point2D] = []
    active_clusters = [c for c in litter_cluster_centers if is_cell_reachable(c[0], c[1])]
    if not active_clusters:
        active_clusters = [(m_cx, m_cy, 35.0)]

    for idx, item in enumerate(litter_plan):
        chosen: Optional[Point2D] = None
        for attempt in range(450):
            cx, cy, sigma = active_clusters[(idx + attempt // 25) % len(active_clusters)]
            cand = (litter_rng.gauss(cx, sigma), litter_rng.gauss(cy, sigma))
            if is_valid_litter_spot(cand, placed_litter_xy):
                chosen = cand
                break
        if chosen is None:
            for _ in range(1500):
                cand = (litter_rng.uniform(mx_min, mx_max), litter_rng.uniform(my_min, my_max))
                if is_valid_litter_spot(cand, placed_litter_xy):
                    chosen = cand
                    break
        if chosen is None:
            raise RuntimeError(f"Could not find valid walkable park spot for litter item {idx}")

        lx, ly = chosen
        placed_litter_xy.append(chosen)
        lz = terrain.get_height(lx, ly) + 0.018
        lyaw = litter_rng.uniform(0.0, 2.0 * math.pi)

        stem = item["stem"]
        litter_id = f"litter_{idx:02d}"
        mocap_name = f"{litter_id}_{stem}"
        l_body = ET.SubElement(
            world,
            "body",
            {"name": mocap_name, "mocap": "true", "pos": f"{lx:.3f} {ly:.3f} {lz:.3f}", "quat": yaw_to_quat(lyaw)},
        )
        add_geom(l_body, name=f"geom_{mocap_name}", type="mesh", mesh=f"mesh_litter_{stem}", material=f"mat_litter_{stem}", contype="0", conaffinity="0")
        litter_metadata.append(
            {"id": litter_id, "mocap_name": mocap_name, "mesh": stem, "category": item["category"], "x": round(lx, 2), "y": round(ly, 2), "z": round(lz, 3)}
        )

    # Write pretty MJCF XML and JSON metadata
    ET.indent(mjcf, space="  ")
    out_path.write_text(ET.tostring(mjcf, encoding="unicode") + "\n", encoding="utf-8")

    litter_json_path = out_dir / "park_litter.json"
    bins_json_path = out_dir / "park_bins.json"
    obstacles_json_path = out_dir / "park_obstacles.json"
    litter_json_path.write_text(json.dumps(litter_metadata, indent=2) + "\n", encoding="utf-8")
    bins_json_path.write_text(json.dumps(bins_metadata, indent=2) + "\n", encoding="utf-8")
    obstacles_json_path.write_text(json.dumps(obstacles_data, indent=2) + "\n", encoding="utf-8")

    cat_counts = {c: sum(1 for it in litter_metadata if it["category"] == c) for c in ("HAZARDOUS", "RECYCLABLE", "NON_RECYCLABLE")}
    print(f"Generated full-scale {out_path} ({xmax - xmin:.0f}m x {ymax - ymin:.0f}m, 1:1 true OSM scale, park-only)")
    print(f"  OSM source: {osm_path}")
    print(f"  Procedural Ground Texture: {ground_tex_path.name} ({tex_size}x{tex_size}, matte, NO raw satellite photo)")
    print(f"  3D Terrain (<hfield> {terrain.nrow}x{terrain.ncol}): source={terrain.source}, z=[{terrain.z_min:.2f}m, {terrain.z_max:.2f}m], z_lake={terrain.z_lake:.2f}m")
    print(f"  Lake: {len(lake_mesh_names)} polygon ({len(lake_circles)} circles), Islands: {len(lake_islands)}, Streams: {len(streams)}")
    print(f"  Footpath segments (park-only): {len(footpath_segments)}, Plazas: {len(plaza_polys)}, Bridges: {len(bridges)}")
    print(f"  Buildings (park-only): {len(cafe_buildings)} cafe, {len(shed_buildings)} sheds, {len(piers)} pier, {len(playgrounds)} playground(s)")
    print(f"  Trees: {tree_counter} total ({tree_counter - meadow_tree_count} woodland/island/OSM + {meadow_tree_count} real meadow trees) | 3D Fence Panels: {fence_counter} | Benches: {len(bench_positions)}")
    print(f"  Waste sorting bins: {len(placed_bin_positions)} across {len(station_specs)} hubs")
    print(f"  Litter items: {len(litter_metadata)} (HAZARDOUS={cat_counts['HAZARDOUS']}, RECYCLABLE={cat_counts['RECYCLABLE']}, NON_RECYCLABLE={cat_counts['NON_RECYCLABLE']})")
    print(f"  Exported: {ground_tex_path.name}, {hfield_npy_path.name}, {hfield_json_path.name}, {litter_json_path.name}, {bins_json_path.name}, {obstacles_json_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full-scale 3D Highams Park MuJoCo scene (OSM + LiDAR DTM, procedural ground map).")
    parser.add_argument("--mapping-dir", type=Path, default=DEFAULT_MAPPING_DIR)
    parser.add_argument("--osm", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("park.xml"))
    parser.add_argument("--litter", type=int, default=DEFAULT_NUM_LITTER)
    parser.add_argument("--tex-size", type=int, default=DEFAULT_TEX_SIZE)
    parser.add_argument("--hfield-res", type=int, default=DEFAULT_HFIELD_MAX_RES)
    args = parser.parse_args()
    build_park(
        mapping_dir=args.mapping_dir,
        osm_override=args.osm,
        out_path=args.out,
        num_litter=args.litter,
        tex_size=args.tex_size,
        hfield_max_res=args.hfield_res,
    )


if __name__ == "__main__":
    main()
