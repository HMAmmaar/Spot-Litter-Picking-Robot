#!/usr/bin/env python3
"""
build_park.py — Parse OpenStreetMap (.osm) data for Highams Park and generate a
clean, Spot-ready MuJoCo MJCF XML environment (park.xml).

Usage:
    python build_park.py
    python build_park.py --osm highams_park.osm --out park.xml --size 90
"""

from __future__ import annotations

import argparse
import json
import math
import random
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

Point2D = Tuple[float, float]
Segment2D = Tuple[Point2D, Point2D]

# Default crop centered on the iconic southern heart of Highams Park:
# Highams Park Boating Lake (with wooded island & pier), Boat Center,
# Humphry's Cafe & seating plaza, playground, woodland, and footpaths.
DEFAULT_CENTER_LAT = 51.60971
DEFAULT_CENTER_LON = 0.01105
DEFAULT_RAW_SPAN_M = 270.0   # 270m x 270m real-world crop
DEFAULT_WORLD_SIZE_M = 90.0  # Scaled cleanly to 90m x 90m for Spot simulation
DEFAULT_NUM_LITTER = 40      # 35-45 litter items across clustered park zones

# Map internal bin style keys to canonical fleet/AI categories
BIN_CATEGORY_MAP: Dict[str, str] = {
    "recycling": "RECYCLABLE",
    "nonrecycling": "NON_RECYCLABLE",
    "hazardous": "HAZARDOUS",
}

# Litter 3D asset catalog — Photorealistic Google Scanned Objects (assets/litter/gso_*.obj + *_tex.png)
# Scales calibrated from actual OBJ bounding boxes so every item is ~16-25cm (Spot-realistic)
LITTER_CATALOG: List[Dict[str, Any]] = [
    # HAZARDOUS (chemical/medicine bottle + discarded e-waste electronic)
    {
        "stem": "gso_medicine_bottle",
        "obj": "assets/litter/gso_medicine_bottle.obj",
        "tex": "assets/litter/gso_medicine_bottle_tex.png",
        "category": "HAZARDOUS",
        "scale": 1.25,  # 7.3x5.7x17.4cm -> ~9.1x7.1x21.8cm
    },
    {
        "stem": "gso_ewaste_mouse",
        "obj": "assets/litter/gso_ewaste_mouse.obj",
        "tex": "assets/litter/gso_ewaste_mouse_tex.png",
        "category": "HAZARDOUS",
        "scale": 1.35,  # 10.1x14.6x3.8cm -> ~13.6x19.7x5.1cm
    },
    # RECYCLABLE (glass bottle, metal coffee tin, glass coffee jar, cardboard package)
    {
        "stem": "gso_glass_bottle",
        "obj": "assets/litter/gso_glass_bottle.obj",
        "tex": "assets/litter/gso_glass_bottle_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.20,  # 6.5x6.2x19.9cm -> ~7.8x7.4x23.9cm
    },
    {
        "stem": "gso_metal_coffee_can",
        "obj": "assets/litter/gso_metal_coffee_can.obj",
        "tex": "assets/litter/gso_metal_coffee_can_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.35,  # 10.3x10.3x14.1cm -> ~13.9x13.9x19.0cm
    },
    {
        "stem": "gso_glass_coffee_jar",
        "obj": "assets/litter/gso_glass_coffee_jar.obj",
        "tex": "assets/litter/gso_glass_coffee_jar_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.20,  # 9.7x7.9x18.6cm -> ~11.6x9.5x22.3cm
    },
    {
        "stem": "gso_cardboard_box",
        "obj": "assets/litter/gso_cardboard_box.obj",
        "tex": "assets/litter/gso_cardboard_box_tex.png",
        "category": "RECYCLABLE",
        "scale": 1.15,  # 21.4x17.5x2.3cm -> ~24.6x20.1x2.6cm
    },
    # NON_RECYCLABLE (disposable cup + candy bar wrapper)
    {
        "stem": "gso_disposable_cup",
        "obj": "assets/litter/gso_disposable_cup.obj",
        "tex": "assets/litter/gso_disposable_cup_tex.png",
        "category": "NON_RECYCLABLE",
        "scale": 1.65,  # 10.0x10.0x7.2cm -> ~16.5x16.5x11.9cm
    },
    {
        "stem": "gso_candy_wrapper",
        "obj": "assets/litter/gso_candy_wrapper.obj",
        "tex": "assets/litter/gso_candy_wrapper_tex.png",
        "category": "NON_RECYCLABLE",
        "scale": 1.35,  # 16.8x4.2x1.9cm -> ~22.7x5.7x2.6cm
    },
]


# ---------------------------------------------------------------------------
# 2D Geometry Utilities (pure Python, no external GIS dependencies)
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
    """Remove duplicate consecutive vertices and closing duplicate."""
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
    """Ray-casting point-in-polygon test."""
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
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def nearest_point_on_segments(
    pt: Point2D, segments: Sequence[Segment2D]
) -> Tuple[float, Point2D, Tuple[float, float]]:
    """Return (distance, closest_point, unit_tangent) across all segments."""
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


def clip_segment_to_box(
    p0: Point2D, p1: Point2D, xmin: float, ymin: float, xmax: float, ymax: float
) -> Optional[Segment2D]:
    """Liang-Barsky line segment clipping to axis-aligned box."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return ((x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy))


def clip_polygon_to_box(
    poly: Sequence[Point2D], xmin: float, ymin: float, xmax: float, ymax: float
) -> List[Point2D]:
    """Sutherland-Hodgman polygon clipping against an axis-aligned rectangle."""
    def clip_edge(pts: List[Point2D], inside_fn, intersect_fn) -> List[Point2D]:
        if not pts:
            return []
        res: List[Point2D] = []
        prev = pts[-1]
        prev_in = inside_fn(prev)
        for curr in pts:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    res.append(intersect_fn(prev, curr))
                res.append(curr)
            elif prev_in:
                res.append(intersect_fn(prev, curr))
            prev = curr
            prev_in = curr_in
        return res

    def ix_x(a: Point2D, b: Point2D, xval: float) -> Point2D:
        dx = b[0] - a[0]
        t = 0.0 if abs(dx) < 1e-12 else (xval - a[0]) / dx
        return (xval, a[1] + t * (b[1] - a[1]))

    def ix_y(a: Point2D, b: Point2D, yval: float) -> Point2D:
        dy = b[1] - a[1]
        t = 0.0 if abs(dy) < 1e-12 else (yval - a[1]) / dy
        return (a[0] + t * (b[0] - a[0]), yval)

    pts = clean_polygon(poly)
    pts = clip_edge(pts, lambda p: p[0] >= xmin, lambda a, b: ix_x(a, b, xmin))
    pts = clip_edge(pts, lambda p: p[0] <= xmax, lambda a, b: ix_x(a, b, xmax))
    pts = clip_edge(pts, lambda p: p[1] >= ymin, lambda a, b: ix_y(a, b, ymin))
    pts = clip_edge(pts, lambda p: p[1] <= ymax, lambda a, b: ix_y(a, b, ymax))
    return clean_polygon(pts)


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
    """Ear-clipping triangulation for a simple 2D polygon. Returns CCW vertices + triangle indices."""
    pts = clean_polygon(poly)
    if len(pts) < 3:
        return [], []
    if signed_area(pts) < 0:
        pts = list(reversed(pts))

    # Remove strictly collinear vertices
    filtered: List[Point2D] = []
    n = len(pts)
    for i in range(n):
        a = pts[(i - 1) % n]
        b = pts[i]
        c = pts[(i + 1) % n]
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
            ia = indices[(i - 1) % m]
            ib = indices[i]
            ic = indices[(i + 1) % m]
            a, b, c = pts[ia], pts[ib], pts[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-9:
                continue
            contains_other = False
            for j in range(m):
                ij = indices[j]
                if ij in (ia, ib, ic):
                    continue
                if _point_in_triangle(pts[ij], a, b, c):
                    contains_other = True
                    break
            if not contains_other:
                triangles.append((ia, ib, ic))
                indices.pop(i)
                ear_found = True
                break
        if not ear_found:
            # Fallback for near-degenerate vertex: clip most convex remaining vertex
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
    """Build inline MJCF vertex and face strings for a closed 3D extruded polygon prism."""
    pts, tris = triangulate_polygon(poly)
    if len(pts) < 3 or not tris:
        return None
    n = len(pts)
    verts: List[str] = []
    # Bottom ring: 0..n-1, Top ring: n..2n-1
    for x, y in pts:
        verts.append(f"{x:.4f} {y:.4f} {z_bottom:.4f}")
    for x, y in pts:
        verts.append(f"{x:.4f} {y:.4f} {z_top:.4f}")

    faces: List[str] = []
    # Top faces (+Z normal, CCW)
    for a, b, c in tris:
        faces.append(f"{n + a} {n + b} {n + c}")
    # Bottom faces (-Z normal, CW viewed from +Z)
    for a, b, c in tris:
        faces.append(f"{a} {c} {b}")
    # Perimeter walls (outward normals)
    for i in range(n):
        j = (i + 1) % n
        faces.append(f"{i} {j} {n + j}")
        faces.append(f"{i} {n + j} {n + i}")

    return "  ".join(verts), "  ".join(faces)


def polygon_obb(poly: Sequence[Point2D]) -> Tuple[float, float, float, float, float]:
    """
    Compute an oriented bounding box (cx, cy, width, depth, yaw_rad) for a 2D polygon
    by testing alignment along every polygon edge and selecting minimum area.
    """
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
        area = w * h
        if area < best_area:
            best_area = area
            rcx, rcy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
            c2, s2 = math.cos(ang), math.sin(ang)
            cx = rcx * c2 - rcy * s2
            cy = rcx * s2 + rcy * c2
            best = (cx, cy, w, h, ang)
    return best


def lookat_xyaxes(pos: Tuple[float, float, float], target: Tuple[float, float, float]) -> str:
    """Compute MuJoCo camera xyaxes string pointing from pos toward target (Z-up)."""
    fx = target[0] - pos[0]
    fy = target[1] - pos[1]
    fz = target[2] - pos[2]
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    fx, fy, fz = fx / fn, fy / fn, fz / fn

    # Right = forward x world_up(0, 0, 1)
    rx, ry, rz = fy, -fx, 0.0
    rn = math.hypot(rx, ry)
    if rn < 1e-6:
        rx, ry, rz = 1.0, 0.0, 0.0
    else:
        rx, ry, rz = rx / rn, ry / rn, 0.0

    # Camera Up = right x forward
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / un, uy / un, uz / un

    return f"{rx:.5f} {ry:.5f} {rz:.5f} {ux:.5f} {uy:.5f} {uz:.5f}"


def yaw_to_quat(yaw: float) -> str:
    """Convert Z-axis yaw (radians) to MuJoCo quaternion 'w x y z'."""
    return f"{math.cos(0.5 * yaw):.5f} 0 0 {math.sin(0.5 * yaw):.5f}"


def point_to_polygon_edge_dist(pt: Point2D, poly: Sequence[Point2D]) -> float:
    """Minimum Euclidean distance from pt to any edge of closed polygon poly."""
    n = len(poly)
    if n < 2:
        return float("inf")
    best = float("inf")
    for i in range(n):
        d = point_to_segment_dist(pt, poly[i], poly[(i + 1) % n])
        if d < best:
            best = d
    return best


def obb_corners(cx: float, cy: float, width: float, depth: float, yaw: float) -> List[Point2D]:
    """Return the 4 CCW world-space corner points of an oriented bounding box."""
    hx, hy = width * 0.5, depth * 0.5
    c, s = math.cos(yaw), math.sin(yaw)
    local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    return [(cx + lx * c - ly * s, cy + lx * s + ly * c) for lx, ly in local]


def point_in_obb(
    pt: Point2D, cx: float, cy: float, half_x: float, half_y: float, yaw: float, margin: float = 0.0
) -> bool:
    """Check if pt lies inside an oriented bounding box expanded by margin."""
    dx = pt[0] - cx
    dy = pt[1] - cy
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= (half_x + margin) and abs(ly) <= (half_y + margin)


def build_reachable_grid(
    half: float,
    obstacles: Dict[str, Any],
    resolution: float = 1.0,
    robot_radius: float = 0.55,
    lake_buffer: float = 1.5,
    start_xy: Point2D = (0.0, 0.0),
) -> Tuple[int, float, Set[Tuple[int, int]]]:
    """
    Flood-fill (BFS) from start_xy over a 2D navigation grid built directly from
    obstacles so we can guarantee 100% of spawned litter is A*-reachable by Spot.
    """
    n_cells = int(round((2.0 * half) / resolution))

    def cell_to_xy(ix: int, iy: int) -> Point2D:
        return (-half + (ix + 0.5) * resolution, -half + (iy + 0.5) * resolution)

    def xy_to_cell(x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x + half) / resolution))
        iy = int(math.floor((y + half) / resolution))
        return max(0, min(n_cells - 1, ix)), max(0, min(n_cells - 1, iy))

    lake_polys = [lp["polygon"] for lp in obstacles["lake_polygons"]]
    stream_segs = obstacles["stream_segments"]
    poly_obs = [p["polygon"] for p in obstacles["polygons"]]
    box_obs = obstacles["boxes"]
    circle_obs = obstacles["circles"]

    blocked: Set[Tuple[int, int]] = set()
    border_margin = robot_radius + 0.4
    for ix in range(n_cells):
        for iy in range(n_cells):
            pt = cell_to_xy(ix, iy)
            x, y = pt
            if abs(x) > half - border_margin or abs(y) > half - border_margin:
                blocked.add((ix, iy))
                continue
            hit = False
            for lp in lake_polys:
                if point_in_polygon(pt, lp) or point_to_polygon_edge_dist(pt, lp) < lake_buffer:
                    hit = True
                    break
            if hit:
                blocked.add((ix, iy))
                continue
            for st in stream_segs:
                if point_to_segment_dist(pt, tuple(st["p0"]), tuple(st["p1"])) < st["half_width"] + robot_radius:
                    hit = True
                    break
            if hit:
                blocked.add((ix, iy))
                continue
            for po in poly_obs:
                if point_in_polygon(pt, po) or point_to_polygon_edge_dist(pt, po) < robot_radius:
                    hit = True
                    break
            if hit:
                blocked.add((ix, iy))
                continue
            for bo in box_obs:
                if point_in_obb(pt, bo["x"], bo["y"], bo["half_x"], bo["half_y"], bo["yaw"], margin=robot_radius):
                    hit = True
                    break
            if hit:
                blocked.add((ix, iy))
                continue
            for co in circle_obs:
                if math.hypot(x - co["x"], y - co["y"]) < co["radius"] + robot_radius:
                    hit = True
                    break
            if hit:
                blocked.add((ix, iy))

    start_cell = xy_to_cell(start_xy[0], start_xy[1])
    reachable: Set[Tuple[int, int]] = set()
    if start_cell in blocked:
        return n_cells, resolution, reachable

    q: deque[Tuple[int, int]] = deque([start_cell])
    reachable.add(start_cell)
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    while q:
        cx, cy = q.popleft()
        for dx, dy in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < n_cells and 0 <= ny < n_cells:
                nxt = (nx, ny)
                if nxt not in reachable and nxt not in blocked:
                    # Prevent diagonal corner-cutting across blocked cells
                    if dx != 0 and dy != 0 and ((cx + dx, cy) in blocked or (cx, cy + dy) in blocked):
                        continue
                    reachable.add(nxt)
                    q.append(nxt)

    return n_cells, resolution, reachable


# ---------------------------------------------------------------------------
# OSM Parsing & Way Stitching
# ---------------------------------------------------------------------------

def stitch_way_chains(way_node_lists: List[List[str]]) -> List[List[str]]:
    """Stitch open OSM multipolygon member ways into closed rings."""
    chains = [list(w) for w in way_node_lists if len(w) >= 2]
    rings: List[List[str]] = []

    while chains:
        curr = chains.pop(0)
        changed = True
        while changed and curr[0] != curr[-1]:
            changed = False
            for idx, cand in enumerate(chains):
                if curr[-1] == cand[0]:
                    curr.extend(cand[1:])
                    chains.pop(idx)
                    changed = True
                    break
                if curr[-1] == cand[-1]:
                    curr.extend(reversed(cand[:-1]))
                    chains.pop(idx)
                    changed = True
                    break
                if curr[0] == cand[-1]:
                    curr = cand[:-1] + curr
                    chains.pop(idx)
                    changed = True
                    break
                if curr[0] == cand[0]:
                    curr = list(reversed(cand[1:])) + curr
                    chains.pop(idx)
                    changed = True
                    break
        rings.append(curr)
    return rings


def parse_osm(osm_path: Path, lat0: float, lon0: float, scale: float):
    """Parse OSM XML and project all nodes into local scaled (x, y) meters."""
    tree = ET.parse(osm_path)
    root = tree.getroot()

    cos_lat0 = math.cos(math.radians(lat0))
    m_per_deg_lon = 111320.0 * cos_lat0
    m_per_deg_lat = 110540.0

    nodes_xy: Dict[str, Point2D] = {}
    node_tags: Dict[str, Dict[str, str]] = {}
    for n in root.findall("node"):
        nid = n.attrib["id"]
        lat = float(n.attrib["lat"])
        lon = float(n.attrib["lon"])
        x = (lon - lon0) * m_per_deg_lon * scale
        y = (lat - lat0) * m_per_deg_lat * scale
        nodes_xy[nid] = (x, y)
        tags = {t.attrib["k"]: t.attrib["v"] for t in n.findall("tag")}
        if tags:
            node_tags[nid] = tags

    ways: Dict[str, Tuple[List[str], Dict[str, str]]] = {}
    for w in root.findall("way"):
        wid = w.attrib["id"]
        nds = [nd.attrib["ref"] for nd in w.findall("nd")]
        tags = {t.attrib["k"]: t.attrib["v"] for t in w.findall("tag")}
        ways[wid] = (nds, tags)

    relations: Dict[str, Tuple[List[Tuple[str, str, str]], Dict[str, str]]] = {}
    for r in root.findall("relation"):
        rid = r.attrib["id"]
        members = [
            (m.attrib["type"], m.attrib["ref"], m.attrib.get("role", ""))
            for m in r.findall("member")
        ]
        tags = {t.attrib["k"]: t.attrib["v"] for t in r.findall("tag")}
        relations[rid] = (members, tags)

    return nodes_xy, node_tags, ways, relations


# ---------------------------------------------------------------------------
# MJCF Building Helpers
# ---------------------------------------------------------------------------

def add_geom(parent: ET.Element, **attrs) -> ET.Element:
    str_attrs = {k: str(v) for k, v in attrs.items() if v is not None}
    return ET.SubElement(parent, "geom", str_attrs)


def add_bench(parent: ET.Element, name: str, x: float, y: float, yaw: float) -> None:
    """Create a realistic wooden park bench with cast-iron supports and backrest."""
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} 0", "quat": yaw_to_quat(yaw)})
    # Seat slats (width 1.65m along local X, depth 0.46m along local Y, height 0.45m)
    add_geom(body, name=f"{name}_seat", type="box", pos="0 0 0.44", size="0.82 0.23 0.032", material="mat_bench_wood")
    # Angled backrest (along local -Y side, facing +Y)
    add_geom(
        body,
        name=f"{name}_back",
        type="box",
        pos="0 -0.22 0.72",
        size="0.82 0.028 0.16",
        euler="-0.16 0 0",
        material="mat_bench_wood",
    )
    # Cast-iron side legs & armrests
    for side, lx in (("l", -0.68), ("r", 0.68)):
        add_geom(body, name=f"{name}_leg_{side}_f", type="box", pos=f"{lx:.3f} 0.16 0.21", size="0.03 0.03 0.21", material="mat_bench_iron")
        add_geom(body, name=f"{name}_leg_{side}_b", type="box", pos=f"{lx:.3f} -0.18 0.36", size="0.03 0.03 0.36", material="mat_bench_iron")
        add_geom(body, name=f"{name}_arm_{side}", type="box", pos=f"{lx:.3f} -0.01 0.56", size="0.032 0.22 0.02", material="mat_bench_iron")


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
    """Create a natural deciduous park tree (collidable trunk + multi-sphere leafy canopy)."""
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} {z_base:.3f}"})
    trunk_h = height * 0.46
    # Collidable trunk
    add_geom(
        body,
        name=f"{name}_trunk",
        type="cylinder",
        pos=f"0 0 {trunk_h * 0.5:.3f}",
        size=f"{trunk_r:.3f} {trunk_h * 0.5:.3f}",
        material="mat_wood_trunk",
    )
    # Visual multi-lobe foliage crown (non-colliding for clean robot simulation)
    crown_z = trunk_h + canopy_r * 0.55
    add_geom(
        body,
        name=f"{name}_crown_main",
        type="ellipsoid",
        pos=f"0 0 {crown_z:.3f}",
        size=f"{canopy_r:.3f} {canopy_r * rng.uniform(0.9, 1.1):.3f} {canopy_r * rng.uniform(0.85, 1.08):.3f}",
        material=foliage_mat,
        contype="0",
        conaffinity="0",
    )
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0) + rng.uniform(-0.4, 0.4)
        off = canopy_r * rng.uniform(0.35, 0.55)
        ox = off * math.cos(ang)
        oy = off * math.sin(ang)
        oz = crown_z + canopy_r * rng.uniform(-0.22, 0.28)
        sub_r = canopy_r * rng.uniform(0.55, 0.72)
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
    parent: ET.Element,
    name: str,
    category: str,
    x: float,
    y: float,
    yaw: float,
) -> None:
    """
    Create a colour-coded park waste sorting bin.
    Categories:
      - 'recycling'    : Blue body + light-blue hood + circular/wide recycling slot
      - 'nonrecycling' : Dark charcoal/black body + slate hood + general waste chute
      - 'hazardous'    : Safety red body + high-vis yellow hazard band/lid + battery slot
    Front of the bin faces local +Y.
    """
    body = ET.SubElement(
        parent,
        "body",
        {"name": name, "pos": f"{x:.3f} {y:.3f} 0.018", "quat": yaw_to_quat(yaw)},
    )

    if category == "recycling":
        mat_body = "mat_bin_recycling"
        mat_lid = "mat_bin_recycling_lid"
        mat_accent = "mat_bin_recycling_lid"
        slot_rgba = "0.05 0.14 0.25 1"
    elif category == "nonrecycling":
        mat_body = "mat_bin_nonrecycling"
        mat_lid = "mat_bin_nonrecycling_lid"
        mat_accent = "mat_bin_nonrecycling_lid"
        slot_rgba = "0.05 0.05 0.06 1"
    else:  # hazardous (batteries / e-waste)
        mat_body = "mat_bin_hazardous"
        mat_lid = "mat_bin_hazardous_accent"
        mat_accent = "mat_bin_hazardous_accent"
        slot_rgba = "0.08 0.04 0.04 1"

    # Heavy base plinth
    add_geom(body, name=f"{name}_base", type="box", pos="0 0 0.04", size="0.27 0.25 0.04", material="mat_bench_iron")
    # Main bin body (0.50m W x 0.46m D x 0.74m H)
    add_geom(body, name=f"{name}_body", type="box", pos="0 0 0.45", size="0.25 0.23 0.37", material=mat_body)
    # Colour-coded front identification band / hazard stripe
    add_geom(body, name=f"{name}_stripe", type="box", pos="0 0.233 0.56", size="0.22 0.008 0.09", material=mat_accent, contype="0", conaffinity="0")
    if category == "hazardous":
        # Extra top yellow warning collar around all sides for instant visibility
        add_geom(body, name=f"{name}_collar", type="box", pos="0 0 0.80", size="0.262 0.242 0.045", material="mat_bin_hazardous_accent", contype="0", conaffinity="0")
        # Battery icon bar on front
        add_geom(body, name=f"{name}_batt_body", type="box", pos="0 0.243 0.555", size="0.055 0.005 0.07", material="mat_bin_nonrecycling", contype="0", conaffinity="0")
        add_geom(body, name=f"{name}_batt_cap", type="box", pos="0 0.243 0.635", size="0.025 0.005 0.012", material="mat_bin_nonrecycling", contype="0", conaffinity="0")
    elif category == "recycling":
        # White/bright recycling emblem accent on front
        add_geom(body, name=f"{name}_emblem", type="cylinder", pos="0 0.242 0.56", size="0.065 0.005", euler="1.5708 0 0", rgba="0.92 0.96 1.0 1", contype="0", conaffinity="0")
    else:
        # Subtle silver/grey general-waste emblem bar on front
        add_geom(body, name=f"{name}_emblem", type="box", pos="0 0.242 0.56", size="0.11 0.005 0.035", rgba="0.72 0.74 0.76 1", contype="0", conaffinity="0")

    # Hooded top / canopy
    add_geom(body, name=f"{name}_hood_back", type="box", pos="0 -0.03 0.94", size="0.26 0.22 0.12", material=mat_lid)
    add_geom(body, name=f"{name}_roof", type="box", pos="0 0.02 1.06", size="0.275 0.27 0.025", euler="0.08 0 0", material=mat_lid)
    # Dark recessed drop-in chute opening on front (+Y)
    add_geom(body, name=f"{name}_slot", type="box", pos="0 0.195 0.91", size="0.17 0.04 0.07", rgba=slot_rgba, contype="0", conaffinity="0")
    # Interaction / drop target site in front of chute (useful for Spot manipulation/navigation)
    ET.SubElement(
        body,
        "site",
        {
            "name": f"{name}_drop_site",
            "pos": "0 0.30 0.91",
            "size": "0.04",
            "rgba": "1 1 1 0.0",
        },
    )


def add_bike_rack(parent: ET.Element, name: str, x: float, y: float, yaw: float, stands: int = 3) -> None:
    """Create metallic Sheffield-style U bicycle parking stands."""
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} 0", "quat": yaw_to_quat(yaw)})
    spacing = 0.65
    start_x = -0.5 * (stands - 1) * spacing
    for i in range(stands):
        sx = start_x + i * spacing
        add_geom(body, name=f"{name}_{i}_p1", type="cylinder", pos=f"{sx:.3f} -0.32 0.38", size="0.025 0.38", material="mat_metal")
        add_geom(body, name=f"{name}_{i}_p2", type="cylinder", pos=f"{sx:.3f} 0.32 0.38", size="0.025 0.38", material="mat_metal")
        add_geom(body, name=f"{name}_{i}_top", type="capsule", fromto=f"{sx:.3f} -0.32 0.76 {sx:.3f} 0.32 0.76", size="0.026", material="mat_metal")


def add_cafe_building(
    parent: ET.Element,
    name: str,
    poly: Sequence[Point2D],
    face_target: Optional[Point2D] = None,
) -> None:
    """Build Humphry's Cafe (The Highams Park Keepers Lodge) oriented to its OSM footprint."""
    cx, cy, w, d, yaw = polygon_obb(poly)
    w = max(w, 4.0)
    d = max(d, 4.4)
    # Choose which of the 4 cardinal OBB directions faces the pedestrian plaza (front = +Y)
    if face_target is not None:
        tx, ty = face_target[0] - cx, face_target[1] - cy
        best_dot = -1e9
        best_rot = 0
        for rot in range(4):
            cand_yaw = yaw + rot * (math.pi * 0.5)
            # Local +Y in world is (-sin(cand_yaw), cos(cand_yaw))
            fy_x, fy_y = -math.sin(cand_yaw), math.cos(cand_yaw)
            dot = tx * fy_x + ty * fy_y
            if dot > best_dot:
                best_dot = dot
                best_rot = rot
        yaw += best_rot * (math.pi * 0.5)
        if best_rot % 2 == 1:
            w, d = d, w

    wall_h = 3.1
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} 0", "quat": yaw_to_quat(yaw)})

    # Main masonry/cream wall volume
    add_geom(body, name=f"{name}_walls", type="box", pos=f"0 0 {wall_h * 0.5:.3f}", size=f"{w * 0.5:.3f} {d * 0.5:.3f} {wall_h * 0.5:.3f}", material="mat_cafe_wall")
    # Dark stone plinth trim
    add_geom(body, name=f"{name}_plinth", type="box", pos="0 0 0.18", size=f"{w * 0.51:.3f} {d * 0.51:.3f} 0.18", material="mat_bench_iron")
    # Overhanging slate pavilion roof
    add_geom(body, name=f"{name}_roof_eave", type="box", pos=f"0 0 {wall_h + 0.12:.3f}", size=f"{w * 0.57:.3f} {d * 0.57:.3f} 0.14", material="mat_cafe_roof")
    add_geom(body, name=f"{name}_roof_cap", type="box", pos=f"0 0 {wall_h + 0.42:.3f}", size=f"{w * 0.44:.3f} {d * 0.44:.3f} 0.22", material="mat_cafe_roof")
    # Storefront windows & door facing the pedestrian plaza (+Y)
    add_geom(body, name=f"{name}_win_f", type="box", pos=f"{-w * 0.16:.3f} {d * 0.502:.3f} 1.65", size=f"{w * 0.24:.3f} 0.02 0.62", material="mat_glass", contype="0", conaffinity="0")
    add_geom(body, name=f"{name}_door_f", type="box", pos=f"{w * 0.25:.3f} {d * 0.502:.3f} 1.15", size="0.48 0.025 1.12", material="mat_bench_wood", contype="0", conaffinity="0")
    add_geom(body, name=f"{name}_win_s1", type="box", pos=f"{-w * 0.502:.3f} 0 1.65", size=f"0.02 {d * 0.30:.3f} 0.58", material="mat_glass", contype="0", conaffinity="0")
    add_geom(body, name=f"{name}_win_s2", type="box", pos=f"{w * 0.502:.3f} 0 1.65", size=f"0.02 {d * 0.30:.3f} 0.58", material="mat_glass", contype="0", conaffinity="0")
    # Cafe awning overhanging the plaza serving front (+Y)
    add_geom(body, name=f"{name}_awning", type="box", pos=f"0 {d * 0.5 + 0.48:.3f} 2.48", size=f"{w * 0.45:.3f} 0.55 0.04", euler="0.22 0 0", material="mat_cafe_awning", contype="0", conaffinity="0")


def add_cafe_table(parent: ET.Element, name: str, x: float, y: float) -> None:
    """Create a small round outdoor cafe patio table with two stools."""
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{x:.3f} {y:.3f} 0.02"})
    add_geom(body, type="cylinder", pos="0 0 0.37", size="0.045 0.37", material="mat_bench_iron")
    add_geom(body, type="cylinder", pos="0 0 0.02", size="0.24 0.02", material="mat_bench_iron")
    add_geom(body, type="cylinder", pos="0 0 0.75", size="0.46 0.028", material="mat_bench_wood")
    for sx in (-0.68, 0.68):
        add_geom(body, type="cylinder", pos=f"{sx:.2f} 0 0.22", size="0.03 0.22", material="mat_bench_iron")
        add_geom(body, type="cylinder", pos=f"{sx:.2f} 0 0.45", size="0.18 0.022", material="mat_bench_wood")


def add_shed_building(parent: ET.Element, name: str, poly: Sequence[Point2D]) -> None:
    """Build a timber boathouse / park shed oriented to its OSM footprint."""
    cx, cy, w, d, yaw = polygon_obb(poly)
    w = max(w, 2.2)
    d = max(d, 2.2)
    wall_h = 2.4
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} 0", "quat": yaw_to_quat(yaw)})
    add_geom(body, name=f"{name}_walls", type="box", pos=f"0 0 {wall_h * 0.5:.3f}", size=f"{w * 0.5:.3f} {d * 0.5:.3f} {wall_h * 0.5:.3f}", material="mat_shed_wall")
    add_geom(body, name=f"{name}_roof_1", type="box", pos=f"0 0 {wall_h + 0.10:.3f}", size=f"{w * 0.54:.3f} {d * 0.54:.3f} 0.10", material="mat_shed_roof")
    add_geom(body, name=f"{name}_roof_2", type="box", pos=f"0 0 {wall_h + 0.28:.3f}", size=f"{w * 0.38:.3f} {d * 0.38:.3f} 0.12", material="mat_shed_roof")


def add_pier(parent: ET.Element, name: str, poly: Sequence[Point2D]) -> None:
    """Build the lakeside wooden pier from its OSM footprint."""
    cx, cy, w, d, yaw = polygon_obb(poly)
    w = max(w, 1.5)
    d = max(d, 2.2)
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} 0", "quat": yaw_to_quat(yaw)})
    # Deck slightly above water
    add_geom(body, name=f"{name}_deck", type="box", pos="0 0 0.16", size=f"{w * 0.5:.3f} {d * 0.5:.3f} 0.05", material="mat_pier_wood")
    # Support pilings & corner bollards
    for ix, sx in enumerate((-w * 0.44, w * 0.44)):
        for iy, sy in enumerate((-d * 0.44, d * 0.44)):
            add_geom(body, name=f"{name}_post_{ix}_{iy}", type="cylinder", pos=f"{sx:.3f} {sy:.3f} 0.28", size="0.06 0.28", material="mat_wood_trunk")


def add_playground_equipment(parent: ET.Element, name: str, poly: Sequence[Point2D]) -> None:
    """Populate OSM playground areas: full deck+swing for main playground, balance beam for linear strips."""
    cx, cy, w, d, yaw = polygon_obb(poly)
    area = abs(signed_area(poly))
    body = ET.SubElement(parent, "body", {"name": name, "pos": f"{cx:.3f} {cy:.3f} 0", "quat": yaw_to_quat(yaw)})

    if area < 20.0:
        # Linear playground trim-trail / balance beam fitting cleanly inside narrow OSM strips
        beam_len = max(1.8, min(max(w, d) * 0.72, 4.2))
        if d > w:
            body.attrib["quat"] = yaw_to_quat(yaw + math.pi * 0.5)
        add_geom(body, name=f"{name}_beam", type="capsule", fromto=f"{-beam_len * 0.5:.3f} 0 0.34 {beam_len * 0.5:.3f} 0 0.34", size="0.09", material="mat_bench_wood")
        for sx in (-beam_len * 0.42, 0.0, beam_len * 0.42):
            add_geom(body, type="cylinder", pos=f"{sx:.3f} 0 0.17", size="0.06 0.17", material="mat_wood_trunk")
        return

    # Low timber climbing platform + slide
    px, py = -w * 0.18, d * 0.12
    for dx in (-0.65, 0.65):
        for dy in (-0.65, 0.65):
            add_geom(body, type="cylinder", pos=f"{px + dx:.3f} {py + dy:.3f} 0.95", size="0.055 0.95", material="mat_bench_wood")
    add_geom(body, name=f"{name}_deck", type="box", pos=f"{px:.3f} {py:.3f} 1.15", size="0.72 0.72 0.05", material="mat_pier_wood")
    add_geom(body, name=f"{name}_roof", type="box", pos=f"{px:.3f} {py:.3f} 2.05", size="0.82 0.82 0.08", material="mat_cafe_awning")
    # Slide chute
    add_geom(body, name=f"{name}_slide", type="box", pos=f"{px + 1.35:.3f} {py:.3f} 0.60", size="0.88 0.28 0.04", euler="0 0.56 0", material="mat_bin_recycling")

    # Swing set A-frame
    sx, sy = w * 0.18, -d * 0.12
    add_geom(body, name=f"{name}_swing_bar", type="capsule", fromto=f"{sx - 1.3:.3f} {sy:.3f} 2.2 {sx + 1.3:.3f} {sy:.3f} 2.2", size="0.045", material="mat_metal")
    for side in (-1.3, 1.3):
        add_geom(body, type="capsule", fromto=f"{sx + side:.3f} {sy:.3f} 2.2 {sx + side:.3f} {sy - 0.85:.3f} 0.0", size="0.04", material="mat_metal")
        add_geom(body, type="capsule", fromto=f"{sx + side:.3f} {sy:.3f} 2.2 {sx + side:.3f} {sy + 0.85:.3f} 0.0", size="0.04", material="mat_metal")
    for seat_x in (-0.55, 0.55):
        add_geom(body, type="box", pos=f"{sx + seat_x:.3f} {sy:.3f} 0.55", size="0.22 0.10 0.025", material="mat_bin_hazardous", contype="0", conaffinity="0")
        add_geom(body, type="capsule", fromto=f"{sx + seat_x - 0.18:.3f} {sy:.3f} 0.58 {sx + seat_x - 0.18:.3f} {sy:.3f} 2.18", size="0.012", material="mat_metal", contype="0", conaffinity="0")
        add_geom(body, type="capsule", fromto=f"{sx + seat_x + 0.18:.3f} {sy:.3f} 0.58 {sx + seat_x + 0.18:.3f} {sy:.3f} 2.18", size="0.012", material="mat_metal", contype="0", conaffinity="0")


# ---------------------------------------------------------------------------
# Main Builder
# ---------------------------------------------------------------------------

def build_park(
    osm_path: Path,
    out_path: Path,
    world_size_m: float = DEFAULT_WORLD_SIZE_M,
    raw_span_m: float = DEFAULT_RAW_SPAN_M,
    center_lat: float = DEFAULT_CENTER_LAT,
    center_lon: float = DEFAULT_CENTER_LON,
    num_litter: int = DEFAULT_NUM_LITTER,
    seed: int = 42,
) -> None:
    scale = world_size_m / raw_span_m
    half = world_size_m * 0.5
    rng = random.Random(seed)

    nodes_xy, node_tags, ways, relations = parse_osm(osm_path, center_lat, center_lon, scale)

    # 1. Extract Highams Park Boating Lake (multipolygon natural=water / water=lake) & island
    lake_outers: List[List[Point2D]] = []
    lake_islands: List[List[Point2D]] = []
    for rid, (members, tags) in relations.items():
        if tags.get("natural") == "water" or tags.get("water") in ("lake", "pond"):
            outer_ways = [ways[mid][0] for mtype, mid, role in members if mtype == "way" and role == "outer" and mid in ways]
            inner_ways = [ways[mid][0] for mtype, mid, role in members if mtype == "way" and role == "inner" and mid in ways]
            for ring in stitch_way_chains(outer_ways):
                pts = [nodes_xy[nid] for nid in ring if nid in nodes_xy]
                clipped = clip_polygon_to_box(pts, -half, -half, half, half)
                if len(clipped) >= 3 and abs(signed_area(clipped)) > 1.0:
                    lake_outers.append(clipped)
            for ring in stitch_way_chains(inner_ways):
                pts = [nodes_xy[nid] for nid in ring if nid in nodes_xy]
                clipped = clip_polygon_to_box(pts, -half, -half, half, half)
                if len(clipped) >= 3 and abs(signed_area(clipped)) > 0.2:
                    lake_islands.append(clipped)

    # Also catch any standalone closed water ways inside the crop
    for wid, (nds, tags) in ways.items():
        if (tags.get("natural") == "water" or tags.get("water") in ("lake", "pond")) and len(nds) >= 4 and nds[0] == nds[-1]:
            pts = [nodes_xy[nid] for nid in nds if nid in nodes_xy]
            clipped = clip_polygon_to_box(pts, -half, -half, half, half)
            if len(clipped) >= 3 and abs(signed_area(clipped)) > 1.0:
                lake_outers.append(clipped)

    # 2. Extract park boundary polygon (leisure=park) for filtering park buildings vs external houses
    park_polys: List[List[Point2D]] = []
    for wid, (nds, tags) in ways.items():
        if tags.get("leisure") == "park" and len(nds) >= 4:
            pts = [nodes_xy[nid] for nid in nds if nid in nodes_xy]
            park_polys.append(pts)

    # 3. Extract woodland regions (multipolygons + closed ways with natural=wood / landuse=forest)
    # Each entry is (outer_poly, list_of_inner_hole_polys)
    woodland_regions: List[Tuple[List[Point2D], List[List[Point2D]]]] = []
    for rid, (members, tags) in relations.items():
        if tags.get("natural") == "wood" or tags.get("landuse") == "forest":
            outer_ways = [ways[mid][0] for mtype, mid, role in members if mtype == "way" and role == "outer" and mid in ways]
            inner_ways = [ways[mid][0] for mtype, mid, role in members if mtype == "way" and role == "inner" and mid in ways]
            inners = []
            for ring in stitch_way_chains(inner_ways):
                pts = [nodes_xy[nid] for nid in ring if nid in nodes_xy]
                if len(pts) >= 3:
                    inners.append(pts)
            for ring in stitch_way_chains(outer_ways):
                pts = [nodes_xy[nid] for nid in ring if nid in nodes_xy]
                clipped = clip_polygon_to_box(pts, -half, -half, half, half)
                if len(clipped) >= 3 and abs(signed_area(clipped)) > 2.0:
                    woodland_regions.append((clipped, inners))

    for wid, (nds, tags) in ways.items():
        if (tags.get("natural") == "wood" or tags.get("landuse") == "forest") and len(nds) >= 4:
            pts = [nodes_xy[nid] for nid in nds if nid in nodes_xy]
            clipped = clip_polygon_to_box(pts, -half, -half, half, half)
            if len(clipped) >= 3 and abs(signed_area(clipped)) > 1.0:
                woodland_regions.append((clipped, []))

    # 4. Extract footpaths, plazas, bridges, streams, playgrounds, pier, buildings, fences
    footpath_segments: List[Tuple[str, Segment2D, str, float]] = []  # (wid, seg, surface_mat, width)
    all_path_segs_only: List[Segment2D] = []
    plaza_polys: List[Tuple[str, List[Point2D]]] = []
    bridges: List[Tuple[str, Segment2D]] = []
    streams: List[Segment2D] = []
    playgrounds: List[Tuple[str, List[Point2D]]] = []
    piers: List[Tuple[str, List[Point2D]]] = []
    fences: List[Segment2D] = []
    cafe_buildings: List[Tuple[str, List[Point2D]]] = []
    shed_buildings: List[Tuple[str, List[Point2D]]] = []

    for wid, (nds, tags) in ways.items():
        pts = [nodes_xy[nid] for nid in nds if nid in nodes_xy]
        if len(pts) < 2:
            continue

        hw = tags.get("highway", "")
        surface = tags.get("surface", "")

        # Pedestrian area / cafe plaza
        if hw == "pedestrian" and tags.get("area") == "yes" and len(pts) >= 3:
            clipped = clip_polygon_to_box(pts, -half, -half, half, half)
            if len(clipped) >= 3 and abs(signed_area(clipped)) > 0.5:
                plaza_polys.append((wid, clipped))
            continue

        # Footpaths / trails / bridges
        if hw in ("footway", "path", "bridleway", "cycleway", "pedestrian", "steps"):
            if tags.get("footway") == "crossing":
                continue
            is_bridge = tags.get("bridge") == "yes"
            if surface in ("dirt", "unpaved"):
                mat = "mat_dirt"
                width = 1.45
            elif surface in ("gravel", "compacted"):
                mat = "mat_gravel"
                width = 1.80
            else:
                mat = "mat_asphalt"
                width = 2.05
            for i in range(len(pts) - 1):
                seg = clip_segment_to_box(pts[i], pts[i + 1], -half, -half, half, half)
                if seg is None:
                    continue
                if math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]) < 0.15:
                    continue
                if is_bridge:
                    bridges.append((wid, seg))
                else:
                    footpath_segments.append((wid, seg, mat, width))
                all_path_segs_only.append(seg)
            continue

        # Streams (River Ching) outside the lake
        if tags.get("waterway") == "stream" and tags.get("tunnel") != "culvert":
            for i in range(len(pts) - 1):
                seg = clip_segment_to_box(pts[i], pts[i + 1], -half, -half, half, half)
                if seg is not None:
                    mid = (0.5 * (seg[0][0] + seg[1][0]), 0.5 * (seg[0][1] + seg[1][1]))
                    if not any(point_in_polygon(mid, lp) for lp in lake_outers):
                        streams.append(seg)
            continue

        # Pier
        if tags.get("man_made") == "pier" and len(pts) >= 3:
            clipped = clip_polygon_to_box(pts, -half, -half, half, half)
            if len(clipped) >= 3:
                piers.append((wid, clipped))
            continue

        # Playgrounds
        if tags.get("leisure") == "playground" and len(pts) >= 3:
            clipped = clip_polygon_to_box(pts, -half, -half, half, half)
            if len(clipped) >= 3 and abs(signed_area(clipped)) > 1.0:
                playgrounds.append((wid, clipped))
            continue

        # Fences
        if tags.get("barrier") == "fence":
            for i in range(len(pts) - 1):
                seg = clip_segment_to_box(pts[i], pts[i + 1], -half, -half, half, half)
                if seg is not None:
                    fences.append(seg)
            continue

        # Park Buildings (Cafe, Boat Center, Park Sheds — exclude external residential houses)
        if "building" in tags and len(pts) >= 3:
            clipped = clip_polygon_to_box(pts, -half, -half, half, half)
            if len(clipped) < 3:
                continue
            cx = sum(p[0] for p in clipped) / len(clipped)
            cy = sum(p[1] for p in clipped) / len(clipped)
            if not (-half + 1.0 <= cx <= half - 1.0 and -half + 1.0 <= cy <= half - 1.0):
                continue
            if tags.get("amenity") == "cafe" or "humphry" in tags.get("name", "").lower():
                cafe_buildings.append((wid, clipped))
            elif tags.get("building") == "shed" or "boat" in tags.get("name", "").lower():
                shed_buildings.append((wid, clipped))
            elif any(point_in_polygon((cx, cy), pp) for pp in park_polys):
                shed_buildings.append((wid, clipped))

    # 5. Extract OSM tagged point features inside crop
    osm_benches: List[Tuple[str, Point2D]] = []
    osm_trees: List[Tuple[str, Point2D]] = []
    osm_bike_racks: List[Tuple[str, Point2D]] = []

    for nid, tags in node_tags.items():
        x, y = nodes_xy[nid]
        if not (-half + 1.0 <= x <= half - 1.0 and -half + 1.0 <= y <= half - 1.0):
            continue
        if tags.get("amenity") == "bench":
            osm_benches.append((nid, (x, y)))
        elif tags.get("natural") == "tree":
            osm_trees.append((nid, (x, y)))
        elif tags.get("amenity") == "bicycle_parking":
            osm_bike_racks.append((nid, (x, y)))

    # -----------------------------------------------------------------------
    # Assemble MJCF XML Tree
    # -----------------------------------------------------------------------
    mjcf = ET.Element("mujoco", {"model": "highams_park"})

    ET.SubElement(mjcf, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(mjcf, "option", {"gravity": "0 0 -9.81", "timestep": "0.002"})

    # Visual & default overview viewpoint settings
    visual = ET.SubElement(mjcf, "visual")
    ET.SubElement(
        visual,
        "global",
        {
            "azimuth": "132",
            "elevation": "-30",
            "offwidth": "1920",
            "offheight": "1080",
        },
    )
    ET.SubElement(
        visual,
        "headlight",
        {"ambient": "0.28 0.30 0.30", "diffuse": "0.45 0.45 0.45", "specular": "0.10 0.10 0.10"},
    )
    ET.SubElement(visual, "rgba", {"haze": "0.72 0.84 0.94 1"})
    ET.SubElement(visual, "quality", {"shadowsize": "4096"})
    ET.SubElement(visual, "map", {"znear": "0.05", "zfar": "500", "fogstart": "120", "fogend": "280"})

    ET.SubElement(mjcf, "statistic", {"center": "0 0 1.5", "extent": "58"})

    # Assets: skybox, textures, materials, and inline polygon meshes
    asset = ET.SubElement(mjcf, "asset")

    # Skybox gradient (bright daytime sky)
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.42 0.69 0.95",
            "rgb2": "0.86 0.93 0.99",
            "width": "512",
            "height": "512",
        },
    )

    # Organic park grass lawn texture (rich natural British park turf)
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_grass",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.19 0.36 0.15",
            "rgb2": "0.21 0.39 0.17",
            "mark": "random",
            "markrgb": "0.16 0.31 0.12",
            "random": "0.12",
            "width": "512",
            "height": "512",
        },
    )

    # Subtle asphalt / stone noise texture for footpaths
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "tex_asphalt",
            "type": "2d",
            "builtin": "flat",
            "rgb1": "0.39 0.41 0.43",
            "mark": "random",
            "markrgb": "0.33 0.35 0.37",
            "random": "0.12",
            "width": "256",
            "height": "256",
        },
    )

    # Materials
    materials = [
        ("mat_grass", {"texture": "tex_grass", "texrepeat": "28 28", "texuniform": "true", "specular": "0.04", "shininess": "0.08", "reflectance": "0.0"}),
        ("mat_woodland_floor", {"rgba": "0.17 0.29 0.13 1", "specular": "0.04", "shininess": "0.08"}),
        ("mat_island_grass", {"rgba": "0.21 0.37 0.16 1", "specular": "0.04", "shininess": "0.08"}),
        ("mat_water", {"rgba": "0.10 0.35 0.56 0.96", "specular": "0.75", "shininess": "0.88", "reflectance": "0.20"}),
        ("mat_asphalt", {"texture": "tex_asphalt", "texrepeat": "2 2", "texuniform": "true", "specular": "0.10", "shininess": "0.18"}),
        ("mat_gravel", {"rgba": "0.55 0.51 0.44 1", "specular": "0.06", "shininess": "0.10"}),
        ("mat_dirt", {"rgba": "0.45 0.38 0.29 1", "specular": "0.05", "shininess": "0.10"}),
        ("mat_plaza", {"rgba": "0.54 0.52 0.49 1", "specular": "0.12", "shininess": "0.18"}),
        ("mat_wood_trunk", {"rgba": "0.34 0.23 0.14 1", "specular": "0.08", "shininess": "0.1"}),
        ("mat_foliage_1", {"rgba": "0.13 0.34 0.13 1", "specular": "0.05", "shininess": "0.10"}),
        ("mat_foliage_2", {"rgba": "0.18 0.41 0.16 1", "specular": "0.06", "shininess": "0.12"}),
        ("mat_foliage_3", {"rgba": "0.24 0.46 0.18 1", "specular": "0.06", "shininess": "0.12"}),
        ("mat_bench_wood", {"rgba": "0.48 0.31 0.16 1", "specular": "0.12", "shininess": "0.2"}),
        ("mat_bench_iron", {"rgba": "0.16 0.18 0.20 1", "specular": "0.45", "shininess": "0.5"}),
        ("mat_cafe_wall", {"rgba": "0.80 0.74 0.63 1", "specular": "0.08", "shininess": "0.14"}),
        ("mat_cafe_roof", {"rgba": "0.24 0.27 0.32 1", "specular": "0.20", "shininess": "0.3"}),
        ("mat_cafe_awning", {"rgba": "0.70 0.20 0.17 1", "specular": "0.12", "shininess": "0.18"}),
        ("mat_shed_wall", {"rgba": "0.36 0.26 0.18 1", "specular": "0.08", "shininess": "0.12"}),
        ("mat_shed_roof", {"rgba": "0.22 0.24 0.23 1", "specular": "0.18", "shininess": "0.25"}),
        ("mat_glass", {"rgba": "0.18 0.31 0.41 0.92", "specular": "0.85", "shininess": "0.9", "reflectance": "0.35"}),
        ("mat_pier_wood", {"rgba": "0.52 0.38 0.24 1", "specular": "0.10", "shininess": "0.15"}),
        ("mat_playground", {"rgba": "0.66 0.54 0.37 1", "specular": "0.05", "shininess": "0.1"}),
        ("mat_metal", {"rgba": "0.54 0.57 0.60 1", "specular": "0.65", "shininess": "0.75"}),
        ("mat_bin_pad", {"rgba": "0.46 0.47 0.48 1", "specular": "0.08", "shininess": "0.14"}),
        # Colour-coded waste sorting bin materials
        ("mat_bin_recycling", {"rgba": "0.10 0.44 0.84 1", "specular": "0.30", "shininess": "0.45"}),
        ("mat_bin_recycling_lid", {"rgba": "0.24 0.60 0.94 1", "specular": "0.35", "shininess": "0.50"}),
        ("mat_bin_nonrecycling", {"rgba": "0.18 0.19 0.21 1", "specular": "0.25", "shininess": "0.35"}),
        ("mat_bin_nonrecycling_lid", {"rgba": "0.30 0.32 0.35 1", "specular": "0.30", "shininess": "0.40"}),
        ("mat_bin_hazardous", {"rgba": "0.84 0.15 0.13 1", "specular": "0.35", "shininess": "0.50"}),
        ("mat_bin_hazardous_accent", {"rgba": "0.95 0.78 0.06 1", "specular": "0.35", "shininess": "0.50"}),
    ]
    for mat_name, mat_attrs in materials:
        ET.SubElement(asset, "material", {"name": mat_name, **mat_attrs})

    # Register 3D litter OBJ meshes and matching PNG textures from assets/litter/
    for item in LITTER_CATALOG:
        stem = item["stem"]
        sc = item["scale"]
        ET.SubElement(
            asset,
            "texture",
            {"name": f"tex_litter_{stem}", "type": "2d", "file": item["tex"]},
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": f"mat_litter_{stem}",
                "texture": f"tex_litter_{stem}",
                "specular": "0.25",
                "shininess": "0.35",
            },
        )
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": f"mesh_litter_{stem}",
                "file": item["obj"],
                "scale": f"{sc:.3f} {sc:.3f} {sc:.3f}",
            },
        )

    # Add inline triangulated meshes for lake, islands, plazas, playgrounds, and south woodland pad
    lake_mesh_names: List[str] = []
    for idx, poly in enumerate(lake_outers):
        mdata = make_prism_mesh_data(poly, z_bottom=0.002, z_top=0.015)
        if mdata:
            mname = f"lake_mesh_{idx}"
            ET.SubElement(asset, "mesh", {"name": mname, "vertex": mdata[0], "face": mdata[1]})
            lake_mesh_names.append(mname)

    island_mesh_names: List[str] = []
    for idx, poly in enumerate(lake_islands):
        mdata = make_prism_mesh_data(poly, z_bottom=0.0, z_top=0.22)
        if mdata:
            mname = f"island_mesh_{idx}"
            ET.SubElement(asset, "mesh", {"name": mname, "vertex": mdata[0], "face": mdata[1]})
            island_mesh_names.append(mname)

    plaza_mesh_names: List[str] = []
    for idx, (wid, poly) in enumerate(plaza_polys):
        mdata = make_prism_mesh_data(poly, z_bottom=0.002, z_top=0.020)
        if mdata:
            mname = f"plaza_mesh_{idx}"
            ET.SubElement(asset, "mesh", {"name": mname, "vertex": mdata[0], "face": mdata[1]})
            plaza_mesh_names.append(mname)

    playground_mesh_names: List[str] = []
    for idx, (wid, poly) in enumerate(playgrounds):
        mdata = make_prism_mesh_data(poly, z_bottom=0.002, z_top=0.020)
        if mdata:
            mname = f"playground_mesh_{idx}"
            ET.SubElement(asset, "mesh", {"name": mname, "vertex": mdata[0], "face": mdata[1]})
            playground_mesh_names.append(mname)

    # -----------------------------------------------------------------------
    # Worldbody
    # -----------------------------------------------------------------------
    world = ET.SubElement(mjcf, "worldbody")

    # Directional sunlight + soft sky fill light
    ET.SubElement(
        world,
        "light",
        {
            "name": "sun_main",
            "directional": "true",
            "castshadow": "true",
            "pos": "42 -48 72",
            "dir": "-0.45 0.50 -0.74",
            "diffuse": "0.95 0.92 0.84",
            "specular": "0.35 0.34 0.30",
            "ambient": "0.24 0.26 0.28",
        },
    )
    ET.SubElement(
        world,
        "light",
        {
            "name": "sky_fill",
            "directional": "true",
            "castshadow": "false",
            "pos": "-30 35 60",
            "dir": "0.30 -0.35 -0.89",
            "diffuse": "0.24 0.28 0.35",
            "specular": "0.0 0.0 0.0",
            "ambient": "0.08 0.09 0.11",
        },
    )

    # Default overview camera angled across the park + helpful secondary views
    overview_pos = (45.0, -52.0, 33.0)
    overview_target = (-3.0, -1.0, 0.5)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "overview",
            "mode": "fixed",
            "pos": f"{overview_pos[0]:.2f} {overview_pos[1]:.2f} {overview_pos[2]:.2f}",
            "xyaxes": lookat_xyaxes(overview_pos, overview_target),
            "fovy": "48",
        },
    )
    top_pos = (0.0, -1.0, 106.0)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "top_down",
            "mode": "fixed",
            "pos": f"{top_pos[0]:.2f} {top_pos[1]:.2f} {top_pos[2]:.2f}",
            "xyaxes": "1 0 0 0 1 0",
            "fovy": "50",
        },
    )
    bins_pos = (8.8, -1.5, 3.2)
    bins_target = (2.2, 3.4, 0.8)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "lakeside_bins",
            "mode": "fixed",
            "pos": f"{bins_pos[0]:.2f} {bins_pos[1]:.2f} {bins_pos[2]:.2f}",
            "xyaxes": lookat_xyaxes(bins_pos, bins_target),
            "fovy": "48",
        },
    )
    cafe_cam_pos = (13.5, -14.5, 6.2)
    cafe_cam_target = (24.5, -7.2, 1.3)
    ET.SubElement(
        world,
        "camera",
        {
            "name": "cafe_plaza",
            "mode": "fixed",
            "pos": f"{cafe_cam_pos[0]:.2f} {cafe_cam_pos[1]:.2f} {cafe_cam_pos[2]:.2f}",
            "xyaxes": lookat_xyaxes(cafe_cam_pos, cafe_cam_target),
            "fovy": "48",
        },
    )

    # Flat Z-up grass ground plane (full collision for Boston Dynamics Spot)
    add_geom(
        world,
        name="ground_grass",
        type="plane",
        pos="0 0 0",
        size="120 120 0.1",
        material="mat_grass",
        friction="0.9 0.005 0.0001",
    )

    # Subtle low park boundary kerb framing the 90m x 90m cropped park area
    border_group = ET.SubElement(world, "body", {"name": "park_perimeter"})
    for bname, pos, sz in (
        ("border_n", f"0 {half:.3f} 0.04", f"{half:.3f} 0.12 0.04"),
        ("border_s", f"0 {-half:.3f} 0.04", f"{half:.3f} 0.12 0.04"),
        ("border_e", f"{half:.3f} 0 0.04", f"0.12 {half:.3f} 0.04"),
        ("border_w", f"{-half:.3f} 0 0.04", f"0.12 {half:.3f} 0.04"),
    ):
        add_geom(border_group, name=bname, type="box", pos=pos, size=sz, material="mat_wood_trunk", contype="0", conaffinity="0")

    # Lake water body & raised wooded island
    water_body = ET.SubElement(world, "body", {"name": "highams_park_lake"})
    for mname in lake_mesh_names:
        add_geom(
            water_body,
            name=f"geom_{mname}",
            type="mesh",
            mesh=mname,
            material="mat_water",
            contype="0",
            conaffinity="0",
        )
    for mname in island_mesh_names:
        add_geom(
            water_body,
            name=f"geom_{mname}",
            type="mesh",
            mesh=mname,
            material="mat_island_grass",
        )
    for idx, (a, b) in enumerate(streams):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 0.15:
            continue
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        yaw = math.atan2(dy, dx)
        add_geom(
            water_body,
            name=f"river_ching_{idx}",
            type="box",
            pos=f"{mx:.3f} {my:.3f} 0.008",
            size=f"{length * 0.5:.3f} 0.65 0.006",
            quat=yaw_to_quat(yaw),
            material="mat_water",
            contype="0",
            conaffinity="0",
        )

    # Footpaths, pedestrian plazas, and footbridges
    paths_body = ET.SubElement(world, "body", {"name": "footpaths"})
    for mname in plaza_mesh_names:
        add_geom(
            paths_body,
            name=f"geom_{mname}",
            type="mesh",
            mesh=mname,
            material="mat_plaza",
            contype="0",
            conaffinity="0",
        )

    # Slight Z stagger across ways avoids any OpenGL Z-fighting at footpath intersections
    way_z_map: Dict[str, float] = {}
    z_step_idx = 0
    seen_joints: List[Tuple[float, float, str]] = []
    for idx, (wid, (a, b), mat, width) in enumerate(footpath_segments):
        if wid not in way_z_map:
            way_z_map[wid] = 0.011 + (z_step_idx % 12) * 0.0005
            z_step_idx += 1
        z_top = way_z_map[wid]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        yaw = math.atan2(dy, dx)
        add_geom(
            paths_body,
            name=f"path_{idx}",
            type="box",
            pos=f"{mx:.3f} {my:.3f} {z_top * 0.5:.4f}",
            size=f"{length * 0.5:.3f} {width * 0.5:.3f} {z_top * 0.5:.4f}",
            quat=yaw_to_quat(yaw),
            material=mat,
            contype="0",
            conaffinity="0",
        )
        # Smooth circular vertex caps at path joints (slightly below box top to prevent Z-fighting)
        for pt in (a, b):
            if not any(math.hypot(pt[0] - jx, pt[1] - jy) < 0.25 for jx, jy, _ in seen_joints):
                seen_joints.append((pt[0], pt[1], mat))
                jz = max(0.004, z_top - 0.0006)
                add_geom(
                    paths_body,
                    name=f"path_joint_{len(seen_joints)}",
                    type="cylinder",
                    pos=f"{pt[0]:.3f} {pt[1]:.3f} {jz * 0.5:.4f}",
                    size=f"{width * 0.5:.3f} {jz * 0.5:.4f}",
                    material=mat,
                    contype="0",
                    conaffinity="0",
                )

    # Raised wooden footbridge(s)
    for idx, (wid, (a, b)) in enumerate(bridges):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(math.hypot(dx, dy), 2.4)
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        yaw = math.atan2(dy, dx)
        b_body = ET.SubElement(paths_body, "body", {"name": f"footbridge_{idx}", "pos": f"{mx:.3f} {my:.3f} 0", "quat": yaw_to_quat(yaw)})
        add_geom(b_body, name=f"bridge_deck_{idx}", type="box", pos="0 0 0.14", size=f"{length * 0.5:.3f} 1.05 0.05", material="mat_pier_wood")
        for side_y in (-1.0, 1.0):
            add_geom(b_body, type="box", pos=f"0 {side_y:.2f} 0.78", size=f"{length * 0.5:.3f} 0.04 0.04", material="mat_wood_trunk")
            for px in (-length * 0.45, 0.0, length * 0.45):
                add_geom(b_body, type="cylinder", pos=f"{px:.3f} {side_y:.2f} 0.44", size="0.045 0.44", material="mat_wood_trunk")

    # Collect structured metadata for fleet/AI navigation & planning exports
    obstacles_data: Dict[str, Any] = {
        "world_bounds": {"xmin": -half, "xmax": half, "ymin": -half, "ymax": half},
        "lake_polygons": [
            {
                "id": f"lake_{idx}",
                "type": "water",
                "recommended_buffer_m": 1.5,
                "polygon": [[round(x, 3), round(y, 3)] for x, y in poly],
            }
            for idx, poly in enumerate(lake_outers)
        ],
        "stream_segments": [
            {
                "id": f"river_ching_{idx}",
                "type": "water",
                "p0": [round(a[0], 3), round(a[1], 3)],
                "p1": [round(b[0], 3), round(b[1], 3)],
                "half_width": 0.65,
            }
            for idx, (a, b) in enumerate(streams)
            if math.hypot(b[0] - a[0], b[1] - a[1]) >= 0.15
        ],
        "polygons": [],
        "boxes": [],
        "circles": [],
    }
    bins_metadata: List[Dict[str, Any]] = []

    # Park buildings & features (Humphry's Cafe, Boat Center & sheds, Pier, Playgrounds, Fence, Bike racks)
    buildings_body = ET.SubElement(world, "body", {"name": "park_buildings_and_features"})
    plaza_center: Optional[Point2D] = None
    if plaza_polys:
        p0 = plaza_polys[0][1]
        plaza_center = (sum(p[0] for p in p0) / len(p0), sum(p[1] for p in p0) / len(p0))
        # Outdoor seating patio tables on Humphry's Cafe pedestrian plaza
        t0_x, t0_y = plaza_center[0] - 1.1, plaza_center[1] + 0.5
        t1_x, t1_y = plaza_center[0] + 1.1, plaza_center[1] + 0.9
        add_cafe_table(buildings_body, "cafe_table_0", t0_x, t0_y)
        add_cafe_table(buildings_body, "cafe_table_1", t1_x, t1_y)
        obstacles_data["circles"].append({"id": "cafe_table_0", "type": "cafe_table", "x": round(t0_x, 3), "y": round(t0_y, 3), "radius": 0.95})
        obstacles_data["circles"].append({"id": "cafe_table_1", "type": "cafe_table", "x": round(t1_x, 3), "y": round(t1_y, 3), "radius": 0.95})
    for idx, (wid, poly) in enumerate(cafe_buildings):
        add_cafe_building(buildings_body, f"humphrys_cafe_{idx}", poly, face_target=plaza_center)
        cx, cy, w, d, yaw = polygon_obb(poly)
        corners = obb_corners(cx, cy, max(w, 4.0) + 0.4, max(d, 4.4) + 0.4, yaw)
        obstacles_data["polygons"].append({"id": f"humphrys_cafe_{idx}", "type": "building", "polygon": [[round(x, 3), round(y, 3)] for x, y in corners]})
    for idx, (wid, poly) in enumerate(shed_buildings):
        add_shed_building(buildings_body, f"boathouse_shed_{idx}", poly)
        cx, cy, w, d, yaw = polygon_obb(poly)
        corners = obb_corners(cx, cy, max(w, 2.2) + 0.3, max(d, 2.2) + 0.3, yaw)
        obstacles_data["polygons"].append({"id": f"boathouse_shed_{idx}", "type": "building", "polygon": [[round(x, 3), round(y, 3)] for x, y in corners]})
    for idx, (wid, poly) in enumerate(piers):
        add_pier(buildings_body, f"lakeside_pier_{idx}", poly)
        cx, cy, w, d, yaw = polygon_obb(poly)
        corners = obb_corners(cx, cy, max(w, 1.5), max(d, 2.2), yaw)
        obstacles_data["polygons"].append({"id": f"lakeside_pier_{idx}", "type": "pier", "polygon": [[round(x, 3), round(y, 3)] for x, y in corners]})

    for idx, mname in enumerate(playground_mesh_names):
        add_geom(
            buildings_body,
            name=f"geom_{mname}",
            type="mesh",
            mesh=mname,
            material="mat_playground",
            contype="0",
            conaffinity="0",
        )
        add_playground_equipment(buildings_body, f"playground_equip_{idx}", playgrounds[idx][1])
        obstacles_data["polygons"].append(
            {
                "id": f"playground_{idx}",
                "type": "playground",
                "polygon": [[round(x, 3), round(y, 3)] for x, y in playgrounds[idx][1]],
            }
        )

    # Lakeside fence from OSM barrier=fence
    for idx, (a, b) in enumerate(fences):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 0.3:
            continue
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        yaw = math.atan2(dy, dx)
        f_body = ET.SubElement(buildings_body, "body", {"name": f"fence_{idx}", "pos": f"{mx:.3f} {my:.3f} 0", "quat": yaw_to_quat(yaw)})
        add_geom(f_body, type="box", pos="0 0 0.85", size=f"{length * 0.5:.3f} 0.03 0.04", material="mat_wood_trunk")
        add_geom(f_body, type="box", pos="0 0 0.45", size=f"{length * 0.5:.3f} 0.03 0.04", material="mat_wood_trunk")
        n_posts = max(2, int(length / 2.2) + 1)
        for k in range(n_posts):
            px = -length * 0.5 + (k / (n_posts - 1)) * length
            add_geom(f_body, type="box", pos=f"{px:.3f} 0 0.52", size="0.045 0.045 0.52", material="mat_wood_trunk")
        obstacles_data["boxes"].append(
            {"id": f"fence_{idx}", "type": "fence", "x": round(mx, 3), "y": round(my, 3), "half_x": round(length * 0.5, 3), "half_y": 0.15, "yaw": round(yaw, 4)}
        )

    # OSM bicycle parking stands
    for idx, (nid, (bx, by)) in enumerate(osm_bike_racks):
        _, _, tan = nearest_point_on_segments((bx, by), all_path_segs_only)
        yaw = math.atan2(tan[1], tan[0])
        add_bike_rack(buildings_body, f"bike_rack_{idx}", bx, by, yaw, stands=3)
        obstacles_data["boxes"].append(
            {"id": f"bike_rack_{idx}", "type": "bike_rack", "x": round(bx, 3), "y": round(by, 3), "half_x": 0.85, "half_y": 0.42, "yaw": round(yaw, 4)}
        )

    # -----------------------------------------------------------------------
    # 15 Colour-Coded Waste Sorting Bins (5 three-bin sorting hubs across the park)
    # Categories: recycling (blue), nonrecycling (charcoal), hazardous/batteries (red+yellow)
    # -----------------------------------------------------------------------
    bins_body = ET.SubElement(world, "body", {"name": "waste_sorting_bins"})
    placed_bin_positions: List[Point2D] = []

    # 5 well-distributed hubs alongside footpaths covering every sector of the park:
    #   1. Central Lakeside / Pier Promenade (near origin)
    #   2. Humphry's Cafe & Seating Plaza (southeast)
    #   3. Upper Walkway / Playground Approach (northeast)
    #   4. South Lakeside Promenade / Footbridge Approach (south)
    #   5. West Lakeside Woodland Trail (northwest)
    station_specs = [
        ("station1_lakeside", (3.6, 3.6)),
        ("station2_cafe", (19.6, -5.0)),
        ("station3_playground", (29.5, 25.0)),
        ("station4_south_lake", (-6.5, -31.0)),
        ("station5_west_lake", (-38.0, 18.0)),
    ]
    bin_categories = ("recycling", "nonrecycling", "hazardous")

    for st_name, anchor_hint in station_specs:
        # Snap neatly alongside the nearest footpath, offset 1.85m off the centerline
        _, closest_pt, tan = nearest_point_on_segments(anchor_hint, all_path_segs_only)
        tx, ty = tan
        # Choose normal pointing toward anchor_hint (so station sits off the path on the desired side)
        nx, ny = -ty, tx
        if (anchor_hint[0] - closest_pt[0]) * nx + (anchor_hint[1] - closest_pt[1]) * ny < 0:
            nx, ny = -nx, -ny
            tx, ty = -tx, -ty
        st_x = closest_pt[0] + nx * 1.95
        st_y = closest_pt[1] + ny * 1.95
        # Bins face back toward the footpath (-normal direction -> local +Y of bin)
        bin_yaw = math.atan2(-ny, -nx) - math.pi * 0.5

        # Concrete mounting pad beneath the 3-bin sorting station
        pad_yaw = math.atan2(ty, tx)
        add_geom(
            bins_body,
            name=f"{st_name}_pad",
            type="box",
            pos=f"{st_x:.3f} {st_y:.3f} 0.010",
            size="1.35 0.52 0.010",
            quat=yaw_to_quat(pad_yaw),
            material="mat_bin_pad",
            contype="0",
            conaffinity="0",
        )
        obstacles_data["boxes"].append(
            {"id": f"{st_name}_hub", "type": "bin_hub", "x": round(st_x, 3), "y": round(st_y, 3), "half_x": 1.35, "half_y": 0.42, "yaw": round(pad_yaw, 4)}
        )

        # Place 3 colour-coded bins side-by-side spaced 0.80m apart along the path tangent
        for b_idx, cat in enumerate(bin_categories):
            lateral = (b_idx - 1) * 0.80
            bx = st_x + tx * lateral
            by = st_y + ty * lateral
            bin_id = f"bin_{st_name}_{cat}"
            add_waste_bin(bins_body, bin_id, cat, bx, by, bin_yaw)
            placed_bin_positions.append((bx, by))
            # Front approach point (~1.45m in front of bin, right on the footpath)
            app_x = bx - nx * 1.45
            app_y = by - ny * 1.45
            bins_metadata.append(
                {
                    "id": bin_id,
                    "hub": st_name,
                    "category": BIN_CATEGORY_MAP[cat],
                    "x": round(bx, 3),
                    "y": round(by, 3),
                    "approach_x": round(app_x, 3),
                    "approach_y": round(app_y, 3),
                    "drop_site": f"{bin_id}_drop_site",
                }
            )

    # -----------------------------------------------------------------------
    # Benches (exact OSM bench + curated lakeside/park benches along footpaths)
    # -----------------------------------------------------------------------
    benches_body = ET.SubElement(world, "body", {"name": "park_benches"})
    bench_positions: List[Point2D] = []

    # 1. Exact OSM bench(es)
    for idx, (nid, (bx, by)) in enumerate(osm_benches):
        _, closest_pt, tan = nearest_point_on_segments((bx, by), all_path_segs_only)
        # Face toward the nearest path/lake
        vx, vy = closest_pt[0] - bx, closest_pt[1] - by
        if math.hypot(vx, vy) < 0.2:
            yaw = math.atan2(tan[1], tan[0])
        else:
            yaw = math.atan2(vy, vx) - math.pi * 0.5
        add_bench(benches_body, f"bench_osm_{idx}", bx, by, yaw)
        bench_positions.append((bx, by))
        obstacles_data["boxes"].append(
            {"id": f"bench_osm_{idx}", "type": "bench", "x": round(bx, 3), "y": round(by, 3), "half_x": 0.90, "half_y": 0.35, "yaw": round(yaw, 4)}
        )

    # 2. Additional park benches neatly aligned beside key lakeside/park paths
    curated_bench_hints = [
        (2.4, -8.5),    # East lakeside promenade facing water
        (1.8, 12.0),    # North lakeside path facing water
        (16.0, -9.8),   # Gravel path leading to Humphry's Cafe
        (25.2, 12.0),   # North-south main walkway toward playground
        (-36.5, -10.0), # West lakeside trail
    ]
    for idx, hint in enumerate(curated_bench_hints):
        _, closest_pt, tan = nearest_point_on_segments(hint, all_path_segs_only)
        tx, ty = tan
        nx, ny = -ty, tx
        if (hint[0] - closest_pt[0]) * nx + (hint[1] - closest_pt[1]) * ny < 0:
            nx, ny = -nx, -ny
        bx = closest_pt[0] + nx * 1.75
        by = closest_pt[1] + ny * 1.75
        if any(point_in_polygon((bx, by), lp) for lp in lake_outers):
            continue
        if any(math.hypot(bx - px, by - py) < 2.8 for px, py in placed_bin_positions):
            continue
        yaw = math.atan2(-ny, -nx) - math.pi * 0.5
        add_bench(benches_body, f"bench_park_{idx}", bx, by, yaw)
        bench_positions.append((bx, by))
        obstacles_data["boxes"].append(
            {"id": f"bench_park_{idx}", "type": "bench", "x": round(bx, 3), "y": round(by, 3), "half_x": 0.90, "half_y": 0.35, "yaw": round(yaw, 4)}
        )

    # -----------------------------------------------------------------------
    # Trees & Woodland Areas (OSM natural=tree + OSM woodland polygons)
    # -----------------------------------------------------------------------
    trees_body = ET.SubElement(world, "body", {"name": "trees_and_woodland"})
    foliage_mats = ("mat_foliage_1", "mat_foliage_2", "mat_foliage_3")
    placed_trees: List[Point2D] = []

    building_polys = [p for _, p in cafe_buildings] + [p for _, p in shed_buildings] + [p for _, p in playgrounds] + [p for _, p in plaza_polys] + [p for _, p in piers]

    def is_valid_tree_spot(pt: Point2D, allow_island: bool = False, min_spacing: float = 4.6) -> bool:
        x, y = pt
        if not (-half + 2.2 <= x <= half - 2.2 and -half + 2.2 <= y <= half - 2.2):
            return False
        # Keep Spot spawn area around (0, 0) open
        if math.hypot(x, y) < 4.5:
            return False
        on_island = any(point_in_polygon(pt, ip) for ip in lake_islands)
        if any(point_in_polygon(pt, lp) for lp in lake_outers) and not (allow_island and on_island):
            return False
        if not on_island:
            d_path, _, _ = nearest_point_on_segments(pt, all_path_segs_only)
            if d_path < 2.4:
                return False
            for bp in building_polys:
                if point_in_polygon(pt, bp):
                    return False
                # Also keep clear of building walls by 2.2m
                for i in range(len(bp)):
                    if point_to_segment_dist(pt, bp[i], bp[(i + 1) % len(bp)]) < 2.2:
                        return False
            if any(math.hypot(x - px, y - py) < 3.0 for px, py in placed_bin_positions):
                return False
            if any(math.hypot(x - px, y - py) < 2.5 for px, py in bench_positions):
                return False
        if any(math.hypot(x - tx, y - ty) < min_spacing for tx, ty in placed_trees):
            return False
        return True

    tree_counter = 0

    # 1. Explicit OSM natural=tree nodes
    for nid, pt in osm_trees:
        if is_valid_tree_spot(pt, min_spacing=2.5):
            h = rng.uniform(4.8, 6.4)
            tr = rng.uniform(0.18, 0.25)
            add_tree(
                trees_body,
                f"tree_osm_{tree_counter}",
                pt[0],
                pt[1],
                0.0,
                height=h,
                trunk_r=tr,
                canopy_r=rng.uniform(1.6, 2.2),
                foliage_mat=rng.choice(foliage_mats),
                rng=rng,
            )
            obstacles_data["circles"].append(
                {"id": f"tree_osm_{tree_counter}", "type": "tree", "x": round(pt[0], 3), "y": round(pt[1], 3), "radius": round(tr + 0.15, 3)}
            )
            placed_trees.append(pt)
            tree_counter += 1

    # 2. Wooded island trees (raised z_base = 0.20)
    for island_poly in lake_islands:
        xs = [p[0] for p in island_poly]
        ys = [p[1] for p in island_poly]
        for _ in range(40):
            cand = (rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
            if point_in_polygon(cand, island_poly) and is_valid_tree_spot(cand, allow_island=True, min_spacing=2.1):
                add_tree(
                    trees_body,
                    f"tree_island_{tree_counter}",
                    cand[0],
                    cand[1],
                    0.20,
                    height=rng.uniform(3.8, 5.4),
                    trunk_r=rng.uniform(0.14, 0.20),
                    canopy_r=rng.uniform(1.25, 1.75),
                    foliage_mat=rng.choice(foliage_mats),
                    rng=rng,
                )
                placed_trees.append(cand)
                tree_counter += 1

    # 3. Populate OSM woodland polygons (jittered grid for natural canopy density)
    grid_step = 5.4
    gx = -half + 3.0
    while gx <= half - 3.0:
        gy = -half + 3.0
        while gy <= half - 3.0:
            cand = (gx + rng.uniform(-1.8, 1.8), gy + rng.uniform(-1.8, 1.8))
            in_wood = False
            for outer, inners in woodland_regions:
                if point_in_polygon(cand, outer) and not any(point_in_polygon(cand, h) for h in inners):
                    in_wood = True
                    break
            if in_wood and is_valid_tree_spot(cand, min_spacing=4.4):
                h = rng.uniform(4.4, 7.0)
                tr = rng.uniform(0.17, 0.27)
                add_tree(
                    trees_body,
                    f"tree_wood_{tree_counter}",
                    cand[0],
                    cand[1],
                    0.0,
                    height=h,
                    trunk_r=tr,
                    canopy_r=rng.uniform(1.55, 2.35),
                    foliage_mat=rng.choice(foliage_mats),
                    rng=rng,
                )
                obstacles_data["circles"].append(
                    {"id": f"tree_wood_{tree_counter}", "type": "tree", "x": round(cand[0], 3), "y": round(cand[1], 3), "radius": round(tr + 0.15, 3)}
                )
                placed_trees.append(cand)
                tree_counter += 1
            gy += grid_step
        gx += grid_step

    # 4. A few scattered parkland specimen trees in the eastern lawn (The Highams Park)
    lawn_tree_candidates = [
        (12.0, 22.0), (18.0, 32.0), (37.0, 24.0), (39.0, 6.0),
        (36.0, -14.0), (14.0, -26.0), (36.0, -34.0), (9.0, 36.0),
        (38.0, 39.0), (15.0, 8.5), (34.0, -2.0),
    ]
    for cand in lawn_tree_candidates:
        if is_valid_tree_spot(cand, min_spacing=5.0):
            h = rng.uniform(5.0, 6.8)
            tr = rng.uniform(0.20, 0.28)
            add_tree(
                trees_body,
                f"tree_lawn_{tree_counter}",
                cand[0],
                cand[1],
                0.0,
                height=h,
                trunk_r=tr,
                canopy_r=rng.uniform(1.8, 2.5),
                foliage_mat=rng.choice(foliage_mats),
                rng=rng,
            )
            obstacles_data["circles"].append(
                {"id": f"tree_lawn_{tree_counter}", "type": "tree", "x": round(cand[0], 3), "y": round(cand[1], 3), "radius": round(tr + 0.15, 3)}
            )
            placed_trees.append(cand)
            tree_counter += 1

    # -----------------------------------------------------------------------
    # Clustered Random Litter Spawning with Strict Rejection + Reachability
    # -----------------------------------------------------------------------
    litter_rng = random.Random(seed + 101)
    n_cells, grid_res, reachable_cells = build_reachable_grid(
        half=half,
        obstacles=obstacles_data,
        resolution=0.75,
        robot_radius=0.55,
        lake_buffer=1.5,
        start_xy=(0.0, 0.0),
    )

    def is_cell_reachable(x: float, y: float) -> bool:
        ix = int(math.floor((x + half) / grid_res))
        iy = int(math.floor((y + half) / grid_res))
        return (ix, iy) in reachable_cells

    # Realistic park litter hotspots (clustered near lawns, paths, benches, cafe, playground, south/west trails)
    litter_cluster_centers: List[Tuple[float, float, float]] = [
        (7.5, -2.5, 4.5),     # Central east lakeside lawn
        (16.0, -10.5, 4.2),   # Gravel path & bench approaching Humphry's Cafe
        (25.0, -2.0, 4.0),    # North of Humphry's Cafe plaza & walkway
        (19.0, 12.0, 5.0),    # Central-east open lawn & walkways
        (24.0, 24.0, 4.8),    # Upper park lawn approaching playground
        (8.0, 22.0, 5.0),     # North-central park meadow
        (10.0, -22.0, 5.0),   # South-east lawn & lakeside path
        (-5.0, -35.0, 4.2),   # South lakeside promenade near footbridge
        (33.0, -18.0, 5.0),   # Far southeast lawn
        (34.0, 10.0, 4.8),    # Far east lawn
        (-36.5, 8.0, 3.8),    # West lakeside trail (if reachable via south corridor)
        (-36.5, -14.0, 3.8),  # Southwest lakeside trail
    ]

    # Build a balanced list of litter item templates (~30% HAZARDOUS, ~40% RECYCLABLE, ~30% NON_RECYCLABLE)
    n_haz = round(num_litter * 0.30)
    n_nonrec = round(num_litter * 0.30)
    n_rec = num_litter - n_haz - n_nonrec
    rec_items = [it for it in LITTER_CATALOG if it["category"] == "RECYCLABLE"]
    haz_items = [it for it in LITTER_CATALOG if it["category"] == "HAZARDOUS"]
    nonrec_items = [it for it in LITTER_CATALOG if it["category"] == "NON_RECYCLABLE"]

    litter_plan: List[Dict[str, Any]] = []
    for i in range(n_haz):
        litter_plan.append(haz_items[i % len(haz_items)])
    for i in range(n_nonrec):
        litter_plan.append(nonrec_items[i % len(nonrec_items)])
    for i in range(n_rec):
        litter_plan.append(rec_items[i % len(rec_items)])
    litter_rng.shuffle(litter_plan)

    def is_valid_litter_spot(pt: Point2D, placed: Sequence[Point2D]) -> bool:
        x, y = pt
        # 1. Strict park boundary margin
        if not (-half + 2.5 <= x <= half - 2.5 and -half + 2.5 <= y <= half - 2.5):
            return False
        # 2. Keep Spot spawn area around (0, 0) clear
        if math.hypot(x, y) < 2.2:
            return False
        # 3. Strictly outside AND >= 1.8m from lake (exceeds 1.5m requirement)
        for lp in lake_outers:
            if point_in_polygon(pt, lp) or point_to_polygon_edge_dist(pt, lp) < 1.8:
                return False
        # 4. Keep clear of streams
        for st in obstacles_data["stream_segments"]:
            if point_to_segment_dist(pt, tuple(st["p0"]), tuple(st["p1"])) < st["half_width"] + 1.5:
                return False
        # 5. Keep clear of buildings, sheds, pier, playgrounds
        for po in obstacles_data["polygons"]:
            poly = po["polygon"]
            if point_in_polygon(pt, poly) or point_to_polygon_edge_dist(pt, poly) < 1.2:
                return False
        # 6. Keep clear of benches, bin hubs, bike racks, fences
        for bo in obstacles_data["boxes"]:
            margin = 1.4 if bo["type"] == "bin_hub" else 1.0
            if point_in_obb(pt, bo["x"], bo["y"], bo["half_x"], bo["half_y"], bo["yaw"], margin=margin):
                return False
        # 7. Keep clear of trees and cafe tables
        for co in obstacles_data["circles"]:
            if math.hypot(x - co["x"], y - co["y"]) < co["radius"] + 0.95:
                return False
        # 8. Minimum spacing from other litter items
        if any(math.hypot(x - px, y - py) < 0.95 for px, py in placed):
            return False
        # 9. Guaranteed A*-reachable from (0, 0) without crossing lake or obstacles
        if not is_cell_reachable(x, y):
            return False
        return True

    litter_metadata: List[Dict[str, Any]] = []
    placed_litter_xy: List[Point2D] = []

    # Filter cluster centers to those near reachable territory
    active_clusters = [c for c in litter_cluster_centers if is_cell_reachable(c[0], c[1])]
    if not active_clusters:
        active_clusters = [(8.0, 0.0, 8.0)]

    for idx, item in enumerate(litter_plan):
        chosen: Optional[Point2D] = None
        # Try clustered Gaussian sampling first
        for attempt in range(400):
            cx, cy, sigma = active_clusters[(idx + attempt // 25) % len(active_clusters)]
            cand = (litter_rng.gauss(cx, sigma), litter_rng.gauss(cy, sigma))
            if is_valid_litter_spot(cand, placed_litter_xy):
                chosen = cand
                break
        # Fallback uniform rejection sampling across the park if a cluster was tight
        if chosen is None:
            for _ in range(1000):
                cand = (litter_rng.uniform(-half + 3.0, half - 3.0), litter_rng.uniform(-half + 3.0, half - 3.0))
                if is_valid_litter_spot(cand, placed_litter_xy):
                    chosen = cand
                    break
        if chosen is None:
            raise RuntimeError(f"Could not find a valid reachable spot for litter item {idx}")

        lx, ly = chosen
        placed_litter_xy.append(chosen)

        # Sit cleanly on top of footpaths/plaza (z=0.021) or grass (z=0.005)
        d_path, _, _ = nearest_point_on_segments(chosen, all_path_segs_only)
        on_plaza = any(point_in_polygon(chosen, pp) for _, pp in plaza_polys)
        lz = 0.021 if (d_path < 1.15 or on_plaza) else 0.005
        lyaw = litter_rng.uniform(0.0, 2.0 * math.pi)

        stem = item["stem"]
        litter_id = f"litter_{idx:02d}"
        mocap_name = f"{litter_id}_{stem}"

        # Top-level mocap="true" body directly under <worldbody> (required by MuJoCo)
        l_body = ET.SubElement(
            world,
            "body",
            {
                "name": mocap_name,
                "mocap": "true",
                "pos": f"{lx:.3f} {ly:.3f} {lz:.3f}",
                "quat": yaw_to_quat(lyaw),
            },
        )
        add_geom(
            l_body,
            name=f"geom_{mocap_name}",
            type="mesh",
            mesh=f"mesh_litter_{stem}",
            material=f"mat_litter_{stem}",
            contype="0",
            conaffinity="0",
        )

        litter_metadata.append(
            {
                "id": litter_id,
                "mocap_name": mocap_name,
                "mesh": stem,
                "category": item["category"],
                "x": round(lx, 3),
                "y": round(ly, 3),
                "z": round(lz, 3),
            }
        )

    # Write pretty-formatted MJCF XML
    ET.indent(mjcf, space="  ")
    xml_text = ET.tostring(mjcf, encoding="unicode")
    out_path.write_text(xml_text + "\n", encoding="utf-8")

    # Export JSON metadata files for fleet/AI path planning and sorting controllers
    out_dir = out_path.parent
    litter_json_path = out_dir / "park_litter.json"
    bins_json_path = out_dir / "park_bins.json"
    obstacles_json_path = out_dir / "park_obstacles.json"

    litter_json_path.write_text(json.dumps(litter_metadata, indent=2) + "\n", encoding="utf-8")
    bins_json_path.write_text(json.dumps(bins_metadata, indent=2) + "\n", encoding="utf-8")
    obstacles_json_path.write_text(json.dumps(obstacles_data, indent=2) + "\n", encoding="utf-8")

    cat_counts = {
        c: sum(1 for item in litter_metadata if item["category"] == c)
        for c in ("HAZARDOUS", "RECYCLABLE", "NON_RECYCLABLE")
    }
    print(f"Generated {out_path} ({world_size_m:.0f}m x {world_size_m:.0f}m, scale={scale:.3f}x of {raw_span_m:.0f}m OSM crop)")
    print(f"  Lake polygons: {len(lake_mesh_names)}, Islands: {len(island_mesh_names)}, Streams: {len(streams)}")
    print(f"  Footpath segments: {len(footpath_segments)}, Plazas: {len(plaza_mesh_names)}, Bridges: {len(bridges)}")
    print(f"  Buildings: {len(cafe_buildings)} cafe, {len(shed_buildings)} sheds, {len(piers)} pier, {len(playgrounds)} playground(s)")
    print(f"  Benches: {len(bench_positions)} ({len(osm_benches)} from OSM), Bike racks: {len(osm_bike_racks)}, Trees: {tree_counter}")
    n_hubs = len(station_specs)
    print(f"  Waste sorting bins: {len(placed_bin_positions)} across {n_hubs} hubs ({n_hubs} RECYCLABLE, {n_hubs} NON_RECYCLABLE, {n_hubs} HAZARDOUS)")
    print(f"  Litter items: {len(litter_metadata)} mocap bodies (HAZARDOUS={cat_counts['HAZARDOUS']}, RECYCLABLE={cat_counts['RECYCLABLE']}, NON_RECYCLABLE={cat_counts['NON_RECYCLABLE']})")
    print(f"  Exported metadata: {litter_json_path.name}, {bins_json_path.name}, {obstacles_json_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Highams Park OSM data to a MuJoCo MJCF park scene.")
    parser.add_argument("--osm", type=Path, default=Path("highams_park.osm"), help="Input .osm file path")
    parser.add_argument("--out", type=Path, default=Path("park.xml"), help="Output MJCF .xml file path")
    parser.add_argument("--size", type=float, default=DEFAULT_WORLD_SIZE_M, help="Target park width/height in meters (default: 90)")
    parser.add_argument("--raw-span", type=float, default=DEFAULT_RAW_SPAN_M, help="Real-world OSM crop span in meters (default: 270)")
    parser.add_argument("--lat", type=float, default=DEFAULT_CENTER_LAT, help="Crop center latitude")
    parser.add_argument("--lon", type=float, default=DEFAULT_CENTER_LON, help="Crop center longitude")
    parser.add_argument("--litter", type=int, default=DEFAULT_NUM_LITTER, help="Number of litter items to spawn (default: 40)")
    args = parser.parse_args()

    build_park(
        osm_path=args.osm,
        out_path=args.out,
        world_size_m=args.size,
        raw_span_m=args.raw_span,
        center_lat=args.lat,
        center_lon=args.lon,
        num_litter=args.litter,
    )


if __name__ == "__main__":
    main()
