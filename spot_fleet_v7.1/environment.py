#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7.1 / environment.py
MuJoCo 4.0 Dynamic Multi-Spot Scene Builder (MjSpec) + 3D Terrain Heightfield
+ Full-Scale Highams Park Obstacle & Park-Boundary Map
================================================================================
Loads `park.xml`, `park_heightfield.npy`, `park_heightfield.json`,
`park_litter.json`, `park_bins.json`, and `park_obstacles.json`, exposes fast
bilinear `get_terrain_height(x, y)` lookup, and dynamically attaches
`NUM_ROBOTS` copies of Boston Dynamics Spot (`spot_arm.xml`) with unique
prefixes (`spot_0_`, `spot_1_`, ...) snapped cleanly onto the 3D terrain.
"""

from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import mujoco
import numpy as np

try:
    from PIL import Image, ImageDraw
    _HAS_PIL = True
except ImportError:
    Image = None
    ImageDraw = None
    _HAS_PIL = False

from spot_config import (
    ASTAR_GRID_RES_M,
    BASKET_CENTER_LOCAL,
    BASKET_HALF_EXTENTS,
    CAFE_REST_CENTER_XY,
    CAFE_REST_FACING_YAW_DEG,
    CAFE_REST_SLOT_SPACING_M,
    DYNAMIC_LITTER_POOL_SIZE,
    INTER_ROBOT_RADIUS_M,
    LAKE_BUFFER_M,
    NUM_ROBOTS,
    OSM_HIGHAMS_PARK_PATH,
    PARK_BINS_JSON,
    PARK_LITTER_JSON,
    PARK_OBSTACLES_JSON,
    PARK_XML_PATH,
    PREFERRED_SPAWN_ANCHORS,
    ROBOT_RADIUS_M,
    SPOT_ARM_XML_PATH,
    WORKSPACE_ROOT,
)

Point2D = Tuple[float, float]

PARK_HEIGHTFIELD_NPY: Path = WORKSPACE_ROOT / "park_heightfield.npy"
PARK_HEIGHTFIELD_JSON: Path = WORKSPACE_ROOT / "park_heightfield.json"
SPOT_STANDING_BASE_Z: float = 0.464

# Standing home pose for Spot legs + alert cruise pose for 7-DOF Spot arm
SPOT_HOME_LEGS: Dict[str, float] = {
    "fl_hx": 0.0, "fl_hy": 1.04, "fl_kn": -1.80,
    "fr_hx": 0.0, "fr_hy": 1.04, "fr_kn": -1.80,
    "hl_hx": 0.0, "hl_hy": 1.04, "hl_kn": -1.80,
    "hr_hx": 0.0, "hr_hy": 1.04, "hr_kn": -1.80,
}

SPOT_CRUISE_ARM: Dict[str, float] = {
    "arm_sh0": 0.0,
    "arm_sh1": -2.05,
    "arm_el0": 2.35,
    "arm_el1": 0.0,
    "arm_wr0": -0.30,
    "arm_wr1": 0.0,
    "arm_f1x": 0.0,
}

_MESH_LABEL_MAP: Dict[str, str] = {
    "gso_medicine_bottle": "Chemical Medicine Bottle (Hazardous)",
    "gso_ewaste_mouse": "Discarded E-Waste Mouse (Hazardous)",
    "gso_glass_bottle": "Recyclable Glass Bottle",
    "gso_metal_coffee_can": "Recyclable Metal Coffee Tin",
    "gso_glass_coffee_jar": "Recyclable Glass Coffee Jar",
    "gso_cardboard_box": "Recyclable Cardboard Box",
    "gso_disposable_cup": "Disposable Takeaway Cup",
    "gso_candy_wrapper": "Candy Bar Wrapper",
    "battery_cell_pack": "Battery Cell Pack (Hazardous)",
    "plastic_water_bottle": "Plastic Water Bottle",
    "metal_soda_can": "Metal Soda Can",
    "glass_jar_bottle": "Glass Jar Bottle",
    "cardboard_box_scrap": "Cardboard Box Scrap",
    "paper_crumpled_ball": "Crumpled Paper Ball",
}


# ------------------------------------------------------------------------------
# 3D Terrain Heightfield Cache & Fast Bilinear `get_terrain_height(x, y)`
# ------------------------------------------------------------------------------

class _TerrainHeightfieldState:
    """Fast O(1) bilinear terrain sampler backed by `park_heightfield.npy`."""

    def __init__(self) -> None:
        self.loaded: bool = False
        self.grid: Optional[np.ndarray] = None
        self.nrow: int = 0
        self.ncol: int = 0
        self.xmin: float = -300.0
        self.xmax: float = 300.0
        self.ymin: float = -500.0
        self.ymax: float = 500.0
        self.inv_xspan: float = 1.0 / 600.0
        self.inv_yspan: float = 1.0 / 1000.0
        self.z_min: float = 0.0
        self.z_max: float = 0.0
        self.z_lake: float = 0.0
        self.row_order: str = "north_to_south"
        self.source: str = "flat_default"

    def load(
        self,
        npy_path: Path = PARK_HEIGHTFIELD_NPY,
        meta_path: Path = PARK_HEIGHTFIELD_JSON,
    ) -> bool:
        self.loaded = True
        if not npy_path.exists():
            self.grid = None
            self.source = "flat_default"
            return False

        arr = np.load(str(npy_path)).astype(np.float32, copy=False)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            self.grid = None
            return False

        self.grid = arr
        self.nrow, self.ncol = int(arr.shape[0]), int(arr.shape[1])

        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.xmin = float(meta.get("xmin", -300.0))
            self.xmax = float(meta.get("xmax", 300.0))
            self.ymin = float(meta.get("ymin", -500.0))
            self.ymax = float(meta.get("ymax", 500.0))
            self.z_min = float(meta.get("z_min", float(arr.min())))
            self.z_max = float(meta.get("z_max", float(arr.max())))
            self.z_lake = float(meta.get("z_lake", 0.0))
            self.row_order = str(meta.get("row_order", "north_to_south"))
            self.source = str(meta.get("source", npy_path.name))
        else:
            self.z_min = float(arr.min())
            self.z_max = float(arr.max())
            self.z_lake = 0.0
            self.row_order = "north_to_south"
            self.source = npy_path.name

        self.inv_xspan = 1.0 / max(1e-6, self.xmax - self.xmin)
        self.inv_yspan = 1.0 / max(1e-6, self.ymax - self.ymin)
        return True

    def height(self, x: float, y: float) -> float:
        if not self.loaded:
            self.load()
        grid = self.grid
        if grid is None:
            return 0.0

        u = (x - self.xmin) * self.inv_xspan * (self.ncol - 1)
        if self.row_order == "south_to_north":
            v = (y - self.ymin) * self.inv_yspan * (self.nrow - 1)
        else:
            v = (self.ymax - y) * self.inv_yspan * (self.nrow - 1)

        if u <= 0.0:
            c0 = c1 = 0
            fc = 0.0
        elif u >= self.ncol - 1:
            c0 = c1 = self.ncol - 1
            fc = 0.0
        else:
            c0 = int(u)
            c1 = c0 + 1
            fc = u - c0

        if v <= 0.0:
            r0 = r1 = 0
            fr = 0.0
        elif v >= self.nrow - 1:
            r0 = r1 = self.nrow - 1
            fr = 0.0
        else:
            r0 = int(v)
            r1 = r0 + 1
            fr = v - r0

        h00 = float(grid[r0, c0])
        h01 = float(grid[r0, c1])
        h10 = float(grid[r1, c0])
        h11 = float(grid[r1, c1])
        return (
            h00 * (1.0 - fc) * (1.0 - fr)
            + h01 * fc * (1.0 - fr)
            + h10 * (1.0 - fc) * fr
            + h11 * fc * fr
        )

    def normal(self, x: float, y: float, eps: float = 0.75) -> Tuple[float, float, float]:
        hx0 = self.height(x - eps, y)
        hx1 = self.height(x + eps, y)
        hy0 = self.height(x, y - eps)
        hy1 = self.height(x, y + eps)
        dz_dx = (hx1 - hx0) / (2.0 * eps)
        dz_dy = (hy1 - hy0) / (2.0 * eps)
        nx, ny, nz = -dz_dx, -dz_dy, 1.0
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        return (nx / norm, ny / norm, nz / norm)

    def slope_deg(self, x: float, y: float, eps: float = 0.9) -> float:
        _, _, nz = self.normal(x, y, eps=eps)
        return math.degrees(math.acos(max(-1.0, min(1.0, nz))))


_TERRAIN_STATE = _TerrainHeightfieldState()


def load_terrain_heightfield(
    npy_path: Path = PARK_HEIGHTFIELD_NPY,
    meta_path: Path = PARK_HEIGHTFIELD_JSON,
    force_reload: bool = False,
) -> bool:
    """Explicitly load (or reload) `park_heightfield.npy` & metadata for `get_terrain_height`."""
    if force_reload or not _TERRAIN_STATE.loaded:
        return _TERRAIN_STATE.load(npy_path=npy_path, meta_path=meta_path)
    return _TERRAIN_STATE.grid is not None


def get_terrain_height(x: float, y: float) -> float:
    """
    Fast O(1) bilinear-interpolated 3D terrain elevation (in MuJoCo world meters)
    at `(x, y)` from `park_heightfield.npy`. Falls back cleanly to `0.0` if missing.
    """
    return _TERRAIN_STATE.height(float(x), float(y))


def get_terrain_normal(x: float, y: float) -> Tuple[float, float, float]:
    """Unit surface normal `(nx, ny, nz)` of the 3D terrain heightfield at `(x, y)`."""
    return _TERRAIN_STATE.normal(float(x), float(y))


# ------------------------------------------------------------------------------
# 2D Geometry Primitives (Lake Polygon, Oriented Boxes, Circles, Segments)
# ------------------------------------------------------------------------------

def point_in_polygon(pt: Point2D, poly: Sequence[Sequence[float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def closest_point_on_segment(pt: Point2D, a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    px, py = pt
    ax, ay = a[0], a[1]
    bx, by = b[0], b[1]
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return math.hypot(px - ax, py - ay), ax, ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy), cx, cy


def closest_point_on_polygon_edge(pt: Point2D, poly: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    best_d = float("inf")
    best_cx, best_cy = pt[0], pt[1]
    n = len(poly)
    for i in range(n):
        d, cx, cy = closest_point_on_segment(pt, poly[i], poly[(i + 1) % n])
        if d < best_d:
            best_d, best_cx, best_cy = d, cx, cy
    return best_d, best_cx, best_cy


def point_in_obb(
    pt: Point2D, cx: float, cy: float, half_x: float, half_y: float, yaw: float, margin: float = 0.0
) -> bool:
    dx = pt[0] - cx
    dy = pt[1] - cy
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= (half_x + margin) and abs(ly) <= (half_y + margin)


def push_out_of_obb(
    x: float, y: float, cx: float, cy: float, half_x: float, half_y: float, yaw: float, margin: float
) -> Tuple[float, float, bool]:
    dx = x - cx
    dy = y - cy
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    ex = half_x + margin
    ey = half_y + margin
    if abs(lx) >= ex or abs(ly) >= ey:
        return x, y, False

    pen_x = ex - abs(lx)
    pen_y = ey - abs(ly)
    if pen_x < pen_y:
        lx = (ex + 0.02) if lx >= 0.0 else -(ex + 0.02)
    else:
        ly = (ey + 0.02) if ly >= 0.0 else -(ey + 0.02)

    cw = math.cos(yaw)
    sw = math.sin(yaw)
    wx = cx + lx * cw - ly * sw
    wy = cy + lx * sw + ly * cw
    return wx, wy, True


# ------------------------------------------------------------------------------
# Highams Park Obstacle Map + Precomputed Occupancy Grid for Fast A*
# ------------------------------------------------------------------------------

class ParkObstacleMap:
    """
    Loads `park_obstacles.json` and builds a fast 2D NumPy occupancy grid so
    A* pathfinding and hard collision resolution stay strictly inside Highams Park,
    off Highams Park Lake (+buffer), and clear of all fences, playgrounds, buildings,
    benches, bins, and woodland trees at 60 FPS.
    """

    def __init__(
        self,
        obstacles_data: Dict[str, Any],
        resolution: float = ASTAR_GRID_RES_M,
        robot_radius: float = ROBOT_RADIUS_M,
        lake_buffer: float = LAKE_BUFFER_M,
    ) -> None:
        self.raw = obstacles_data
        wb = obstacles_data["world_bounds"]
        self.xmin: float = float(wb["xmin"])
        self.xmax: float = float(wb["xmax"])
        self.ymin: float = float(wb["ymin"])
        self.ymax: float = float(wb["ymax"])
        self.robot_radius: float = robot_radius
        self.lake_buffer: float = lake_buffer

        # Adapt A* grid resolution cleanly for full-scale (~1km) parks so A* stays fast & reachable
        span = max(self.xmax - self.xmin, self.ymax - self.ymin)
        self.resolution: float = (
            max(float(resolution), round(span / 450.0, 2)) if span > 220.0 else float(resolution)
        )

        self.park_boundary_polygons: List[List[List[float]]] = [
            pb["polygon"] for pb in obstacles_data.get("park_boundary_polygons", [])
        ]
        self.lake_polygons: List[List[List[float]]] = [
            lp["polygon"] for lp in obstacles_data.get("lake_polygons", [])
        ]
        self.lake_circles: List[dict] = list(obstacles_data.get("lake_circles", []))
        self.stream_segments: List[dict] = list(obstacles_data.get("stream_segments", []))
        self.polygons: List[dict] = list(obstacles_data.get("polygons", []))
        self.boxes: List[dict] = list(obstacles_data.get("boxes", []))
        self.circles: List[dict] = list(obstacles_data.get("circles", []))

        self.nx: int = int(round((self.xmax - self.xmin) / self.resolution))
        self.ny: int = int(round((self.ymax - self.ymin) / self.resolution))

        # Static occupancy grid: True = blocked, False = free
        self.grid: np.ndarray = np.zeros((self.nx, self.ny), dtype=bool)
        self._build_static_grid()
        self.reachable: Set[Tuple[int, int]] = self._compute_main_reachable()

    def get_terrain_height(self, x: float, y: float) -> float:
        return get_terrain_height(x, y)

    def get_terrain_normal(self, x: float, y: float) -> Tuple[float, float, float]:
        return get_terrain_normal(x, y)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x - self.xmin) / self.resolution))
        iy = int(math.floor((y - self.ymin) / self.resolution))
        return max(0, min(self.nx - 1, ix)), max(0, min(self.ny - 1, iy))

    def grid_to_world(self, ix: int, iy: int) -> Point2D:
        return (
            self.xmin + (ix + 0.5) * self.resolution,
            self.ymin + (iy + 0.5) * self.resolution,
        )

    def is_inside_park(self, x: float, y: float, margin: float = 0.0) -> bool:
        if not self.park_boundary_polygons:
            return True
        pt = (x, y)
        for poly in self.park_boundary_polygons:
            if point_in_polygon(pt, poly):
                return True
            if margin > 0.0:
                d, _, _ = closest_point_on_polygon_edge(pt, poly)
                if d <= margin:
                    return True
        return False

    def is_in_or_near_lake(self, x: float, y: float, buffer_m: Optional[float] = None) -> bool:
        buf = self.lake_buffer if buffer_m is None else buffer_m
        pt = (x, y)
        for poly in self.lake_polygons:
            if point_in_polygon(pt, poly):
                return True
            d, _, _ = closest_point_on_polygon_edge(pt, poly)
            if d < buf:
                return True
        return False

    def is_point_blocked(
        self,
        x: float,
        y: float,
        robot_radius: Optional[float] = None,
        lake_buffer: Optional[float] = None,
    ) -> bool:
        r = self.robot_radius if robot_radius is None else robot_radius
        lb = self.lake_buffer if lake_buffer is None else lake_buffer
        border = r + 0.45
        if x < self.xmin + border or x > self.xmax - border or y < self.ymin + border or y > self.ymax - border:
            return True

        if not self.is_inside_park(x, y, margin=2.5):
            return True

        pt = (x, y)
        if self.is_in_or_near_lake(x, y, lb):
            return True

        for st in self.stream_segments:
            d, _, _ = closest_point_on_segment(pt, st["p0"], st["p1"])
            if d < st["half_width"] + r:
                return True

        for po in self.polygons:
            poly = po["polygon"]
            if point_in_polygon(pt, poly):
                return True
            d, _, _ = closest_point_on_polygon_edge(pt, poly)
            if d < r:
                return True

        for bo in self.boxes:
            if point_in_obb(pt, bo["x"], bo["y"], bo["half_x"], bo["half_y"], bo["yaw"], margin=r):
                return True

        for co in self.circles:
            if math.hypot(x - co["x"], y - co["y"]) < co["radius"] + r:
                return True

        return False

    def _build_static_grid(self) -> None:
        """Fast rasterized + bounding-box-culled static occupancy grid builder."""
        res = self.resolution
        r = self.robot_radius
        lb = self.lake_buffer
        border = r + 0.45

        xs = self.xmin + (np.arange(self.nx) + 0.5) * res
        ys = self.ymin + (np.arange(self.ny) + 0.5) * res

        # 1. Strict park-only exterior masking (via PIL polygon rasterization for < 5ms speed)
        if self.park_boundary_polygons and _HAS_PIL and Image is not None and ImageDraw is not None:
            im = Image.new("L", (self.nx, self.ny), 0)
            draw = ImageDraw.Draw(im)
            for poly in self.park_boundary_polygons:
                if len(poly) < 3:
                    continue
                pts = [((p[0] - self.xmin) / res - 0.5, (p[1] - self.ymin) / res - 0.5) for p in poly]
                draw.polygon(pts, fill=1)
                # Slightly buffer edges (by ~1 cell) so narrow internal footpath seams stay connected
                draw.line(pts + [pts[0]], fill=1, width=3)
            # PIL array is (ny, nx) -> transpose to (nx, ny)
            in_park_grid = np.asarray(im, dtype=bool).T
            self.grid |= ~in_park_grid

        self.grid[(xs < self.xmin + border) | (xs > self.xmax - border), :] = True
        self.grid[:, (ys < self.ymin + border) | (ys > self.ymax - border)] = True

        def mark_poly(poly: Sequence[Sequence[float]], buf: float) -> None:
            if len(poly) < 3:
                return
            pxs = [p[0] for p in poly]
            pys = [p[1] for p in poly]
            ix0 = max(0, int(math.floor((min(pxs) - buf - self.xmin) / res)))
            ix1 = min(self.nx - 1, int(math.ceil((max(pxs) + buf - self.xmin) / res)))
            iy0 = max(0, int(math.floor((min(pys) - buf - self.ymin) / res)))
            iy1 = min(self.ny - 1, int(math.ceil((max(pys) + buf - self.ymin) / res)))
            for ix in range(ix0, ix1 + 1):
                wx = float(xs[ix])
                for iy in range(iy0, iy1 + 1):
                    if self.grid[ix, iy]:
                        continue
                    pt = (wx, float(ys[iy]))
                    if point_in_polygon(pt, poly):
                        self.grid[ix, iy] = True
                    else:
                        d, _, _ = closest_point_on_polygon_edge(pt, poly)
                        if d < buf:
                            self.grid[ix, iy] = True

        for poly in self.lake_polygons:
            mark_poly(poly, lb)

        for po in self.polygons:
            mark_poly(po["polygon"], r)

        for st in self.stream_segments:
            p0, p1 = st["p0"], st["p1"]
            buf = float(st["half_width"]) + r
            ix0 = max(0, int(math.floor((min(p0[0], p1[0]) - buf - self.xmin) / res)))
            ix1 = min(self.nx - 1, int(math.ceil((max(p0[0], p1[0]) + buf - self.xmin) / res)))
            iy0 = max(0, int(math.floor((min(p0[1], p1[1]) - buf - self.ymin) / res)))
            iy1 = min(self.ny - 1, int(math.ceil((max(p0[1], p1[1]) + buf - self.ymin) / res)))
            for ix in range(ix0, ix1 + 1):
                wx = float(xs[ix])
                for iy in range(iy0, iy1 + 1):
                    if not self.grid[ix, iy]:
                        d, _, _ = closest_point_on_segment((wx, float(ys[iy])), p0, p1)
                        if d < buf:
                            self.grid[ix, iy] = True

        for bo in self.boxes:
            bx, by = float(bo["x"]), float(bo["y"])
            hx, hy = float(bo["half_x"]), float(bo["half_y"])
            yaw = float(bo["yaw"])
            rad_bb = math.hypot(hx, hy) + r + 0.1
            ix0 = max(0, int(math.floor((bx - rad_bb - self.xmin) / res)))
            ix1 = min(self.nx - 1, int(math.ceil((bx + rad_bb - self.xmin) / res)))
            iy0 = max(0, int(math.floor((by - rad_bb - self.ymin) / res)))
            iy1 = min(self.ny - 1, int(math.ceil((by + rad_bb - self.ymin) / res)))
            for ix in range(ix0, ix1 + 1):
                wx = float(xs[ix])
                for iy in range(iy0, iy1 + 1):
                    if not self.grid[ix, iy] and point_in_obb((wx, float(ys[iy])), bx, by, hx, hy, yaw, margin=r):
                        self.grid[ix, iy] = True

        for co in self.circles:
            cx, cy = float(co["x"]), float(co["y"])
            rr = float(co["radius"]) + r
            rr2 = rr * rr
            ix0 = max(0, int(math.floor((cx - rr - self.xmin) / res)))
            ix1 = min(self.nx - 1, int(math.ceil((cx + rr - self.xmin) / res)))
            iy0 = max(0, int(math.floor((cy - rr - self.ymin) / res)))
            iy1 = min(self.ny - 1, int(math.ceil((cy + rr - self.ymin) / res)))
            if ix0 <= ix1 and iy0 <= iy1:
                dx2 = (xs[ix0 : ix1 + 1] - cx) ** 2
                dy2 = (ys[iy0 : iy1 + 1] - cy) ** 2
                self.grid[ix0 : ix1 + 1, iy0 : iy1 + 1] |= (dx2[:, None] + dy2[None, :]) < rr2

    def _compute_reachable_from(self, start_xy: Point2D) -> Set[Tuple[int, int]]:
        sc = self.find_nearest_free_cell(*start_xy, max_radius_cells=25)
        visited: Set[Tuple[int, int]] = {sc}
        q: deque[Tuple[int, int]] = deque([sc])
        nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        while q:
            cx, cy = q.popleft()
            for dx, dy in nbrs:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.nx and 0 <= ny < self.ny and not self.grid[nx, ny]:
                    if dx != 0 and dy != 0 and (self.grid[cx + dx, cy] or self.grid[cx, cy + dy]):
                        continue
                    nxt = (nx, ny)
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
        return visited

    def _meadow_centroid_and_bounds(self) -> Tuple[float, float, float, float, float, float]:
        if self.park_boundary_polygons:
            pts = self.park_boundary_polygons[0]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            mnx, mxx, mny, mxy = min(xs), max(xs), min(ys), max(ys)
            return 0.5 * (mnx + mxx), 0.5 * (mny + mxy), mnx, mxx, mny, mxy
        return 0.0, 0.0, self.xmin, self.xmax, self.ymin, self.ymax

    def _compute_main_reachable(self) -> Set[Tuple[int, int]]:
        mcx, mcy, mnx, mxx, mny, mxy = self._meadow_centroid_and_bounds()
        seeds = (
            (mcx, mcy),
            (mcx + 0.15 * (mxx - mnx), mcy - 0.15 * (mxy - mny)),
            (mcx - 0.10 * (mxx - mnx), mcy + 0.15 * (mxy - mny)),
            (0.0, 0.0),
        )
        best: Set[Tuple[int, int]] = set()
        for sx, sy in seeds:
            sc = self.find_nearest_free_cell(sx, sy, max_radius_cells=25)
            if sc in best:
                continue
            comp = self._compute_reachable_from(self.grid_to_world(*sc))
            if len(comp) > len(best):
                best = comp
        return best

    def find_nearest_free_cell(self, x: float, y: float, max_radius_cells: int = 12) -> Tuple[int, int]:
        sx, sy = self.world_to_grid(x, y)
        if not self.grid[sx, sy]:
            return sx, sy
        best = (sx, sy)
        best_d2 = 1e9
        for r in range(1, max_radius_cells + 1):
            found = False
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) != r and abs(dy) != r:
                        continue
                    nx, ny = sx + dx, sy + dy
                    if 0 <= nx < self.nx and 0 <= ny < self.ny and not self.grid[nx, ny]:
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nx, ny)
                            found = True
            if found:
                return best
        return best

    def is_segment_clear(self, a: Point2D, b: Point2D) -> bool:
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(2, int(math.ceil(dist / (self.resolution * 0.5))))
        for k in range(1, steps):
            t = k / steps
            wx = a[0] + t * (b[0] - a[0])
            wy = a[1] + t * (b[1] - a[1])
            ix, iy = self.world_to_grid(wx, wy)
            if self.grid[ix, iy]:
                return False
        return True

    def has_optical_line_of_sight(self, a: Point2D, b: Point2D) -> bool:
        """
        Physical camera line-of-sight occlusion check between camera `a` and target `b`.
        Returns False if any solid visual obstacle (building, playground structure,
        bin hub/fence box, or tree trunk) blocks the ray. Flat grass & water do not
        occlude optical line-of-sight.
        """
        ax, ay = a
        bx, by = b
        dist = math.hypot(bx - ax, by - ay)
        if dist <= 0.65:
            return True

        min_x, max_x = min(ax, bx) - 1.5, max(ax, bx) + 1.5
        min_y, max_y = min(ay, by) - 1.5, max(ay, by) + 1.5

        # 1. Tree trunks & large circular props
        for co in self.circles:
            cx, cy = float(co["x"]), float(co["y"])
            if cx < min_x or cx > max_x or cy < min_y or cy > max_y:
                continue
            rad = float(co.get("radius", 0.35))
            occ_r = max(0.22, rad * 0.65)
            d, px, py = closest_point_on_segment((cx, cy), a, b)
            if d < occ_r:
                if math.hypot(px - bx, py - by) > 0.35 and math.hypot(px - ax, py - ay) > 0.35:
                    return False

        # 2. Solid boxes (bin hubs, benches, fences)
        steps = max(3, int(math.ceil(dist / 0.85)))
        for bo in self.boxes:
            ox, oy = float(bo["x"]), float(bo["y"])
            hx, hy = float(bo["half_x"]), float(bo["half_y"])
            rad_bb = math.hypot(hx, hy) + 0.1
            if ox + rad_bb < min_x or ox - rad_bb > max_x or oy + rad_bb < min_y or oy - rad_bb > max_y:
                continue
            yaw = float(bo["yaw"])
            for k in range(1, steps):
                t = k / steps
                sx = ax + t * (bx - ax)
                sy = ay + t * (by - ay)
                if point_in_obb((sx, sy), ox, oy, hx, hy, yaw, margin=0.05):
                    return False

        # 3. Buildings & solid fenced polygons (e.g., Humphry's Cafe)
        for po in self.polygons:
            if po.get("type") not in ("building", "playground", "fence"):
                continue
            poly = po["polygon"]
            for k in range(1, steps):
                t = k / steps
                sx = ax + t * (bx - ax)
                sy = ay + t * (by - ay)
                if point_in_polygon((sx, sy), poly):
                    return False

        return True

    def generate_distributed_patrol_routes(
        self,
        num_robots: int,
        spawn_specs: Sequence[Tuple[str, Tuple[float, float, float], float]],
        footpaths: Sequence[Sequence[Point2D]] = (),
    ) -> List[List[Point2D]]:
        """
        Generates `num_robots` spatially partitioned, non-overlapping patrol routes
        combining real OSM footpaths, lakeside promenade points, and open meadow /
        woodland sweep waypoints so all N >= 5 robots spread across Highams Park
        and sweep their camera FOVs without bunching up.
        """
        candidates: List[Point2D] = []
        for path in footpaths:
            for pt in path[::2]:
                wx, wy = float(pt[0]), float(pt[1])
                if -95.0 <= wx <= 255.0 and -365.0 <= wy <= 90.0:
                    if not self.is_point_blocked(wx, wy, robot_radius=0.85, lake_buffer=2.2):
                        if self.world_to_grid(wx, wy) in self.reachable:
                            candidates.append((wx, wy))

        if self.reachable:
            for ix, iy in sorted(self.reachable)[::7]:
                wx, wy = self.grid_to_world(ix, iy)
                if -95.0 <= wx <= 250.0 and -365.0 <= wy <= 90.0:
                    if not self.is_point_blocked(wx, wy, robot_radius=0.85, lake_buffer=2.2):
                        candidates.append((wx, wy))

        spaced: List[Point2D] = []
        for pt in candidates:
            if all(math.hypot(pt[0] - q[0], pt[1] - q[1]) >= 14.0 for q in spaced):
                spaced.append(pt)

        if not spaced:
            spaced = [
                (20.0, -325.0), (-55.0, -295.0), (55.0, -225.0),
                (130.0, -140.0), (205.0, -120.0), (90.0, 25.0),
            ]

        cx = sum(p[0] for p in spaced) / len(spaced)
        cy = sum(p[1] for p in spaced) / len(spaced)

        anchors: List[Point2D] = []
        if len(spawn_specs) >= num_robots:
            anchors = [(s[1][0], s[1][1]) for s in spawn_specs[:num_robots]]
        else:
            for i in range(num_robots):
                ang = (2.0 * math.pi * i) / max(1, num_robots)
                anchors.append((cx + 85.0 * math.cos(ang), cy + 100.0 * math.sin(ang)))

        sector_pts: List[List[Point2D]] = [[] for _ in range(num_robots)]
        for pt in spaced:
            owner = min(
                range(num_robots),
                key=lambda idx: math.hypot(pt[0] - anchors[idx][0], pt[1] - anchors[idx][1]),
            )
            sector_pts[owner].append(pt)

        routes: List[List[Point2D]] = []
        for idx in range(num_robots):
            pts = sector_pts[idx]
            if len(pts) < 4:
                pts = sorted(
                    spaced,
                    key=lambda p: math.hypot(p[0] - anchors[idx][0], p[1] - anchors[idx][1]),
                )[:8]
            remaining = list(pts)
            ordered: List[Point2D] = []
            cur = anchors[idx]
            max_pts = min(14, len(remaining))
            while remaining and len(ordered) < max_pts:
                nxt_i = min(
                    range(len(remaining)),
                    key=lambda k: math.hypot(remaining[k][0] - cur[0], remaining[k][1] - cur[1]),
                )
                nxt = remaining.pop(nxt_i)
                ordered.append(nxt)
                cur = nxt
            routes.append(ordered)

        return routes

    def resolve_hard_collisions(
        self,
        cand_x: float,
        cand_y: float,
        fellow_positions: Sequence[Point2D] = (),
        robot_radius: Optional[float] = None,
    ) -> Tuple[float, float, Optional[float]]:
        """
        Hard collision solver keeping Spot strictly inside Highams Park, outside
        Highams Park Lake (+buffer), and clear of fences, playgrounds, buildings,
        benches, bin hubs, trees, and fellow Spots.
        """
        r = self.robot_radius if robot_radius is None else robot_radius
        margin = r + 0.45
        rx = max(self.xmin + margin, min(self.xmax - margin, cand_x))
        ry = max(self.ymin + margin, min(self.ymax - margin, cand_y))
        slide_angle: Optional[float] = None

        for _ in range(3):
            # 0. Park perimeter containment (pull back inside nearest park polygon if exterior)
            if self.park_boundary_polygons and not self.is_inside_park(rx, ry, margin=2.0):
                best_d = float("inf")
                best_cx, best_cy = rx, ry
                for poly in self.park_boundary_polygons:
                    d, cx, cy = closest_point_on_polygon_edge((rx, ry), poly)
                    if d < best_d:
                        best_d, best_cx, best_cy = d, cx, cy
                dx, dy = best_cx - rx, best_cy - ry
                norm = max(1e-4, math.hypot(dx, dy))
                rx = best_cx + (dx / norm) * 0.25
                ry = best_cy + (dy / norm) * 0.25
                if slide_angle is None:
                    slide_angle = math.atan2(dx / norm, -dy / norm)

            # 1. Lake polygons (+buffer)
            for poly in self.lake_polygons:
                inside = point_in_polygon((rx, ry), poly)
                d, cx, cy = closest_point_on_polygon_edge((rx, ry), poly)
                if inside or d < self.lake_buffer:
                    dx, dy = (cx - rx, cy - ry) if inside else (rx - cx, ry - cy)
                    norm = max(1e-4, math.hypot(dx, dy))
                    nx, ny = dx / norm, dy / norm
                    rx = cx + nx * (self.lake_buffer + 0.03)
                    ry = cy + ny * (self.lake_buffer + 0.03)
                    if slide_angle is None:
                        slide_angle = math.atan2(nx, -ny)

            # 2. Stream segments
            for st in self.stream_segments:
                d, cx, cy = closest_point_on_segment((rx, ry), st["p0"], st["p1"])
                min_d = st["half_width"] + r
                if d < min_d:
                    dx, dy = rx - cx, ry - cy
                    norm = max(1e-4, math.hypot(dx, dy))
                    nx, ny = dx / norm, dy / norm
                    rx = cx + nx * (min_d + 0.02)
                    ry = cy + ny * (min_d + 0.02)
                    if slide_angle is None:
                        slide_angle = math.atan2(nx, -ny)

            # 3. Static polygons (buildings, sheds, pier, playgrounds)
            for po in self.polygons:
                poly = po["polygon"]
                inside = point_in_polygon((rx, ry), poly)
                d, cx, cy = closest_point_on_polygon_edge((rx, ry), poly)
                if inside or d < r:
                    dx, dy = (cx - rx, cy - ry) if inside else (rx - cx, ry - cy)
                    norm = max(1e-4, math.hypot(dx, dy))
                    nx, ny = dx / norm, dy / norm
                    rx = cx + nx * (r + 0.02)
                    ry = cy + ny * (r + 0.02)
                    if slide_angle is None:
                        slide_angle = math.atan2(nx, -ny)

            # 4. Oriented boxes (fences, benches, bin hubs, bike racks)
            for bo in self.boxes:
                rx, ry, hit = push_out_of_obb(rx, ry, bo["x"], bo["y"], bo["half_x"], bo["half_y"], bo["yaw"], r)
                if hit and slide_angle is None:
                    dx, dy = rx - bo["x"], ry - bo["y"]
                    norm = max(1e-4, math.hypot(dx, dy))
                    slide_angle = math.atan2(dx / norm, -dy / norm)

            # 5. Circular obstacles (tree trunks, cafe tables)
            for co in self.circles:
                dx = rx - co["x"]
                dy = ry - co["y"]
                d = math.hypot(dx, dy)
                min_d = co["radius"] + r
                if d < min_d:
                    norm = max(1e-4, d)
                    nx, ny = dx / norm, dy / norm
                    rx = co["x"] + nx * (min_d + 0.02)
                    ry = co["y"] + ny * (min_d + 0.02)
                    if slide_angle is None:
                        slide_angle = math.atan2(nx, -ny)

            # 6. Fellow robots
            for fx, fy in fellow_positions:
                dx = rx - fx
                dy = ry - fy
                d = math.hypot(dx, dy)
                if d < INTER_ROBOT_RADIUS_M:
                    norm = max(1e-4, d)
                    nx, ny = dx / norm, dy / norm
                    rx = fx + nx * (INTER_ROBOT_RADIUS_M + 0.02)
                    ry = fy + ny * (INTER_ROBOT_RADIUS_M + 0.02)
                    if slide_angle is None:
                        slide_angle = math.atan2(nx, -ny)

            rx = max(self.xmin + margin, min(self.xmax - margin, rx))
            ry = max(self.ymin + margin, min(self.ymax - margin, ry))

        return rx, ry, slide_angle

    def sample_robot_spawns(
        self, num_robots: int, seed: int = 7
    ) -> List[Tuple[str, Tuple[float, float, float], float]]:
        """
        Generates `num_robots` valid, reachable, non-lake, obstacle-free, gentle-slope
        spawn poses `(prefix, (x, y, get_terrain_height(x, y) + 0.464), yaw_deg)`
        distributed cleanly across Highams Park.
        """
        spawns: List[Tuple[str, Tuple[float, float, float], float]] = []
        chosen_xy: List[Point2D] = []
        rng = random.Random(seed)

        span = max(self.xmax - self.xmin, self.ymax - self.ymin)
        if span > 220.0:
            # Dynamically derive full-scale anchors across the open Highams Park meadow & lakeside paths
            mcx, mcy, mnx, mxx, mny, mxy = self._meadow_centroid_and_bounds()
            mw, mh = mxx - mnx, mxy - mny
            anchors: List[Tuple[float, float, float]] = [
                (mcx,              mcy,              165.0),  # spot_0: Central open meadow
                (mnx + 0.12 * mw,  mny + 0.14 * mh,   75.0),  # spot_1: Humphry's Cafe & south meadow
                (mnx + 0.18 * mw,  mny + 0.40 * mh,  110.0),  # spot_2: Mid-west lakeside meadow approach
                (mcx + 0.24 * mw,  mcy - 0.04 * mh,  195.0),  # spot_3: East curving footpath meadow
                (mcx - 0.06 * mw,  mcy + 0.28 * mh,  230.0),  # spot_4: Upper north meadow footpath
                (mcx + 0.12 * mw,  mcy + 0.16 * mh,  210.0),  # spot_5: Northeast ridge meadow
                (mnx + 0.28 * mw,  mny + 0.22 * mh,   60.0),  # spot_6: South-central green lawn
                (mcx + 0.34 * mw,  mcy + 0.04 * mh,  180.0),  # spot_7: Far east meadow corner
                (mnx + 0.12 * mw,  mcy + 0.34 * mh,  260.0),  # spot_8: North-west meadow edge
                (mcx + 0.04 * mw,  mny + 0.34 * mh,  135.0),  # spot_9: Playground approach meadow
            ]
        else:
            anchors = list(PREFERRED_SPAWN_ANCHORS)

        def is_valid_spawn(x: float, y: float, min_sep: float = 4.0) -> bool:
            if self.is_point_blocked(x, y, robot_radius=self.robot_radius + 0.35, lake_buffer=self.lake_buffer + 0.60):
                return False
            cell = self.world_to_grid(x, y)
            if cell not in self.reachable:
                return False
            if _TERRAIN_STATE.grid is not None and _TERRAIN_STATE.slope_deg(x, y) > 16.0:
                return False
            if any(math.hypot(x - ox, y - oy) < min_sep for ox, oy in chosen_xy):
                return False
            return True

        for idx in range(min(num_robots, len(anchors))):
            ax, ay, yaw_deg = anchors[idx]
            placed: Optional[Point2D] = None
            if is_valid_spawn(ax, ay):
                placed = (ax, ay)
            else:
                for rad in (2.5, 5.0, 9.0, 14.0, 22.0):
                    for ang_deg in range(0, 360, 30):
                        cx = ax + rad * math.cos(math.radians(ang_deg))
                        cy = ay + rad * math.sin(math.radians(ang_deg))
                        if is_valid_spawn(cx, cy):
                            placed = (cx, cy)
                            break
                    if placed is not None:
                        break
            if placed is not None:
                chosen_xy.append(placed)
                sz = round(get_terrain_height(placed[0], placed[1]) + SPOT_STANDING_BASE_Z, 4)
                spawns.append((f"spot_{len(spawns)}", (placed[0], placed[1], sz), yaw_deg))

        reachable_list = sorted(self.reachable)
        rng.shuffle(reachable_list)
        min_sep = 8.0 if span > 220.0 else 3.5
        while len(spawns) < num_robots:
            found = False
            for ix, iy in reachable_list:
                wx, wy = self.grid_to_world(ix, iy)
                if is_valid_spawn(wx, wy, min_sep=min_sep):
                    chosen_xy.append((wx, wy))
                    yaw_deg = rng.uniform(0.0, 360.0)
                    sz = round(get_terrain_height(wx, wy) + SPOT_STANDING_BASE_Z, 4)
                    spawns.append((f"spot_{len(spawns)}", (wx, wy, sz), yaw_deg))
                    found = True
                    break
            if not found:
                min_sep = max(1.5, min_sep * 0.70)
                if min_sep <= 1.51 and not found:
                    raise RuntimeError(f"Could not find spawn location for robot #{len(spawns)}")

        return spawns


# ------------------------------------------------------------------------------
# Metadata Loading & MjSpec Multi-Robot Assembly
# ------------------------------------------------------------------------------

def load_park_metadata(
    litter_json: Path = PARK_LITTER_JSON,
    bins_json: Path = PARK_BINS_JSON,
    obstacles_json: Path = PARK_OBSTACLES_JSON,
) -> Tuple[ParkObstacleMap, List[dict], List[dict]]:
    """Loads terrain heightfield, park_obstacles.json, park_bins.json, and park_litter.json."""
    obs_raw = json.loads(obstacles_json.read_text(encoding="utf-8"))
    bins_raw = json.loads(bins_json.read_text(encoding="utf-8"))
    litter_raw = json.loads(litter_json.read_text(encoding="utf-8"))

    base_dir = obstacles_json.parent
    terrain_info = obs_raw.get("terrain", {})
    npy_path = base_dir / terrain_info.get("heightfield_npy", "park_heightfield.npy")
    meta_path = base_dir / terrain_info.get("heightfield_json", "park_heightfield.json")
    load_terrain_heightfield(npy_path=npy_path, meta_path=meta_path, force_reload=True)

    obstacle_map = ParkObstacleMap(obs_raw)

    bins_list: List[dict] = []
    for b in bins_raw:
        bx, by = float(b["x"]), float(b["y"])
        bz = float(b["z"]) if "z" in b else get_terrain_height(bx, by)
        bins_list.append({
            "id": b["id"],
            "code": b["id"],
            "hub": b["hub"],
            "category": b["category"],
            "x": bx,
            "y": by,
            "z": bz,
            "approach_x": float(b.get("approach_x", bx)),
            "approach_y": float(b.get("approach_y", by)),
            "drop_site": b.get("drop_site", f"{b['id']}_drop_site"),
            "collected": 0,
        })

    items_list: List[dict] = []
    for it in litter_raw:
        mesh_stem = it.get("mesh", it["mocap_name"])
        ix, iy = float(it["x"]), float(it["y"])
        iz = float(it["z"]) if "z" in it else (get_terrain_height(ix, iy) + 0.018)
        items_list.append({
            "id": it["id"],
            "mocap_name": it["mocap_name"],
            "mesh": mesh_stem,
            "variant": it["category"],
            "category": it["category"],
            "sub_type": _MESH_LABEL_MAP.get(mesh_stem, mesh_stem.replace("_", " ").title()),
            "x": ix,
            "y": iy,
            "z": iz,
            "home_x": ix,
            "home_y": iy,
            "home_z": iz,
            "state": "FREE",
            "is_collectible": True,
            "inspected_closeup": False,
            "mocap_id": -1,
            "body_id": -1,
        })

    return obstacle_map, bins_list, items_list


def attach_spot_storage_basket(torso_body: mujoco.MjsBody) -> None:
    """
    Attaches a lightweight visual storage basket (floor + 4 walls + rim trim + LiDAR puck)
    directly onto Spot's torso behind the arm mount (`contype=0, conaffinity=0`).
    """
    cx, cy, z_floor = BASKET_CENTER_LOCAL
    hx, hy, wall_hh = BASKET_HALF_EXTENTS
    wall_t = 0.008
    z_wall = z_floor + wall_hh

    dark_rgba = [0.15, 0.17, 0.20, 1.0]
    trim_rgba = [0.88, 0.67, 0.20, 1.0]
    lidar_rgba = [0.06, 0.78, 0.90, 1.0]

    basket_geoms = [
        ("basket_floor", [cx, cy, z_floor], [hx, hy, wall_t], dark_rgba),
        ("basket_wall_front", [cx + hx - wall_t, cy, z_wall], [wall_t, hy, wall_hh], dark_rgba),
        ("basket_wall_back",  [cx - hx + wall_t, cy, z_wall], [wall_t, hy, wall_hh], dark_rgba),
        ("basket_wall_left",  [cx, cy + hy - wall_t, z_wall], [hx, wall_t, wall_hh], dark_rgba),
        ("basket_wall_right", [cx, cy - hy + wall_t, z_wall], [hx, wall_t, wall_hh], dark_rgba),
        ("basket_rim_left",  [cx, cy + hy - wall_t, z_wall + wall_hh], [hx, wall_t * 1.15, 0.009], trim_rgba),
        ("basket_rim_right", [cx, cy - hy + wall_t, z_wall + wall_hh], [hx, wall_t * 1.15, 0.009], trim_rgba),
        ("basket_rim_back",  [cx - hx + wall_t, cy, z_wall + wall_hh], [wall_t * 1.15, hy, 0.009], trim_rgba),
        ("basket_rim_front", [cx + hx - wall_t, cy, z_wall + wall_hh], [wall_t * 1.15, hy, 0.009], trim_rgba),
    ]

    for gname, pos, size, rgba in basket_geoms:
        g = torso_body.add_geom()
        g.name = gname
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = pos
        g.size = size
        g.rgba = rgba
        g.contype = 0
        g.conaffinity = 0
        g.group = 2

    lidar = torso_body.add_geom()
    lidar.name = "lidar_puck"
    lidar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    lidar.pos = [0.11, 0.0, 0.125]
    lidar.size = [0.055, 0.028, 0.0]
    lidar.rgba = lidar_rgba
    lidar.contype = 0
    lidar.conaffinity = 0
    lidar.group = 2

    pitch = math.radians(16.0)
    cp, sp_ang = math.cos(pitch), math.sin(pitch)
    rot_mat = np.array(
        [
            0.0,   sp_ang, -cp,
            -1.0,  0.0,     0.0,
            0.0,   cp,      sp_ang,
        ],
        dtype=np.float64,
    )
    cam_quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(cam_quat, rot_mat)

    front_cam = torso_body.add_camera()
    front_cam.name = "front_cam"
    front_cam.pos = [0.46, 0.0, 0.04]
    front_cam.quat = cam_quat.tolist()
    front_cam.fovy = 68.0
    front_cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_FIXED


def attach_cafe_rest_bay(
    park_spec: mujoco.MjSpec,
    num_robots: int,
) -> List[Tuple[float, float, float]]:
    """
    Creates the Spot Rest & Charging Bay directly behind Humphry's Cafe on
    verified obstacle-free, reachable ground, snapped to 3D terrain elevation,
    plus a dedicated `cafe_rest_bay` MuJoCo camera.
    Returns `(x, y, yaw_deg)` docking slots for each Spot robot.
    """
    cx, cy = CAFE_REST_CENTER_XY
    slots: List[Tuple[float, float, float]] = []
    half_span = 0.5 * (max(1, num_robots) - 1) * CAFE_REST_SLOT_SPACING_M

    bay_body = park_spec.worldbody.add_body()
    bay_body.name = "cafe_spot_rest_bay"
    bay_body.pos = [0.0, 0.0, 0.0]

    for idx in range(num_robots):
        sx = cx - half_span + idx * CAFE_REST_SLOT_SPACING_M
        sy = cy
        sz = get_terrain_height(sx, sy)
        slots.append((sx, sy, CAFE_REST_FACING_YAW_DEG))

        # Individual dark charging mat + glowing cyan charging strips + rear bollard
        pad = bay_body.add_geom()
        pad.name = f"cafe_rest_pad_{idx}"
        pad.type = mujoco.mjtGeom.mjGEOM_BOX
        pad.pos = [sx, sy, sz + 0.015]
        pad.size = [0.75, 0.95, 0.015]
        pad.rgba = [0.16, 0.18, 0.22, 1.0]
        pad.contype = 0
        pad.conaffinity = 0
        pad.group = 2

        strip = bay_body.add_geom()
        strip.name = f"cafe_rest_strip_{idx}"
        strip.type = mujoco.mjtGeom.mjGEOM_BOX
        strip.pos = [sx, sy - 0.78, sz + 0.032]
        strip.size = [0.58, 0.07, 0.008]
        strip.rgba = [0.08, 0.85, 0.95, 1.0]
        strip.contype = 0
        strip.conaffinity = 0
        strip.group = 2

        bollard = bay_body.add_geom()
        bollard.name = f"cafe_rest_bollard_{idx}"
        bollard.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        bollard.pos = [sx, sy - 1.10, sz + 0.28]
        bollard.size = [0.07, 0.28, 0.0]
        bollard.rgba = [0.92, 0.72, 0.16, 1.0]
        bollard.contype = 0
        bollard.conaffinity = 0
        bollard.group = 2

    # Dedicated camera behind Humphry's Cafe framing the Spot Rest & Charging Bay
    cz = get_terrain_height(cx, cy)
    cam = park_spec.worldbody.add_camera()
    cam.name = "cafe_rest_bay"
    cam.pos = [cx - 10.5, cy - 11.0, cz + 6.5]
    # Look toward (cx, cy + 2.0, cz + 0.5)
    look_dir = np.array([10.5, 13.0, -6.0], dtype=np.float64)
    look_dir /= np.linalg.norm(look_dir)
    z_axis = -look_dir
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(world_up, z_axis)
    x_axis /= max(1e-6, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    rot_m = np.array(
        [
            x_axis[0], y_axis[0], z_axis[0],
            x_axis[1], y_axis[1], z_axis[1],
            x_axis[2], y_axis[2], z_axis[2],
        ],
        dtype=np.float64,
    )
    q_cam = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_cam, rot_m)
    cam.quat = q_cam.tolist()
    cam.fovy = 52.0
    return slots


def attach_dynamic_litter_pool(
    park_spec: mujoco.MjSpec,
    items_list: List[dict],
    pool_size: int = DYNAMIC_LITTER_POOL_SIZE,
) -> int:
    """
    Pre-spawns `pool_size` hidden mocap litter bodies reusing the existing GSO
    photorealistic meshes & materials already registered in `park.xml`.
    Pedestrians pull items from this pool (`state == "POOL_HIDDEN"`) when
    dropping fresh litter onto the 3D terrain!
    """
    # Discover unique (mesh_stem, category) pairs present in park_litter.json
    templates: List[Tuple[str, str]] = []
    seen = set()
    for it in items_list:
        key = (it["mesh"], it["category"])
        if key not in seen:
            seen.add(key)
            templates.append(key)
    if not templates:
        return 0

    # Weight common park litter slightly higher (wrappers, cups, bottles, cans)
    weighted_pool: List[Tuple[str, str]] = []
    for stem, cat in templates:
        reps = 2 if any(k in stem for k in ("wrapper", "cup", "bottle", "can")) else 1
        weighted_pool.extend([(stem, cat)] * reps)

    base_idx = len(items_list)
    added = 0
    for i in range(pool_size):
        stem, cat = weighted_pool[i % len(weighted_pool)]
        item_id = f"litter_dyn_{i:02d}"
        body_name = f"dyn_litter_{i:02d}_{stem}"

        body = park_spec.worldbody.add_body()
        body.name = body_name
        body.mocap = True
        body.pos = [0.0, 0.0, -50.0]

        g = body.add_geom()
        g.name = f"geom_{body_name}"
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = f"mesh_litter_{stem}"
        g.material = f"mat_litter_{stem}"
        g.contype = 0
        g.conaffinity = 0

        items_list.append({
            "id": item_id,
            "mocap_name": body_name,
            "mesh": stem,
            "variant": cat,
            "category": cat,
            "sub_type": _MESH_LABEL_MAP.get(stem, stem.replace("_", " ").title()),
            "x": 0.0,
            "y": 0.0,
            "z": -50.0,
            "home_x": 0.0,
            "home_y": 0.0,
            "home_z": -50.0,
            "state": "POOL_HIDDEN",
            "is_dynamic_pool": True,
            "is_collectible": True,
            "inspected_closeup": False,
            "mocap_id": -1,
            "body_id": -1,
        })
        added += 1

    return added


def load_osm_footpaths(
    osm_path: Path = OSM_HIGHAMS_PARK_PATH,
    heightfield_meta_path: Path = PARK_HEIGHTFIELD_JSON,
    park_boundary_polygons: Optional[Sequence[Sequence[Sequence[float]]]] = None,
) -> List[List[Point2D]]:
    """
    Parses real OSM footpath / trail polylines from `mapping data/highams_park.osm`
    using the exact `center_lat`/`center_lon` projection from `park_heightfield.json`,
    clipped to Highams Park's perimeter. Used both for `PATROL_PARK` waypoint routing
    and rendering footpaths on the live dashboard tactical minimap.
    """
    if not osm_path.exists() or not heightfield_meta_path.exists():
        return []
    try:
        meta = json.loads(heightfield_meta_path.read_text(encoding="utf-8"))
        center_lat = float(meta["center_lat"])
        center_lon = float(meta["center_lon"])
        xmin, xmax = float(meta.get("xmin", -315.0)), float(meta.get("xmax", 315.0))
        ymin, ymax = float(meta.get("ymin", -502.0)), float(meta.get("ymax", 502.0))
    except Exception:
        return []

    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat))

    try:
        tree = ET.parse(str(osm_path))
        root = tree.getroot()
    except Exception:
        return []

    nodes: Dict[str, Point2D] = {}
    for elem in root.findall("node"):
        nid = elem.attrib.get("id")
        if not nid:
            continue
        lat = float(elem.attrib["lat"])
        lon = float(elem.attrib["lon"])
        wx = (lon - center_lon) * m_per_deg_lon
        wy = (lat - center_lat) * m_per_deg_lat
        nodes[nid] = (round(wx, 2), round(wy, 2))

    path_types = {"footway", "path", "bridleway", "cycleway", "track", "pedestrian", "steps"}
    footpaths: List[List[Point2D]] = []
    for way in root.findall("way"):
        tags = {t.attrib.get("k", ""): t.attrib.get("v", "") for t in way.findall("tag")}
        hw = tags.get("highway", "")
        if hw not in path_types or tags.get("footway") == "crossing":
            continue
        pts: List[Point2D] = []
        for nd in way.findall("nd"):
            ref = nd.attrib.get("ref")
            if ref in nodes:
                wx, wy = nodes[ref]
                if xmin <= wx <= xmax and ymin <= wy <= ymax:
                    pts.append((wx, wy))
        if len(pts) < 2:
            continue
        if park_boundary_polygons:
            inside_any = any(
                point_in_polygon(p, poly)
                for p in pts
                for poly in park_boundary_polygons
            )
            if not inside_any:
                continue
        footpaths.append(pts)

    return footpaths


def build_mujoco_fleet_scene(
    num_robots: int = NUM_ROBOTS,
    park_xml: Path = PARK_XML_PATH,
    spot_arm_xml: Path = SPOT_ARM_XML_PATH,
) -> Tuple[
    mujoco.MjModel,
    mujoco.MjData,
    ParkObstacleMap,
    List[dict],
    List[dict],
    List[Tuple[str, Tuple[float, float, float], float]],
]:
    """
    Dynamically compiles the full-scale 3D-terrain Highams Park scene with
    `num_robots` prefixed copies of Boston Dynamics Spot (`spot_arm.xml`) +
    attached back storage baskets, the Spot Rest Bay behind Humphry's Cafe,
    roaming park visitors (families, couples, loners, gangs), and a dynamic
    GSO litter drop pool via `mujoco.MjSpec`, snapped to `get_terrain_height(x, y)`.
    """
    from pedestrians import attach_pedestrian_crowd_to_spec

    obstacle_map, bins_list, items_list = load_park_metadata()
    spawn_specs = obstacle_map.sample_robot_spawns(num_robots)

    park_spec = mujoco.MjSpec.from_file(str(park_xml.resolve()))
    park_spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    park_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    park_spec.option.impratio = 100.0
    park_spec.visual.map.znear = 0.00025
    park_spec.visual.map.zfar = 12.0

    # Attach Spot Rest & Charging Bay behind Humphry's Cafe + dynamic litter pool + park crowd
    obstacle_map.footpaths = load_osm_footpaths(
        park_boundary_polygons=obstacle_map.park_boundary_polygons
    )
    obstacle_map.patrol_routes = obstacle_map.generate_distributed_patrol_routes(
        num_robots=num_robots,
        spawn_specs=spawn_specs,
        footpaths=obstacle_map.footpaths,
    )
    obstacle_map.cafe_rest_slots = attach_cafe_rest_bay(park_spec, num_robots)
    attach_dynamic_litter_pool(park_spec, items_list, pool_size=DYNAMIC_LITTER_POOL_SIZE)
    obstacle_map.pedestrian_specs = attach_pedestrian_crowd_to_spec(park_spec, obstacle_map)

    spot_xml_resolved = str(spot_arm_xml.resolve())

    for i, (robot_id, _, _) in enumerate(spawn_specs):
        prefix = f"{robot_id}_"
        sp = mujoco.MjSpec.from_file(spot_xml_resolved)
        for k in list(sp.keys):
            sp.delete(k)

        torso = sp.body("body")
        attach_spot_storage_basket(torso)

        frame = park_spec.worldbody.add_frame()
        frame.name = f"{robot_id}_frame"
        frame.attach_body(torso, prefix, "")

    model = park_spec.compile()
    data = mujoco.MjData(model)

    for robot_id, (sx, sy, sz), yaw_deg in spawn_specs:
        prefix = f"{robot_id}_"
        fj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}freejoint")
        qadr = model.jnt_qposadr[fj_id]
        yaw_rad = math.radians(yaw_deg)
        data.qpos[qadr : qadr + 3] = [sx, sy, sz]
        data.qpos[qadr + 3 : qadr + 7] = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]

        for jname, val in {**SPOT_HOME_LEGS, **SPOT_CRUISE_ARM}.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jname}")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = val

    for item in items_list:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, item["mocap_name"])
        if bid < 0:
            raise ValueError(f"Litter body '{item['mocap_name']}' not found in compiled park model!")
        mid = int(model.body_mocapid[bid])
        if mid < 0:
            raise ValueError(f"Litter body '{item['mocap_name']}' is not mocap='true'!")
        item["body_id"] = bid
        item["mocap_id"] = mid
        data.mocap_pos[mid] = [item["x"], item["y"], item["z"]]

    mujoco.mj_forward(model, data)
    return model, data, obstacle_map, bins_list, items_list, spawn_specs
