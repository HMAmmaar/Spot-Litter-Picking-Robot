#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7.1 / robot.py
MuJoCo 4.0 Spot Robot Controller (Cached Grid A*, Trot Gait, 7-DOF Arm Pickup,
5-Item Visual Back Basket & Multi-Category Bin Sorting State Machine)
================================================================================
"""

from __future__ import annotations

import concurrent.futures
import heapq
import io
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:
    Image = None
    _HAS_PIL = False

from edge_ai import EdgeAI_RoboticsBridge
from environment import (
    ParkObstacleMap,
    SPOT_CRUISE_ARM,
    SPOT_HOME_LEGS,
    SPOT_STANDING_BASE_Z,
)
from spot_config import (
    ASTAR_REPLAN_INTERVAL_S,
    BACKPACK_CAPACITY,
    BASKET_SLOT_OFFSETS,
    CAFE_REST_CENTER_XY,
    CAFE_REST_FACING_YAW_DEG,
    CAFE_REST_MAX_S,
    CAFE_REST_MIN_S,
    CAMERA_FOV_HALF_ANGLE_DEG,
    CAMERA_FOV_RANGE_M,
    INSPECT_TRIGGER_DIST_M,
    PATROL_SWEEP_TIMEOUT_S,
    PATROL_WAYPOINTS_BEFORE_REST,
    WORKSPACE_ROOT,
    get_park_zone,
    get_robot_color,
)

Point2D = Tuple[float, float]

# Standing foot-bottom (x, y) offsets in Spot's torso local frame (all at z = -0.464m)
SPOT_FOOT_LOCAL_XY: Tuple[Tuple[float, float], ...] = (
    ( 0.2664,  0.1658),  # FL
    ( 0.2664, -0.1658),  # FR
    (-0.3293,  0.1658),  # HL
    (-0.3293, -0.1658),  # HR
)

# 7-DOF Spot Arm joint order: (sh0, sh1, el0, el1, wr0, wr1, f1x)
ARM_JOINT_NAMES: Tuple[str, ...] = (
    "arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1", "arm_f1x"
)
LEG_JOINT_NAMES: Tuple[str, ...] = (
    "fl_hx", "fl_hy", "fl_kn",
    "fr_hx", "fr_hy", "fr_kn",
    "hl_hx", "hl_hy", "hl_kn",
    "hr_hx", "hr_hy", "hr_kn",
)

# Expressive 7-DOF Spot Arm Keyframe Poses (radians)
ARM_POSE_CRUISE = np.array([0.0, -2.05, 2.35, 0.0, -0.30, 0.0, 0.00], dtype=np.float64)
ARM_POSE_INSPECT = np.array([0.0, -1.15, 1.55, 0.0, 0.45, 0.0, -0.35], dtype=np.float64)
ARM_POSE_REACH_OPEN = np.array([0.0, 0.22, 0.72, 0.0, 0.62, 0.0, -1.25], dtype=np.float64)
ARM_POSE_GRASP_CLOSED = np.array([0.0, 0.22, 0.72, 0.0, 0.62, 0.0, -0.10], dtype=np.float64)
ARM_POSE_BASKET_HOLD = np.array([0.0, -2.50, 1.50, 0.0, 1.15, 0.0, -0.10], dtype=np.float64)
ARM_POSE_BASKET_OPEN = np.array([0.0, -2.50, 1.50, 0.0, 1.15, 0.0, -0.90], dtype=np.float64)
ARM_POSE_BIN_CARRY = np.array([0.0, -0.58, 0.78, 0.0, 0.42, 0.0, -0.10], dtype=np.float64)
ARM_POSE_BIN_DROP = np.array([0.0, -0.58, 0.78, 0.0, 0.42, 0.0, -1.30], dtype=np.float64)
ARM_POSE_REST = np.array([0.0, -2.35, 2.55, 0.0, -0.45, 0.0, 0.00], dtype=np.float64)


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp_pose(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    s = _smoothstep(alpha)
    return a + (b - a) * s


def _estimate_crop_bbox(rgb: np.ndarray) -> List[float]:
    """
    Computes a real pixel-derived normalized [x1, y1, x2, y2] bounding box (0..1)
    around the central non-grass foreground object inside the 224x224 MuJoCo crop.
    """
    try:
        h, w = rgb.shape[:2]
        # Focus on lower-center ROI where the ground item sits (ignore sky/trees at top)
        y0, y1 = int(h * 0.18), int(h * 0.94)
        x0, x1 = int(w * 0.10), int(w * 0.90)
        roi = rgb[y0:y1, x0:x1].astype(np.float32)
        # Estimate background grass median color from the ROI border pixels
        border = np.concatenate([roi[0, :], roi[-1, :], roi[:, 0], roi[:, -1]], axis=0)
        bg_med = np.median(border, axis=0)
        diff = np.linalg.norm(roi - bg_med, axis=-1)
        mask = diff > 28.0
        ys, xs = np.where(mask)
        if len(xs) >= 30:
            bx1 = max(0.05, (x0 + float(xs.min())) / w - 0.03)
            by1 = max(0.05, (y0 + float(ys.min())) / h - 0.03)
            bx2 = min(0.95, (x0 + float(xs.max())) / w + 0.03)
            by2 = min(0.95, (y0 + float(ys.max())) / h + 0.03)
            if (bx2 - bx1) >= 0.08 and (by2 - by1) >= 0.08:
                return [round(bx1, 3), round(by1, 3), round(bx2, 3), round(by2, 3)]
    except Exception:
        pass
    return [0.28, 0.24, 0.72, 0.78]


def _build_terrain_frame(
    yaw_rad: float, normal: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs an orthonormal right-handed torso frame `(fwd, left, up)` aligned to
    the local 3D terrain surface normal `normal` while preserving heading `yaw_rad`,
    plus its MuJoCo `[w, x, y, z]` unit quaternion.
    """
    up = np.asarray(normal, dtype=np.float64)
    up_norm = float(np.linalg.norm(up))
    if up_norm < 1e-6 or up[2] <= 0.2:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        up = up / up_norm

    raw_fwd = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float64)
    fwd = raw_fwd - float(np.dot(raw_fwd, up)) * up
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-6:
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        fwd = fwd / fwd_norm

    left = np.cross(up, fwd)
    left_norm = float(np.linalg.norm(left))
    if left_norm > 1e-6:
        left = left / left_norm

    rot_mat = np.array(
        [
            fwd[0], left[0], up[0],
            fwd[1], left[1], up[1],
            fwd[2], left[2], up[2],
        ],
        dtype=np.float64,
    )
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot_mat)
    return fwd, left, up, quat


def compute_astar_waypoints(
    start_xy: Point2D,
    goal_xy: Point2D,
    obstacle_map: ParkObstacleMap,
    fellow_positions: Sequence[Point2D] = (),
) -> List[Point2D]:
    """
    Fast 8-connected A* over the precomputed `ParkObstacleMap.grid` with optional
    dynamic fellow-robot avoidance and line-of-sight path smoothing.
    """
    s_cell = obstacle_map.find_nearest_free_cell(*start_xy)
    g_cell = obstacle_map.find_nearest_free_cell(*goal_xy)

    if s_cell == g_cell:
        return [goal_xy]

    # Fast line-of-sight shortcut when no fellow robot is close
    if not fellow_positions and obstacle_map.is_segment_clear(start_xy, goal_xy):
        return [goal_xy]

    grid = obstacle_map.grid
    nx, ny = obstacle_map.nx, obstacle_map.ny

    # Mark temporary blocked cells around fellow robots (radius ~1.0m -> 2 cells)
    dyn_blocked = set()
    if fellow_positions:
        rad_cells = max(1, int(round(1.0 / obstacle_map.resolution)))
        for fx, fy in fellow_positions:
            # Don't block right on top of the goal cell
            if math.hypot(fx - goal_xy[0], fy - goal_xy[1]) < 1.3:
                continue
            fcx, fcy = obstacle_map.world_to_grid(fx, fy)
            for dx in range(-rad_cells, rad_cells + 1):
                for dy in range(-rad_cells, rad_cells + 1):
                    if dx * dx + dy * dy <= rad_cells * rad_cells:
                        c = (fcx + dx, fcy + dy)
                        if c != s_cell and c != g_cell:
                            dyn_blocked.add(c)

    open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, s_cell)]
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {s_cell: 0.0}
    closed = set()

    dirs = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
    )

    best_node = s_cell
    best_h = math.hypot(g_cell[0] - s_cell[0], g_cell[1] - s_cell[1])

    gx, gy = g_cell
    max_expansions = max(4500, min(24000, (nx * ny) // 4))
    for _ in range(max_expansions):
        if not open_heap:
            break
        _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)

        cx, cy = curr
        h = math.hypot(gx - cx, gy - cy)
        if h < best_h:
            best_h = h
            best_node = curr
        if curr == g_cell or h <= 1.1:
            best_node = curr
            break

        cur_g = g_score[curr]
        for dx, dy, step_cost in dirs:
            tx, ty = cx + dx, cy + dy
            if not (0 <= tx < nx and 0 <= ty < ny):
                continue
            if grid[tx, ty]:
                continue
            nxt = (tx, ty)
            if nxt in closed or nxt in dyn_blocked:
                continue
            # Prevent diagonal corner-cutting across static walls/lake
            if dx != 0 and dy != 0 and (grid[cx + dx, cy] or grid[cx, cy + dy]):
                continue
            ng = cur_g + step_cost
            if ng < g_score.get(nxt, 1e18):
                came_from[nxt] = curr
                g_score[nxt] = ng
                # Slight greedy weight (1.15) keeps A* snappy over 90m park distances
                f = ng + 1.15 * math.hypot(gx - tx, gy - ty)
                heapq.heappush(open_heap, (f, nxt))

    # Reconstruct path
    raw_world: List[Point2D] = [goal_xy]
    node = best_node
    while node in came_from:
        raw_world.append(obstacle_map.grid_to_world(*node))
        node = came_from[node]
    raw_world.reverse()

    if len(raw_world) <= 2:
        return raw_world

    # Line-of-sight path smoothing (string-pulling) for natural straight-line walking
    smoothed: List[Point2D] = [raw_world[0]]
    anchor_idx = 0
    while anchor_idx < len(raw_world) - 1:
        furthest = anchor_idx + 1
        # Look ahead up to 16 waypoints
        limit = min(len(raw_world), anchor_idx + 17)
        for test_idx in range(limit - 1, anchor_idx + 1, -1):
            if obstacle_map.is_segment_clear(raw_world[anchor_idx], raw_world[test_idx]):
                furthest = test_idx
                break
        smoothed.append(raw_world[furthest])
        anchor_idx = furthest

    return smoothed


class SpotAutonomousLitterController:
    """
    MuJoCo 4.0 Boston Dynamics Spot Controller:
    - Cached A* navigation strictly avoiding Highams Park Lake & static obstacles.
    - Expressive diagonal-pair trotting gait & 7-DOF articulated arm pickup/drop.
    - Real 224x224 MuJoCo close-up camera capture + async Modal PaliGemma vision.
    - 5-item visual backpack: picked litter rides inside Spot's back basket until
      full (`BACKPACK_CAPACITY = 5`) or no more free litter remains, then Spot
      routes to the nearest matching bin(s) to sort & deposit each item.
    """

    # Shared 224x224 offscreen MuJoCo renderer per compiled MjModel + debug crop counter
    _VISION_RENDERERS: Dict[int, Optional[mujoco.Renderer]] = {}
    _DEBUG_CROPS_SAVED: int = 0
    _MAX_DEBUG_CROPS: int = 10
    _DEBUG_CROPS_DIR: Path = WORKSPACE_ROOT / "debug_crops"

    @classmethod
    def _get_vision_renderer(cls, model: mujoco.MjModel) -> Optional[mujoco.Renderer]:
        key = id(model)
        if key not in cls._VISION_RENDERERS:
            try:
                cls._VISION_RENDERERS[key] = mujoco.Renderer(model, height=224, width=224)
            except Exception as exc:
                print(f"[SpotVisionCamera] Could not create 224x224 MuJoCo Renderer: {exc}")
                cls._VISION_RENDERERS[key] = None
        return cls._VISION_RENDERERS[key]

    @classmethod
    def _close_vision_renderer(cls, model: mujoco.MjModel) -> None:
        key = id(model)
        r = cls._VISION_RENDERERS.pop(key, None)
        if r is not None:
            try:
                r.close()
            except Exception:
                pass

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        robot_id: str,
        spawn_xyz: Tuple[float, float, float],
        spawn_yaw_deg: float,
        obstacle_map: ParkObstacleMap,
        bins_list: List[dict],
        items_list: List[dict],
        edge_ai_bridge: EdgeAI_RoboticsBridge,
        fleet_controllers: Optional[List["SpotAutonomousLitterController"]] = None,
        cafe_rest_slot: Optional[Tuple[float, float, float]] = None,
        patrol_route: Optional[Sequence[Point2D]] = None,
        color_hex: Optional[str] = None,
    ) -> None:
        self.model = model
        self.data = data
        self.robot_id = robot_id
        self.prefix = f"{robot_id}_"
        self.spawn_xyz = spawn_xyz
        self.spawn_yaw_deg = spawn_yaw_deg
        self.obstacle_map = obstacle_map
        self.bins = bins_list
        self.items = items_list
        self.edge_ai_bridge = edge_ai_bridge
        self.fleet_controllers = fleet_controllers if fleet_controllers is not None else []
        self._is_shutdown = False
        self.cafe_rest_slot: Tuple[float, float, float] = (
            cafe_rest_slot
            if cafe_rest_slot is not None
            else (CAFE_REST_CENTER_XY[0], CAFE_REST_CENTER_XY[1], CAFE_REST_FACING_YAW_DEG)
        )
        self.patrol_route: List[Point2D] = list(patrol_route) if patrol_route else [
            (25.0, -320.0), (-42.0, -285.0), (55.0, -215.0),
            (135.0, -135.0), (195.0, -105.0), (88.0, 28.0),
        ]

        # Resolve MuJoCo IDs once at init for O(1) per-frame updates
        fj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}freejoint")
        self.root_qpos_adr: int = int(model.jnt_qposadr[fj_id])
        self.body_id: int = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{self.prefix}body"))
        self.finger_body_id: int = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{self.prefix}arm_link_fngr")
        )

        self.leg_qpos_adrs: Dict[str, int] = {}
        for jn in LEG_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}{jn}")
            self.leg_qpos_adrs[jn] = int(model.jnt_qposadr[jid])

        self.arm_qpos_adrs: List[int] = []
        for jn in ARM_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.prefix}{jn}")
            self.arm_qpos_adrs.append(int(model.jnt_qposadr[jid]))

        # Pose & Gait State (full 3D terrain following)
        self.pos_x: float = float(spawn_xyz[0])
        self.pos_y: float = float(spawn_xyz[1])
        self.pos_z: float = float(obstacle_map.get_terrain_height(self.pos_x, self.pos_y))
        self.base_z: float = self.pos_z + SPOT_STANDING_BASE_Z
        self.yaw_rad: float = math.radians(spawn_yaw_deg)
        self.terrain_normal: np.ndarray = np.array(
            obstacle_map.get_terrain_normal(self.pos_x, self.pos_y), dtype=np.float64
        )
        self.gait_phase: float = 0.0
        # Physical forward camera optical FOV frustum (strict Fog-of-War discovery!)
        self.fov_range_m: float = CAMERA_FOV_RANGE_M
        self.fov_half_angle_deg: float = CAMERA_FOV_HALF_ANGLE_DEG
        self.fov_half_angle_rad: float = math.radians(CAMERA_FOV_HALF_ANGLE_DEG)
        self.sensor_range_m: float = CAMERA_FOV_RANGE_M

        # Locomotion tuning (brisk, natural Spot trot across 90m park)
        self.max_vx: float = 2.95
        self.max_wz: float = 2.60
        self.gait_freq: float = 2.75

        # Cached A* state (replans every ~0.5s for 60 FPS fleet scaling)
        self.astar_path: List[Point2D] = []
        self._astar_goal: Optional[Point2D] = None
        self._astar_replan_timer: float = ASTAR_REPLAN_INTERVAL_S
        self._stuck_timer: float = 0.0
        self._last_progress_xy: Point2D = (self.pos_x, self.pos_y)
        self._escape_timer: float = 0.0
        self._escape_turn_dir: float = 1.0

        # Task & 5-Item Backpack State Machine (starts in PATROL_PARK under strict Fog-of-War)
        self.auto_cleanup: bool = True
        self.task_state: str = "PATROL_PARK"
        self.target_item: Optional[dict] = None
        self.target_bin: dict = self.bins[0]
        self.backpack: List[dict] = []
        self.gripper_held_item: Optional[dict] = None
        self._dropping_item: Optional[dict] = None
        self.state_timer: float = 0.0
        self.total_deposited_in_bin: int = 0

        # Cafe Rest Bay, Autonomous Patrol (`PATROL_PARK`), Backup & Struggle State
        try:
            _idx_num = int(robot_id.split("_")[-1])
        except Exception:
            _idx_num = 0
        self._robot_index: int = _idx_num
        self.color_hex: str = color_hex if color_hex else get_robot_color(_idx_num)
        span_rest = max(1.0, CAFE_REST_MAX_S - CAFE_REST_MIN_S)
        self.rest_duration_s: float = CAFE_REST_MIN_S + ((_idx_num * 3.5) % span_rest)
        self.rest_timer: float = 0.0
        self.rest_crouch_blend: float = 0.0  # 0.0 = standing, 1.0 = crouched resting at cafe
        self.patrol_idx: int = 0
        self.patrol_goal: Optional[Point2D] = self.patrol_route[0] if self.patrol_route else None
        self.patrol_timer: float = 0.0
        self.patrol_waypoints_visited: int = 0
        self._patrol_scan_timer: float = 0.0
        self._patrol_sweep_phase: float = _idx_num * 1.1
        self.needs_patrol_goal: bool = False
        self.is_backup_responder: bool = False
        self.backup_zone: Optional[str] = None
        self.struggle_events: int = 0
        self._struggle_decay_s: float = 0.0
        self.pedestrian_positions: List[Point2D] = []

        # Smoothly tracked arm joint vector
        self.current_arm_q: np.ndarray = ARM_POSE_CRUISE.copy()

        # Latest close-range vision feed payload & async Modal future (ONLY populated after INSPECT_TRASH)
        self.latest_vision_feed: Optional[Dict[str, object]] = None
        self._vision_future: Optional[concurrent.futures.Future] = None
        self._vision_submitted: bool = False
        self._vision_wait_s: float = 0.0
        self._last_crop_bbox: Optional[List[float]] = None

        self._write_pose_to_mujoco(0.0)

    def shutdown(self) -> None:
        self._is_shutdown = True
        if self._vision_future is not None:
            try:
                self._vision_future.cancel()
            except Exception:
                pass
            self._vision_future = None
        self._vision_submitted = False
        self._close_vision_renderer(self.model)

    def reset_to_spawn(self) -> None:
        self.pos_x = float(self.spawn_xyz[0])
        self.pos_y = float(self.spawn_xyz[1])
        self.pos_z = float(self.obstacle_map.get_terrain_height(self.pos_x, self.pos_y))
        self.base_z = self.pos_z + SPOT_STANDING_BASE_Z
        self.yaw_rad = math.radians(self.spawn_yaw_deg)
        self.terrain_normal = np.array(
            self.obstacle_map.get_terrain_normal(self.pos_x, self.pos_y), dtype=np.float64
        )
        self.gait_phase = 0.0
        self.target_item = None
        self.backpack.clear()
        self.gripper_held_item = None
        self._dropping_item = None
        self.astar_path.clear()
        self._astar_goal = None
        if self._vision_future is not None:
            try:
                self._vision_future.cancel()
            except Exception:
                pass
            self._vision_future = None
        self._vision_submitted = False
        self._vision_wait_s = 0.0
        self._last_crop_bbox = None
        self.latest_vision_feed = None
        self.task_state = "PATROL_PARK"
        self.state_timer = 0.0
        self.total_deposited_in_bin = 0
        self.rest_timer = 0.0
        self.rest_crouch_blend = 0.0
        self.patrol_idx = 0
        self.patrol_goal = self.patrol_route[0] if self.patrol_route else None
        self.patrol_timer = 0.0
        self.patrol_waypoints_visited = 0
        self._patrol_scan_timer = 0.0
        self.needs_patrol_goal = False
        self.is_backup_responder = False
        self.backup_zone = None
        self.struggle_events = 0
        self._struggle_decay_s = 0.0
        self.current_arm_q = ARM_POSE_CRUISE.copy()
        self._write_pose_to_mujoco(0.0)

    def is_idle_for_dispatch(self) -> bool:
        return (
            self.auto_cleanup
            and len(self.backpack) < BACKPACK_CAPACITY
            and self.target_item is None
            and self.task_state in ("IDLE_AWAITING_DISPATCH", "PATROL_PARK")
        )

    def is_available_for_backup(self) -> bool:
        """True if Spot is resting at the cafe, heading to rest, patrolling, or idle."""
        return (
            self.auto_cleanup
            and len(self.backpack) < BACKPACK_CAPACITY
            and self.target_item is None
            and self.task_state in (
                "RESTING_AT_CAFE",
                "RETURN_TO_CAFE",
                "PATROL_PARK",
                "IDLE_AWAITING_DISPATCH",
            )
        )

    def assign_target(self, item: dict) -> None:
        self.target_item = item
        self.task_state = "APPROACH_TRASH"
        self.needs_patrol_goal = False
        self.is_backup_responder = False
        self.backup_zone = None
        self._astar_goal = None
        self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S

    def assign_backup_target(self, item: dict, backup_zone: str) -> None:
        """Wakes Spot from cafe rest/patrol and dispatches it urgently as Gemma-2 backup."""
        self.target_item = item
        self.task_state = "APPROACH_TRASH"
        self.needs_patrol_goal = False
        self.rest_timer = 0.0
        self.is_backup_responder = True
        self.backup_zone = backup_zone
        self._astar_goal = None
        self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S

    def enter_patrol_park(self, override_goal: Optional[Point2D] = None) -> None:
        """Enters `PATROL_PARK`, sweeping this robot's distributed park sector."""
        if override_goal is not None:
            self.patrol_goal = override_goal
        elif self.patrol_route:
            self.patrol_goal = self.patrol_route[self.patrol_idx % len(self.patrol_route)]
        self.patrol_timer = 0.0
        self._patrol_scan_timer = 0.0
        self.rest_timer = 0.0
        self.needs_patrol_goal = False
        self.is_backup_responder = False
        self.backup_zone = None
        self.task_state = "PATROL_PARK"
        self._astar_goal = None
        self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S

    def send_to_cafe_rest(self) -> bool:
        """Routes an idle, empty-backpack Spot to rest & recharge behind Humphry's Cafe."""
        if (
            self.auto_cleanup
            and self.task_state in ("IDLE_AWAITING_DISPATCH", "PATROL_PARK")
            and len(self.backpack) == 0
            and self.target_item is None
        ):
            self.task_state = "RETURN_TO_CAFE"
            self.is_backup_responder = False
            self.backup_zone = None
            self.patrol_waypoints_visited = 0
            self.needs_patrol_goal = False
            self._astar_goal = None
            self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S
            return True
        return False

    def start_patrol_check(self, goal_xy: Point2D) -> None:
        """Sends a rested Spot out from the cafe back into `PATROL_PARK`."""
        self.patrol_waypoints_visited = 0
        self.enter_patrol_park(override_goal=goal_xy)

    def trigger_delivery_if_carrying(self) -> bool:
        """If carrying >=1 item and no free litter remains, route to unload the backpack."""
        if (
            self.auto_cleanup
            and self.task_state in ("IDLE_AWAITING_DISPATCH", "PATROL_PARK", "RETURN_TO_CAFE")
            and len(self.backpack) > 0
            and self.target_item is None
        ):
            self.target_bin = self._select_best_bin_for_backpack()
            self.task_state = "DELIVER_TO_BIN"
            self._astar_goal = None
            self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S
            return True
        return False

    def _select_sorting_bin_for_category(self, category: str) -> dict:
        matching = [b for b in self.bins if b["category"] == category]
        candidates = matching if matching else self.bins
        return min(
            candidates,
            key=lambda b: math.hypot(b["approach_x"] - self.pos_x, b["approach_y"] - self.pos_y),
        )

    def _select_best_bin_for_backpack(self) -> dict:
        """Select the nearest bin matching ANY category currently in Spot's backpack."""
        carried_cats = {it["category"] for it in self.backpack}
        matching = [b for b in self.bins if b["category"] in carried_cats]
        candidates = matching if matching else self.bins
        return min(
            candidates,
            key=lambda b: math.hypot(b["approach_x"] - self.pos_x, b["approach_y"] - self.pos_y),
        )

    def scan_camera_fov(self) -> List[dict]:
        """
        Strict Stage-1 Optical Discovery (Fog-of-War):
        Only detects ground-truth MuJoCo items that satisfy ALL three physical camera checks:
          1. Distance: 0.25m <= dist <= fov_range_m (15m)
          2. Horizontal Angle: |bearing - yaw| <= fov_half_angle_rad (+/-45 deg cone)
          3. Line-of-Sight Occlusion: no building, tree trunk, fence, or bin hub blocking
        NEVER leaks ground-truth `category` or `sub_type` before Stage 2 (`INSPECT_TRASH`)!
        """
        # Resting robots behind the cafe have cameras parked/sleeping
        if self.task_state == "RESTING_AT_CAFE":
            return []

        detected: List[dict] = []
        cam_xy = (self.pos_x, self.pos_y)
        max_r = self.fov_range_m
        half_fov = self.fov_half_angle_rad

        for item in self.items:
            if item["state"] != "FREE" or not item["is_collectible"]:
                continue
            ix, iy = float(item["x"]), float(item["y"])
            dx = ix - self.pos_x
            dy = iy - self.pos_y
            dist = math.hypot(dx, dy)
            if dist > max_r:
                continue

            # Forward camera cone check (+/- 45 degrees)
            bearing = math.atan2(dy, dx)
            ang_err = abs((bearing - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi)
            if dist > 1.2 and ang_err > half_fov:
                continue

            # Physical obstacle occlusion check (buildings, fences, bin hubs, trees)
            if not self.obstacle_map.has_optical_line_of_sight(cam_xy, (ix, iy)):
                continue

            is_verified = bool(item.get("inspected_closeup", False))
            if is_verified:
                est_x, est_y = ix, iy
                det_status = "VERIFIED"
                det_cat = item.get("verified_category", "NON_RECYCLABLE")
                det_sub = item.get("verified_sub_type", "Verified Litter")
                det_conf = item.get("verified_confidence")
                det_bbox = item.get("verified_bbox")
            else:
                # Stage 1 rough estimate (deterministic tiny range jitter, zero ground-truth class!)
                h = hash(item["id"])
                jitter = min(0.22, dist * 0.015)
                est_x = ix + (((h & 0xFF) / 127.5) - 1.0) * jitter
                est_y = iy + ((((h >> 8) & 0xFF) / 127.5) - 1.0) * jitter
                det_status = "DETECTED_UNVERIFIED"
                det_cat = "UNVERIFIED"
                det_sub = "Unverified Anomaly"
                det_conf = None
                det_bbox = None

            detected.append({
                "id": item["id"],
                "x": est_x,
                "y": est_y,
                "dist_m": round(dist, 2),
                "status": det_status,
                "variant": det_cat,
                "category": det_cat,
                "sub_type": det_sub,
                "confidence": det_conf,
                "bbox": det_bbox,
                "state": item["state"],
                "is_collectible": item["is_collectible"],
                "inspected_closeup": is_verified,
                "zone": get_park_zone(est_x, est_y),
                "discovered_by": self.robot_id,
                "ref": item,
            })

        return detected

    def collect_local_sensor_report(self) -> dict:
        detected_items = self.scan_camera_fov()

        target_sub = None
        if self.target_item is not None:
            if self.target_item.get("inspected_closeup", False):
                target_sub = self.target_item.get("verified_sub_type", "Verified Litter")
            else:
                target_sub = "Unverified Anomaly (Stage 1)"

        return {
            "robot_id": self.robot_id,
            "pos_x": self.pos_x,
            "pos_y": self.pos_y,
            "yaw_rad": self.yaw_rad,
            "task_state": self.task_state,
            "is_idle": self.is_idle_for_dispatch(),
            "backpack_count": len(self.backpack),
            "backpack_capacity": BACKPACK_CAPACITY,
            "backpack_categories": [it["category"] for it in self.backpack],
            "target_item_id": self.target_item["id"] if self.target_item is not None else None,
            "target_sub_type": target_sub,
            "target_coords": (
                [round(self.target_item["x"], 2), round(self.target_item["y"], 2)]
                if self.target_item is not None
                else None
            ),
            "carried_item_id": self.backpack[0]["id"] if self.backpack else None,
            "carried_sub_type": (
                self.backpack[0].get("verified_sub_type", self.backpack[0]["category"])
                if self.backpack
                else None
            ),
            "target_bin_code": self.target_bin["code"] if self.target_bin is not None else None,
            "total_deposited": self.total_deposited_in_bin,
            "is_backup_responder": self.is_backup_responder,
            "struggle_events": self.struggle_events,
            "detected_pedestrians": [
                (round(px, 1), round(py, 1))
                for px, py in self.pedestrian_positions
                if math.hypot(px - self.pos_x, py - self.pos_y) <= 22.0
            ],
            "detected_items": detected_items,
        }

    def _get_fellow_positions(self) -> List[Point2D]:
        fellows = [(c.pos_x, c.pos_y) for c in self.fleet_controllers if c is not self]
        # Softly yield around nearby park visitors so Spots don't walk through people
        for px, py in self.pedestrian_positions:
            if math.hypot(px - self.pos_x, py - self.pos_y) <= 6.0:
                fellows.append((px, py))
        return fellows

    def _steer_along_cached_astar(
        self, goal_x: float, goal_y: float, stop_dist: float, dt: float
    ) -> Tuple[float, float, float]:
        dist_goal = math.hypot(goal_x - self.pos_x, goal_y - self.pos_y)
        if dist_goal <= stop_dist:
            return 0.0, 0.0, dist_goal

        self._astar_replan_timer += dt
        goal_changed = (
            self._astar_goal is None
            or math.hypot(goal_x - self._astar_goal[0], goal_y - self._astar_goal[1]) > 0.45
        )
        need_replan = (
            goal_changed
            or not self.astar_path
            or self._astar_replan_timer >= ASTAR_REPLAN_INTERVAL_S
        )

        if need_replan:
            self._astar_replan_timer = 0.0
            self._astar_goal = (goal_x, goal_y)
            self.astar_path = compute_astar_waypoints(
                (self.pos_x, self.pos_y),
                (goal_x, goal_y),
                self.obstacle_map,
                fellow_positions=self._get_fellow_positions(),
            )

        # Advance along waypoints as we reach them
        wp_pop_r = max(0.75, self.obstacle_map.resolution * 0.55)
        while len(self.astar_path) > 1 and math.hypot(
            self.astar_path[0][0] - self.pos_x, self.astar_path[0][1] - self.pos_y
        ) < wp_pop_r:
            self.astar_path.pop(0)

        wp_x, wp_y = self.astar_path[0] if self.astar_path else (goal_x, goal_y)
        desired_yaw = math.atan2(wp_y - self.pos_y, wp_x - self.pos_x)
        yaw_err = (desired_yaw - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi

        wz = max(-self.max_wz, min(self.max_wz, yaw_err * 3.0))
        turn_factor = max(0.18, 1.0 - abs(yaw_err) / 1.40)
        slow_near_goal = min(1.0, max(0.38, dist_goal / 1.6))
        vx = self.max_vx * turn_factor * slow_near_goal
        return vx, wz, dist_goal

    def _turn_toward(self, target_x: float, target_y: float) -> Tuple[float, float]:
        desired_yaw = math.atan2(target_y - self.pos_y, target_x - self.pos_x)
        yaw_err = (desired_yaw - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
        wz = max(-self.max_wz * 0.85, min(self.max_wz * 0.85, yaw_err * 3.2))
        return wz, abs(yaw_err)

    def _capture_closeup_png_bytes(self, item: dict) -> Tuple[bytes, Optional[str], List[float]]:
        """
        Renders a real 224x224 RGB frame from Spot's front camera aimed directly at
        the litter item using `mujoco.Renderer`, computes a pixel-derived bounding box,
        encodes to PNG bytes for Modal PaliGemma, and saves the first 10 crops into `debug_crops/`.
        Returns `(png_bytes, base64_jpeg_for_dashboard, normalized_bbox)`.
        """
        renderer = self._get_vision_renderer(self.model)
        if renderer is not None and _HAS_PIL and Image is not None:
            try:
                tx = float(item["x"])
                ty = float(item["y"])
                default_iz = self.obstacle_map.get_terrain_height(tx, ty) + 0.018
                tz = float(item.get("z", default_iz)) + 0.085

                # Spot front camera viewpoint (at Spot's live 3D nose, aimed straight down at litter)
                body_pos = self.data.xpos[self.body_id]
                body_rot = self.data.xmat[self.body_id].reshape(3, 3)
                nose_world = body_pos + body_rot @ np.array([0.46, 0.0, 0.08], dtype=np.float64)
                nose_x, nose_y, nose_z = float(nose_world[0]), float(nose_world[1]), float(nose_world[2])

                dx = tx - nose_x
                dy = ty - nose_y
                dz = nose_z - tz
                horiz = max(0.25, math.hypot(dx, dy))
                dist_3d = math.hypot(horiz, dz)

                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [tx, ty, tz]
                # Keep litter crisply framed in center of 224x224 crop (~0.50m-0.80m)
                cam.distance = max(0.50, min(0.80, dist_3d * 0.65))
                cam.azimuth = math.degrees(math.atan2(dy, dx))
                cam.elevation = -max(22.0, min(42.0, math.degrees(math.atan2(max(0.18, dz), horiz))))

                renderer.update_scene(self.data, camera=cam)
                rgb = renderer.render()
                bbox = _estimate_crop_bbox(rgb)

                img = Image.fromarray(rgb)
                png_buf = io.BytesIO()
                img.save(png_buf, format="PNG")
                png_bytes = png_buf.getvalue()

                # Save first 10 captured crops to debug_crops/ for visual verification
                cls = type(self)
                if cls._DEBUG_CROPS_SAVED < cls._MAX_DEBUG_CROPS:
                    cls._DEBUG_CROPS_DIR.mkdir(parents=True, exist_ok=True)
                    crop_path = cls._DEBUG_CROPS_DIR / (
                        f"crop_{cls._DEBUG_CROPS_SAVED:02d}_{self.robot_id}_{item['id']}.png"
                    )
                    crop_path.write_bytes(png_bytes)
                    cls._DEBUG_CROPS_SAVED += 1

                b64_jpg = self.edge_ai_bridge.encode_image_to_base64_jpeg(img)
                return png_bytes, b64_jpg, bbox
            except Exception as exc:
                print(f"[{self.robot_id}] MuJoCo 224x224 render failed ({exc}); using synthetic frame.")

        # Fallback only if offscreen MuJoCo OpenGL is unavailable
        dist_now = math.hypot(item["x"] - self.pos_x, item["y"] - self.pos_y)
        synth_img = self.edge_ai_bridge.synthesize_local_camera_frame(
            item, robot_id=self.robot_id, dist_m=dist_now
        )
        png_bytes = b""
        if synth_img is not None:
            buf = io.BytesIO()
            synth_img.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        return png_bytes, self.edge_ai_bridge.encode_image_to_base64_jpeg(synth_img), [0.28, 0.24, 0.72, 0.78]

    def step_robot_actuators(self, dt: float) -> None:
        if self._is_shutdown:
            return

        vx, wz = 0.0, 0.0
        target_arm_q = ARM_POSE_CRUISE

        if self.auto_cleanup:
            if self._escape_timer > 0.0:
                self._escape_timer -= dt
                vx = -0.85
                wz = 1.6 * self._escape_turn_dir

            elif self.task_state == "IDLE_AWAITING_DISPATCH":
                vx, wz = 0.0, 0.0
                target_arm_q = ARM_POSE_CRUISE

            elif self.task_state == "RETURN_TO_CAFE":
                rx, ry, r_yaw_deg = self.cafe_rest_slot
                vx, wz, dist = self._steer_along_cached_astar(rx, ry, 0.70, dt)
                if dist <= 0.70:
                    vx = 0.0
                    desired_yaw = math.radians(r_yaw_deg)
                    yaw_err = (desired_yaw - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                    wz = max(-self.max_wz * 0.75, min(self.max_wz * 0.75, yaw_err * 3.0))
                    if abs(yaw_err) < 0.18:
                        wz = 0.0
                        self.task_state = "RESTING_AT_CAFE"
                        self.rest_timer = 0.0
                        print(
                            f"[{self.robot_id}] Parked & resting behind Humphry's Cafe "
                            f"(next patrol check in {self.rest_duration_s:.0f}s)"
                        )

            elif self.task_state == "RESTING_AT_CAFE":
                vx, wz = 0.0, 0.0
                target_arm_q = ARM_POSE_REST
                self.rest_timer += dt
                if self.rest_timer >= self.rest_duration_s:
                    # Wake up from rest to patrol Highams Park for newly dropped litter
                    self.needs_patrol_goal = True
                    self.rest_timer = 0.0

            elif self.task_state == "PATROL_PARK":
                self.patrol_timer += dt
                self._patrol_sweep_phase += dt * 1.15
                if self.patrol_goal is None:
                    if self.patrol_route:
                        self.patrol_goal = self.patrol_route[self.patrol_idx % len(self.patrol_route)]
                    else:
                        self.task_state = "RETURN_TO_CAFE"
                else:
                    if self._patrol_scan_timer > 0.0:
                        # Brief checkpoint sweep: rotate gently left/right to scan +/-45 deg FOV
                        self._patrol_scan_timer -= dt
                        vx = 0.0
                        wz = 1.45 * math.sin(self._patrol_scan_timer * 3.8)
                        if self._patrol_scan_timer <= 0.0:
                            self.patrol_waypoints_visited += 1
                            self.patrol_idx = (self.patrol_idx + 1) % max(1, len(self.patrol_route))
                            self.patrol_timer = 0.0
                            if (
                                self.patrol_waypoints_visited >= PATROL_WAYPOINTS_BEFORE_REST
                                and len(self.backpack) == 0
                            ):
                                self.patrol_waypoints_visited = 0
                                self.patrol_goal = None
                                self.task_state = "RETURN_TO_CAFE"
                                self._astar_goal = None
                                self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S
                                print(
                                    f"[{self.robot_id}] Patrol sweep clear -> returning behind Humphry's Cafe to rest"
                                )
                            else:
                                self.patrol_goal = (
                                    self.patrol_route[self.patrol_idx % len(self.patrol_route)]
                                    if self.patrol_route
                                    else None
                                )
                                self._astar_goal = None
                    else:
                        px, py = self.patrol_goal
                        vx, wz, dist = self._steer_along_cached_astar(px, py, 2.2, dt)
                        # Gentle patrol pace + subtle camera FOV weave to sweep grass & trails
                        vx *= 0.90
                        wz += 0.28 * math.sin(self._patrol_sweep_phase)
                        if dist <= 2.2 or self.patrol_timer >= PATROL_SWEEP_TIMEOUT_S:
                            self._patrol_scan_timer = 1.15
                            self.patrol_timer = 0.0

            elif self.task_state == "APPROACH_TRASH":
                if self.target_item is None or self.target_item["state"] != "FREE":
                    self.target_item = None
                    self.task_state = "IDLE_AWAITING_DISPATCH"
                else:
                    tx, ty = self.target_item["x"], self.target_item["y"]
                    dist = math.hypot(tx - self.pos_x, ty - self.pos_y)

                    if not self.target_item.get("inspected_closeup", False) and dist <= INSPECT_TRIGGER_DIST_M:
                        self.task_state = "INSPECT_TRASH"
                        self.state_timer = 0.0
                        self._vision_future = None
                        self._vision_submitted = False
                        self._vision_wait_s = 0.0
                    elif self.target_item.get("inspected_closeup", False) and dist <= 1.05:
                        # Stand cleanly at arm reach (~0.90m) and face the verified litter item
                        wz, yaw_err_abs = self._turn_toward(tx, ty)
                        if yaw_err_abs < 0.25:
                            self.task_state = "PICKUP_GRASP"
                            self.state_timer = 0.0
                            self.target_item["state"] = "PICKING"
                    else:
                        vx, wz, _ = self._steer_along_cached_astar(tx, ty, 0.90, dt)

            elif self.task_state == "INSPECT_TRASH":
                self.state_timer += dt
                target_arm_q = ARM_POSE_INSPECT
                if self.target_item is None or self.target_item["state"] != "FREE":
                    self.target_item = None
                    self._vision_future = None
                    self._vision_submitted = False
                    self.task_state = "IDLE_AWAITING_DISPATCH"
                else:
                    # Step 1: Turn cleanly to face the unverified anomaly & tilt arm down to capture crop
                    if not self._vision_submitted:
                        wz, yaw_err_abs = self._turn_toward(self.target_item["x"], self.target_item["y"])
                        if yaw_err_abs < 0.22 or self.state_timer >= 0.30:
                            wz = 0.0
                            dist_now = math.hypot(
                                self.target_item["x"] - self.pos_x,
                                self.target_item["y"] - self.pos_y,
                            )
                            png_bytes, crop_b64, crop_bbox = self._capture_closeup_png_bytes(self.target_item)
                            self._last_crop_bbox = crop_bbox
                            self._vision_future = self.edge_ai_bridge.submit_classify_image(
                                image_bytes=png_bytes,
                                candidate=self.target_item,
                                dist_m=dist_now,
                                robot_id=self.robot_id,
                            )
                            self._vision_submitted = True
                            self._vision_wait_s = 0.0
                            # STRICT FOG-OF-WAR: Never display ground-truth label/category before PaliGemma finishes!
                            self.latest_vision_feed = {
                                "robot_id": self.robot_id,
                                "item_id": self.target_item["id"],
                                "sub_type": "Unverified Park Anomaly",
                                "distance_m": round(dist_now, 2),
                                "status": "INSPECTING",
                                "inspected": False,
                                "detected_category": None,
                                "confidence": None,
                                "bbox": None,
                                "should_pick_up": None,
                                "source": f"modal:{self.edge_ai_bridge.vision_model_id}",
                                "image_b64": crop_b64,
                            }
                    else:
                        # Step 2: Stay paused in place while waiting for async Modal Future (zero blocking)
                        vx, wz = 0.0, 0.0
                        prev_wait = self._vision_wait_s
                        self._vision_wait_s += dt
                        if prev_wait < 4.0 <= self._vision_wait_s:
                            print(f"[{self.robot_id}] Waiting for Modal GPU cold start (non-blocking)...")
                        done = self._vision_future is not None and self._vision_future.done()
                        timed_out = self._vision_wait_s >= 120.0

                        if done or timed_out:
                            dist_now = math.hypot(
                                self.target_item["x"] - self.pos_x,
                                self.target_item["y"] - self.pos_y,
                            )
                            if done and self._vision_future is not None:
                                try:
                                    decision = self._vision_future.result()
                                except Exception:
                                    decision = self.edge_ai_bridge.classify_closeup_with_vision_model(
                                        self.target_item,
                                        (self.pos_x, self.pos_y, self.yaw_rad),
                                        dist_now,
                                        False,
                                        robot_id=self.robot_id,
                                    )
                            else:
                                if self._vision_future is not None:
                                    self._vision_future.cancel()
                                decision = self.edge_ai_bridge.classify_closeup_with_vision_model(
                                    self.target_item,
                                    (self.pos_x, self.pos_y, self.yaw_rad),
                                    dist_now,
                                    False,
                                    robot_id=self.robot_id,
                                )

                            self._vision_future = None
                            self._vision_submitted = False
                            bbox = self._last_crop_bbox or [0.28, 0.24, 0.72, 0.78]
                            verified_cat = decision["detected_category"]
                            verified_sub = decision.get("sub_type", verified_cat)
                            verified_conf = round(float(decision.get("confidence", 0.94)), 3)

                            # Stage 2 COMPLETE: Commit PaliGemma verification onto the item & vision feed
                            self.target_item["inspected_closeup"] = True
                            self.target_item["verified_category"] = verified_cat
                            self.target_item["verified_sub_type"] = verified_sub
                            self.target_item["verified_confidence"] = verified_conf
                            self.target_item["verified_bbox"] = bbox

                            self.latest_vision_feed = {
                                "robot_id": self.robot_id,
                                "item_id": self.target_item["id"],
                                "sub_type": verified_sub,
                                "distance_m": round(dist_now, 2),
                                "status": "VERIFIED",
                                "inspected": True,
                                "detected_category": verified_cat,
                                "confidence": verified_conf,
                                "bbox": bbox,
                                "should_pick_up": decision["should_pick_up"],
                                "source": decision["source"],
                                "image_b64": decision.get("image_b64")
                                or (self.latest_vision_feed.get("image_b64") if self.latest_vision_feed else None),
                            }
                            if not decision["should_pick_up"]:
                                self.target_item["state"] = "AVOIDED_OBSTACLE"
                                self.target_item = None
                                self.task_state = "IDLE_AWAITING_DISPATCH"
                            else:
                                self.target_item["category"] = verified_cat
                                self.target_item["variant"] = verified_cat
                                self.task_state = "APPROACH_TRASH"

            elif self.task_state == "PICKUP_GRASP":
                self.state_timer += dt
                if self.target_item is None:
                    self.task_state = "IDLE_AWAITING_DISPATCH"
                else:
                    wz, _ = self._turn_toward(self.target_item["x"], self.target_item["y"])
                    wz *= 0.4  # Gentle alignment while reaching
                    t = self.state_timer
                    # Phase 1 (0.00-0.36s): Reach arm down to ground with open gripper
                    if t < 0.36:
                        target_arm_q = _lerp_pose(ARM_POSE_INSPECT, ARM_POSE_REACH_OPEN, t / 0.36)
                    # Phase 2 (0.36-0.54s): Clamp claw shut around litter item
                    elif t < 0.54:
                        target_arm_q = _lerp_pose(ARM_POSE_REACH_OPEN, ARM_POSE_GRASP_CLOSED, (t - 0.36) / 0.18)
                        if t >= 0.44 and self.gripper_held_item is None:
                            self.gripper_held_item = self.target_item
                    # Phase 3 (0.54-0.96s): Lift & swing item back into Spot's back basket
                    elif t < 0.96:
                        target_arm_q = _lerp_pose(ARM_POSE_GRASP_CLOSED, ARM_POSE_BASKET_HOLD, (t - 0.54) / 0.42)
                    # Phase 4 (0.96-1.12s): Open claw to seat item in basket slot
                    elif t < 1.12:
                        target_arm_q = _lerp_pose(ARM_POSE_BASKET_HOLD, ARM_POSE_BASKET_OPEN, (t - 0.96) / 0.16)
                    else:
                        # Snap picked item into Spot's back basket
                        picked = self.target_item
                        picked["state"] = "CARRIED"
                        self.backpack.append(picked)
                        self.gripper_held_item = None
                        self.target_item = None
                        print(
                            f"[{self.robot_id}] Stowed '{picked['sub_type']}' ({picked['category']}) "
                            f"in backpack [{len(self.backpack)}/{BACKPACK_CAPACITY}]"
                        )
                        if len(self.backpack) >= BACKPACK_CAPACITY:
                            self.target_bin = self._select_best_bin_for_backpack()
                            self.task_state = "DELIVER_TO_BIN"
                            self._astar_goal = None
                            self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S
                        else:
                            self.task_state = "IDLE_AWAITING_DISPATCH"

            elif self.task_state == "DELIVER_TO_BIN":
                if not self.backpack:
                    self.task_state = "IDLE_AWAITING_DISPATCH"
                else:
                    ax, ay = self.target_bin["approach_x"], self.target_bin["approach_y"]
                    vx, wz, dist = self._steer_along_cached_astar(ax, ay, 0.72, dt)
                    if dist <= 0.72:
                        vx = 0.0
                        wz, yaw_err_abs = self._turn_toward(self.target_bin["x"], self.target_bin["y"])
                        if yaw_err_abs < 0.30:
                            self.task_state = "DROP_IN_BIN"
                            self.state_timer = 0.0
                            self._dropping_item = None

            elif self.task_state == "DROP_IN_BIN":
                self.state_timer += dt
                wz, _ = self._turn_toward(self.target_bin["x"], self.target_bin["y"])
                wz *= 0.4

                # Pick the next item in backpack matching this bin's category
                if self._dropping_item is None:
                    match_idx = next(
                        (i for i, it in enumerate(self.backpack) if it["category"] == self.target_bin["category"]),
                        None,
                    )
                    if match_idx is None:
                        if self.backpack:
                            self.target_bin = self._select_best_bin_for_backpack()
                            self.task_state = "DELIVER_TO_BIN"
                            self._astar_goal = None
                            self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S
                        else:
                            self.task_state = "IDLE_AWAITING_DISPATCH"
                    else:
                        self._dropping_item = self.backpack.pop(match_idx)
                        self.state_timer = 0.0

                if self._dropping_item is not None:
                    t = self.state_timer
                    # Phase 1 (0.00-0.28s): Reach arm back to grab item from basket
                    if t < 0.28:
                        target_arm_q = _lerp_pose(ARM_POSE_CRUISE, ARM_POSE_BASKET_HOLD, t / 0.28)
                        if t >= 0.20:
                            self.gripper_held_item = self._dropping_item
                    # Phase 2 (0.28-0.62s): Swing arm forward over sorting bin chute
                    elif t < 0.62:
                        target_arm_q = _lerp_pose(ARM_POSE_BASKET_HOLD, ARM_POSE_BIN_CARRY, (t - 0.28) / 0.34)
                    # Phase 3 (0.62-0.82s): Open claw to deposit item into bin
                    elif t < 0.82:
                        target_arm_q = _lerp_pose(ARM_POSE_BIN_CARRY, ARM_POSE_BIN_DROP, (t - 0.62) / 0.20)
                    else:
                        deposited = self._dropping_item
                        self._dropping_item = None
                        self.gripper_held_item = None
                        deposited["state"] = "BINNED"
                        # Tuck deposited item neatly inside the bin body at its 3D terrain elevation
                        bin_z = float(
                            self.target_bin.get(
                                "z",
                                self.obstacle_map.get_terrain_height(
                                    self.target_bin["x"], self.target_bin["y"]
                                ),
                            )
                        )
                        self.data.mocap_pos[deposited["mocap_id"]] = [
                            self.target_bin["x"],
                            self.target_bin["y"],
                            bin_z + 0.35,
                        ]
                        self.target_bin["collected"] += 1
                        self.total_deposited_in_bin += 1
                        print(
                            f"[{self.robot_id}] Sorted '{deposited['sub_type']}' ({deposited['category']}) "
                            f"-> {self.target_bin['code']} (total={self.total_deposited_in_bin}, "
                            f"remaining in backpack={len(self.backpack)})"
                        )
                        # Check if another item in backpack matches this SAME bin
                        has_same_cat = any(
                            it["category"] == self.target_bin["category"] for it in self.backpack
                        )
                        if has_same_cat:
                            self.state_timer = 0.0
                        elif self.backpack:
                            self.target_bin = self._select_best_bin_for_backpack()
                            self.task_state = "DELIVER_TO_BIN"
                            self._astar_goal = None
                            self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S
                        else:
                            self.task_state = "IDLE_AWAITING_DISPATCH"

        # ----------------------------------------------------------------------
        # Integrate Root Motion + Hard Lake & Obstacle Collision Resolution
        # ----------------------------------------------------------------------
        # Backup responders sprint 15% faster when called by Gemma-2 to help a teammate
        if self.is_backup_responder and self.task_state == "APPROACH_TRASH":
            vx *= 1.15

        # Wait briefly to stand up cleanly before trotting out of cafe crouch
        if self.rest_crouch_blend > 0.25 and self.task_state != "RESTING_AT_CAFE":
            vx = 0.0
            wz = 0.0

        speed_norm = abs(vx) + abs(wz) * 0.35
        if speed_norm > 0.02:
            cos_y, sin_y = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
            # Project forward speed onto horizontal plane based on current slope
            slope_cos = max(0.55, float(self.terrain_normal[2]))
            cand_x = self.pos_x + (vx * slope_cos * cos_y) * dt
            cand_y = self.pos_y + (vx * slope_cos * sin_y) * dt

            safe_x, safe_y, slide_ang = self.obstacle_map.resolve_hard_collisions(
                cand_x, cand_y, fellow_positions=self._get_fellow_positions()
            )
            self.pos_x, self.pos_y = safe_x, safe_y
            if slide_ang is not None and self._escape_timer <= 0.0:
                diff = (slide_ang - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                self.yaw_rad += (1.0 if diff >= 0.0 else -1.0) * 1.4 * dt

            self.yaw_rad = (self.yaw_rad + wz * dt + math.pi) % (2.0 * math.pi) - math.pi
            gait_dir = -1.0 if vx < -0.05 else 1.0
            self.gait_phase = (
                self.gait_phase + gait_dir * dt * self.gait_freq * 2.0 * math.pi
            ) % (2.0 * math.pi)

        # Anti-deadlock progress monitor while navigating (+ struggle counter for Gemma-2 backup)
        if self.task_state in ("APPROACH_TRASH", "DELIVER_TO_BIN", "RETURN_TO_CAFE", "PATROL_PARK") and self._escape_timer <= 0.0:
            self._stuck_timer += dt
            if self._stuck_timer >= 2.2:
                moved = math.hypot(
                    self.pos_x - self._last_progress_xy[0],
                    self.pos_y - self._last_progress_xy[1],
                )
                self._last_progress_xy = (self.pos_x, self.pos_y)
                self._stuck_timer = 0.0
                if moved < 0.35:
                    self._escape_timer = 0.45
                    self._escape_turn_dir = -self._escape_turn_dir
                    self._astar_replan_timer = ASTAR_REPLAN_INTERVAL_S
                    if self.task_state in ("APPROACH_TRASH", "DELIVER_TO_BIN"):
                        self.struggle_events += 1
        else:
            self._stuck_timer = 0.0
            self._last_progress_xy = (self.pos_x, self.pos_y)

        # Slowly decay old struggle events once Spot is moving freely again
        if self.struggle_events > 0:
            self._struggle_decay_s += dt
            if self._struggle_decay_s >= 18.0:
                self._struggle_decay_s = 0.0
                self.struggle_events = max(0, self.struggle_events - 1)

        # Smoothly animate crouch when resting behind Humphry's Cafe (0=stand, 1=sit)
        crouch_target = 1.0 if self.task_state == "RESTING_AT_CAFE" else 0.0
        crouch_rate = 1.6 if crouch_target > self.rest_crouch_blend else 2.8
        if self.rest_crouch_blend < crouch_target:
            self.rest_crouch_blend = min(crouch_target, self.rest_crouch_blend + dt * crouch_rate)
        elif self.rest_crouch_blend > crouch_target:
            self.rest_crouch_blend = max(crouch_target, self.rest_crouch_blend - dt * crouch_rate)

        # Smoothly blend arm toward target keyframe pose
        blend = min(1.0, dt * 10.0)
        self.current_arm_q = self.current_arm_q + (target_arm_q - self.current_arm_q) * blend

        # Write 3D terrain-following root pose, trotting/resting legs, and 7-DOF arm angles
        self._write_pose_to_mujoco(speed_norm, dt=dt)

    def _compute_terrain_aligned_root(self, dt: float) -> Tuple[float, np.ndarray]:
        """
        Queries the 3D terrain heightfield and surface normal beneath Spot's 4 feet
        so Spot climbs hills smoothly, pitches & rolls naturally with the local slope,
        and keeps all 4 foot spheres cleanly grounded without floating or sinking.
        """
        raw_n = np.array(
            self.obstacle_map.get_terrain_normal(self.pos_x, self.pos_y),
            dtype=np.float64,
        )
        if dt <= 0.0:
            self.terrain_normal = raw_n
        else:
            alpha = min(1.0, dt * 10.0)
            blended = self.terrain_normal + (raw_n - self.terrain_normal) * alpha
            n_norm = float(np.linalg.norm(blended))
            self.terrain_normal = blended / n_norm if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0])

        fwd, left, up, quat = _build_terrain_frame(self.yaw_rad, self.terrain_normal)
        nx, ny, nz = float(up[0]), float(up[1]), float(up[2])
        crouch = _smoothstep(self.rest_crouch_blend)
        stand_h = SPOT_STANDING_BASE_Z * (1.0 - 0.36 * crouch)

        # Foot-plane center directly beneath torso along -stand_h * up
        fc_x = self.pos_x - stand_h * nx
        fc_y = self.pos_y - stand_h * ny
        z_center = self.obstacle_map.get_terrain_height(fc_x, fc_y)
        req_center = z_center + stand_h * nz

        # Evaluate required torso Z at all 4 standing foot positions on the local tangent plane
        req_feet: List[float] = []
        for lx, ly in SPOT_FOOT_LOCAL_XY:
            fx = fc_x + float(fwd[0]) * lx + float(left[0]) * ly
            fy = fc_y + float(fwd[1]) * lx + float(left[1]) * ly
            fz = self.obstacle_map.get_terrain_height(fx, fy)
            # World z of foot = torso_z + (fwd_z*lx + left_z*ly - stand_h*nz)
            req_feet.append(fz - (float(fwd[2]) * lx + float(left[2]) * ly) + stand_h * nz)

        mean_req = 0.25 * sum(req_feet)
        max_req = max(req_feet)
        # On planar slopes mean_req == max_req == req_center; on convex crests/dips
        # blending slightly toward max prevents feet or belly from clipping the mesh.
        torso_z = max(req_center, 0.70 * mean_req + 0.30 * max_req)

        self.pos_z = float(self.obstacle_map.get_terrain_height(self.pos_x, self.pos_y))
        self.base_z = torso_z
        return torso_z, quat

    def _write_pose_to_mujoco(self, speed_norm: float, dt: float = 0.0) -> None:
        is_stepping = speed_norm > 0.03
        stride_scale = min(1.0, speed_norm / max(0.5, self.max_vx)) if is_stepping else 0.0

        torso_z, quat = self._compute_terrain_aligned_root(dt)

        # Subtle realistic vertical torso bounce along terrain normal while trotting
        z_bob = torso_z + abs(math.sin(self.gait_phase)) * 0.014 * stride_scale

        q = self.data.qpos
        adr = self.root_qpos_adr
        q[adr] = self.pos_x
        q[adr + 1] = self.pos_y
        q[adr + 2] = z_bob
        q[adr + 3] = float(quat[0])
        q[adr + 4] = float(quat[1])
        q[adr + 5] = float(quat[2])
        q[adr + 6] = float(quat[3])

        # Diagonal-pair trot gait (FL+HR in phase, FR+HL shifted by pi) or cafe rest crouch
        crouch = _smoothstep(self.rest_crouch_blend)
        leg_phases = {
            "fl": 0.0,
            "hr": 0.0,
            "fr": math.pi,
            "hl": math.pi,
        }
        for leg, ph_off in leg_phases.items():
            q[self.leg_qpos_adrs[f"{leg}_hx"]] = 0.0
            if not is_stepping:
                hy = SPOT_HOME_LEGS[f"{leg}_hy"] + 0.38 * crouch
                kn = SPOT_HOME_LEGS[f"{leg}_kn"] - 0.56 * crouch
            else:
                ph = (self.gait_phase + ph_off) % (2.0 * math.pi)
                swing = max(0.0, math.sin(ph))
                stride = math.cos(ph)
                hy = 1.04 - stride * 0.24 * stride_scale - swing * 0.14 * stride_scale
                kn = -1.80 - swing * 0.36 * stride_scale + stride * 0.08 * stride_scale
            q[self.leg_qpos_adrs[f"{leg}_hy"]] = hy
            q[self.leg_qpos_adrs[f"{leg}_kn"]] = kn

        # Write 7-DOF articulated Spot arm & claw angles
        for idx, j_adr in enumerate(self.arm_qpos_adrs):
            q[j_adr] = float(self.current_arm_q[idx])

    def sync_carried_mocap_items(self) -> None:
        """
        Called right after `mujoco.mj_forward(model, data)` so carried litter items
        ride seamlessly inside Spot's back basket (or in Spot's gripper claw during
        pickup/drop animations) using exact world transforms from MuJoCo.
        """
        body_pos = self.data.xpos[self.body_id]
        body_rot = self.data.xmat[self.body_id].reshape(3, 3)
        body_quat = self.data.xquat[self.body_id]

        # 1. Update every item stowed in Spot's 5-slot back basket
        for slot_idx, item in enumerate(self.backpack):
            if slot_idx >= len(BASKET_SLOT_OFFSETS):
                break
            local_off = np.array(BASKET_SLOT_OFFSETS[slot_idx], dtype=np.float64)
            world_pos = body_pos + body_rot @ local_off
            mid = item["mocap_id"]
            self.data.mocap_pos[mid] = world_pos
            self.data.mocap_quat[mid] = body_quat

        # 2. Update item currently held in Spot's claw during pickup / bin drop
        if self.gripper_held_item is not None:
            fngr_pos = self.data.xpos[self.finger_body_id]
            fngr_rot = self.data.xmat[self.finger_body_id].reshape(3, 3)
            # Offset slightly in front of jaw hinge so item sits visibly between fingers
            held_pos = fngr_pos + fngr_rot @ np.array([0.07, 0.0, -0.04], dtype=np.float64)
            mid = self.gripper_held_item["mocap_id"]
            self.data.mocap_pos[mid] = held_pos
            self.data.mocap_quat[mid] = body_quat
