#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7.1 / pedestrians.py
Park Visitor Crowd Simulation (Families, Couples, Loners/Joggers, Rowdy Gangs)
with 3D Terrain Following & Dynamic GSO Litter Dropping
================================================================================
Attaches lightweight visual mocap pedestrian figures via `MjSpec` (zero physics
solver overhead) and drives social-group roaming across Highams Park:
  - Families : 2 adults + 1-2 shorter kids strolling together, occasional snacks
  - Couples  : pairs walking side-by-side along park paths & meadows
  - Loners   : solo walkers & faster joggers roaming independently
  - Gangs    : 3-4 hoodie-clad youths hanging out & dropping bursts of litter
               that create dynamic hotspots for the Spot fleet & Gemma-2 backup!
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from environment import ParkObstacleMap, get_terrain_height
from spot_config import get_park_zone

Point2D = Tuple[float, float]


@dataclass
class PedestrianSpec:
    ped_id: str
    group_id: str
    group_type: str  # "family" | "couple" | "loner" | "gang"
    role: str        # "adult" | "child" | "jogger" | "gang_member"
    height_scale: float
    shirt_rgba: Tuple[float, float, float, float]
    pants_rgba: Tuple[float, float, float, float]
    skin_rgba: Tuple[float, float, float, float]
    hair_rgba: Tuple[float, float, float, float]
    formation_offset: Tuple[float, float]  # (forward_m, lateral_m) relative to group leader
    spawn_xy: Point2D
    speed_mps: float


# Curated social-group roster across Highams Park (18 visitors total)
_GROUP_TEMPLATES: Tuple[Dict[str, Any], ...] = (
    # --- 2 Families (7 people: parents + kids) ---
    {
        "group_id": "family_0",
        "group_type": "family",
        "anchor": (42.0, -250.0),
        "speed": 1.05,
        "litter_interval": (42.0, 68.0),
        "litter_burst": (1, 1),
        "members": [
            ("adult", 1.02, (0.18, 0.56, 0.68, 1.0), (0.20, 0.25, 0.36, 1.0), (0.87, 0.72, 0.58, 1.0), (0.22, 0.14, 0.08, 1.0), (0.0, -0.45)),
            ("adult", 0.96, (0.88, 0.42, 0.34, 1.0), (0.22, 0.24, 0.30, 1.0), (0.89, 0.74, 0.60, 1.0), (0.48, 0.32, 0.16, 1.0), (0.0,  0.45)),
            ("child", 0.66, (0.95, 0.76, 0.18, 1.0), (0.24, 0.34, 0.56, 1.0), (0.88, 0.73, 0.59, 1.0), (0.32, 0.20, 0.10, 1.0), (0.65, -0.18)),
            ("child", 0.60, (0.34, 0.78, 0.46, 1.0), (0.26, 0.28, 0.36, 1.0), (0.88, 0.73, 0.59, 1.0), (0.42, 0.26, 0.12, 1.0), (0.55,  0.32)),
        ],
    },
    {
        "group_id": "family_1",
        "group_type": "family",
        "anchor": (128.0, -140.0),
        "speed": 1.02,
        "litter_interval": (46.0, 74.0),
        "litter_burst": (1, 1),
        "members": [
            ("adult", 1.00, (0.26, 0.46, 0.74, 1.0), (0.24, 0.24, 0.26, 1.0), (0.62, 0.44, 0.32, 1.0), (0.10, 0.09, 0.09, 1.0), (0.0, -0.42)),
            ("adult", 0.95, (0.82, 0.36, 0.58, 1.0), (0.22, 0.26, 0.38, 1.0), (0.66, 0.48, 0.35, 1.0), (0.12, 0.10, 0.10, 1.0), (0.0,  0.42)),
            ("child", 0.64, (0.94, 0.54, 0.18, 1.0), (0.25, 0.30, 0.42, 1.0), (0.64, 0.46, 0.34, 1.0), (0.11, 0.10, 0.10, 1.0), (0.60,  0.05)),
        ],
    },
    # --- 2 Couples (4 people walking side-by-side) ---
    {
        "group_id": "couple_0",
        "group_type": "couple",
        "anchor": (-18.0, -295.0),
        "speed": 1.18,
        "litter_interval": (52.0, 82.0),
        "litter_burst": (1, 1),
        "members": [
            ("adult", 1.01, (0.72, 0.22, 0.28, 1.0), (0.18, 0.22, 0.32, 1.0), (0.90, 0.76, 0.64, 1.0), (0.18, 0.12, 0.08, 1.0), (0.0, -0.38)),
            ("adult", 0.95, (0.88, 0.84, 0.74, 1.0), (0.20, 0.28, 0.42, 1.0), (0.91, 0.78, 0.66, 1.0), (0.68, 0.54, 0.28, 1.0), (0.0,  0.38)),
        ],
    },
    {
        "group_id": "couple_1",
        "group_type": "couple",
        "anchor": (95.0, -35.0),
        "speed": 1.15,
        "litter_interval": (55.0, 88.0),
        "litter_burst": (1, 1),
        "members": [
            ("adult", 1.03, (0.28, 0.48, 0.32, 1.0), (0.26, 0.24, 0.20, 1.0), (0.78, 0.60, 0.46, 1.0), (0.14, 0.10, 0.08, 1.0), (0.0, -0.38)),
            ("adult", 0.96, (0.58, 0.44, 0.76, 1.0), (0.18, 0.20, 0.28, 1.0), (0.82, 0.64, 0.50, 1.0), (0.22, 0.14, 0.10, 1.0), (0.0,  0.38)),
        ],
    },
    # --- 3 Loners (2 solo walkers + 1 brisk jogger) ---
    {
        "group_id": "loner_0",
        "group_type": "loner",
        "anchor": (18.0, -342.0),
        "speed": 1.25,
        "litter_interval": (70.0, 110.0),
        "litter_burst": (1, 1),
        "members": [
            ("adult", 1.00, (0.36, 0.52, 0.62, 1.0), (0.24, 0.22, 0.20, 1.0), (0.86, 0.72, 0.60, 1.0), (0.45, 0.42, 0.38, 1.0), (0.0, 0.0)),
        ],
    },
    {
        "group_id": "loner_1",
        "group_type": "loner",
        "anchor": (175.0, -165.0),
        "speed": 1.95,  # Brisk park jogger
        "litter_interval": (85.0, 130.0),
        "litter_burst": (1, 1),
        "members": [
            ("jogger", 0.99, (0.96, 0.38, 0.12, 1.0), (0.14, 0.15, 0.18, 1.0), (0.84, 0.68, 0.54, 1.0), (0.18, 0.12, 0.08, 1.0), (0.0, 0.0)),
        ],
    },
    {
        "group_id": "loner_2",
        "group_type": "loner",
        "anchor": (62.0, 20.0),
        "speed": 1.22,
        "litter_interval": (75.0, 115.0),
        "litter_burst": (1, 1),
        "members": [
            ("adult", 0.97, (0.24, 0.64, 0.54, 1.0), (0.20, 0.24, 0.34, 1.0), (0.56, 0.38, 0.28, 1.0), (0.10, 0.09, 0.09, 1.0), (0.0, 0.0)),
        ],
    },
    # --- 2 Rowdy Gangs (7 members total — frequent litter droppers that create hotspots!) ---
    {
        "group_id": "gang_0",
        "group_type": "gang",
        "anchor": (5.0, -280.0),
        "speed": 1.32,
        "litter_interval": (14.0, 24.0),
        "litter_burst": (1, 2),
        "members": [
            ("gang_member", 1.02, (0.14, 0.14, 0.17, 1.0), (0.12, 0.12, 0.14, 1.0), (0.84, 0.68, 0.56, 1.0), (0.78, 0.12, 0.14, 1.0), ( 0.35,  0.00)),
            ("gang_member", 0.98, (0.68, 0.12, 0.14, 1.0), (0.14, 0.15, 0.18, 1.0), (0.64, 0.46, 0.34, 1.0), (0.10, 0.10, 0.12, 1.0), (-0.30, -0.68)),
            ("gang_member", 1.00, (0.18, 0.20, 0.26, 1.0), (0.12, 0.13, 0.16, 1.0), (0.88, 0.74, 0.60, 1.0), (0.14, 0.12, 0.10, 1.0), (-0.30,  0.68)),
            ("gang_member", 0.96, (0.24, 0.12, 0.28, 1.0), (0.14, 0.14, 0.16, 1.0), (0.76, 0.58, 0.44, 1.0), (0.82, 0.16, 0.16, 1.0), (-0.95,  0.15)),
        ],
    },
    {
        "group_id": "gang_1",
        "group_type": "gang",
        "anchor": (152.0, -92.0),
        "speed": 1.28,
        "litter_interval": (16.0, 26.0),
        "litter_burst": (1, 2),
        "members": [
            ("gang_member", 1.01, (0.16, 0.18, 0.22, 1.0), (0.12, 0.12, 0.15, 1.0), (0.80, 0.64, 0.50, 1.0), (0.12, 0.12, 0.14, 1.0), ( 0.35,  0.00)),
            ("gang_member", 0.99, (0.74, 0.18, 0.14, 1.0), (0.16, 0.16, 0.18, 1.0), (0.58, 0.40, 0.30, 1.0), (0.78, 0.14, 0.14, 1.0), (-0.35, -0.62)),
            ("gang_member", 0.97, (0.15, 0.24, 0.18, 1.0), (0.14, 0.14, 0.16, 1.0), (0.86, 0.70, 0.58, 1.0), (0.14, 0.12, 0.10, 1.0), (-0.35,  0.62)),
        ],
    },
)


def _find_free_point_near(
    obstacle_map: ParkObstacleMap,
    ax: float,
    ay: float,
    rng: random.Random,
) -> Point2D:
    """Snap an anchor `(ax, ay)` onto a nearby obstacle-free reachable cell."""
    if (
        not obstacle_map.is_point_blocked(ax, ay, robot_radius=0.75, lake_buffer=2.2)
        and obstacle_map.world_to_grid(ax, ay) in obstacle_map.reachable
    ):
        return (ax, ay)
    for rad in (3.0, 7.0, 14.0, 25.0, 40.0):
        for ang in range(0, 360, 30):
            cx = ax + rad * math.cos(math.radians(ang))
            cy = ay + rad * math.sin(math.radians(ang))
            if (
                not obstacle_map.is_point_blocked(cx, cy, robot_radius=0.75, lake_buffer=2.2)
                and obstacle_map.world_to_grid(cx, cy) in obstacle_map.reachable
            ):
                return (cx, cy)
    # Fallback to any reachable cell
    if obstacle_map.reachable:
        ix, iy = rng.choice(sorted(obstacle_map.reachable))
        return obstacle_map.grid_to_world(ix, iy)
    return (ax, ay)


def attach_pedestrian_crowd_to_spec(
    park_spec: mujoco.MjSpec,
    obstacle_map: ParkObstacleMap,
    seed: int = 19,
) -> List[PedestrianSpec]:
    """
    Adds stylized, easily recognizable mocap human figures (families, couples,
    loners/joggers, gangs) directly into `park_spec` (`contype=0, conaffinity=0`)
    and returns their `PedestrianSpec` list for runtime roaming & littering.
    """
    rng = random.Random(seed)
    specs: List[PedestrianSpec] = []

    for g_tpl in _GROUP_TEMPLATES:
        gid = g_tpl["group_id"]
        gtype = g_tpl["group_type"]
        ax, ay = g_tpl["anchor"]
        base_x, base_y = _find_free_point_near(obstacle_map, ax, ay, rng)
        speed = float(g_tpl["speed"])

        for m_idx, (role, h_scale, shirt, pants, skin, hair, f_off) in enumerate(g_tpl["members"]):
            ped_id = f"ped_{gid}_{m_idx}"
            sx = base_x + f_off[0]
            sy = base_y + f_off[1]
            sz = get_terrain_height(sx, sy)

            body = park_spec.worldbody.add_body()
            body.name = ped_id
            body.mocap = True
            body.pos = [sx, sy, sz]

            s = float(h_scale)

            def _add_part(
                name: str,
                gtype_mj: int,
                pos: List[float],
                size: List[float],
                rgba: Tuple[float, float, float, float],
            ) -> None:
                gm = body.add_geom()
                gm.name = f"{ped_id}_{name}"
                gm.type = gtype_mj
                gm.pos = pos
                gm.size = size
                gm.rgba = list(rgba)
                gm.contype = 0
                gm.conaffinity = 0
                gm.group = 2

            # Shoes / feet
            shoe_rgba = (0.12, 0.12, 0.14, 1.0)
            _add_part("shoe_l", mujoco.mjtGeom.mjGEOM_BOX, [0.03 * s, 0.10 * s, 0.045 * s], [0.09 * s, 0.055 * s, 0.045 * s], shoe_rgba)
            _add_part("shoe_r", mujoco.mjtGeom.mjGEOM_BOX, [-0.03 * s, -0.10 * s, 0.045 * s], [0.09 * s, 0.055 * s, 0.045 * s], shoe_rgba)

            # Legs (slight natural mid-stride stagger)
            _add_part("leg_l", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.02 * s, 0.10 * s, 0.44 * s], [0.068 * s, 0.35 * s, 0.0], pants)
            _add_part("leg_r", mujoco.mjtGeom.mjGEOM_CAPSULE, [-0.02 * s, -0.10 * s, 0.44 * s], [0.068 * s, 0.35 * s, 0.0], pants)

            # Torso / Jacket / Hoodie
            _add_part("torso", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0, 0.0, 1.10 * s], [0.175 * s, 0.24 * s, 0.0], shirt)

            # Arms
            _add_part("arm_l", mujoco.mjtGeom.mjGEOM_CAPSULE, [-0.02 * s, 0.23 * s, 1.04 * s], [0.052 * s, 0.23 * s, 0.0], shirt)
            _add_part("arm_r", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.02 * s, -0.23 * s, 1.04 * s], [0.052 * s, 0.23 * s, 0.0], shirt)

            # Head
            _add_part("head", mujoco.mjtGeom.mjGEOM_SPHERE, [0.0, 0.0, 1.56 * s], [0.125 * s, 0.0, 0.0], skin)

            # Hair / Hoodie Cap / Beanie (gangs get distinct caps/hoods)
            if role == "gang_member":
                _add_part("cap", mujoco.mjtGeom.mjGEOM_SPHERE, [-0.01 * s, 0.0, 1.62 * s], [0.128 * s, 0.0, 0.0], hair)
                _add_part("brim", mujoco.mjtGeom.mjGEOM_BOX, [0.10 * s, 0.0, 1.60 * s], [0.07 * s, 0.095 * s, 0.018 * s], hair)
                # Small slung backpack on gang members
                _add_part("pack", mujoco.mjtGeom.mjGEOM_BOX, [-0.19 * s, 0.0, 1.12 * s], [0.07 * s, 0.13 * s, 0.18 * s], (0.10, 0.10, 0.12, 1.0))
            else:
                _add_part("hair", mujoco.mjtGeom.mjGEOM_SPHERE, [-0.02 * s, 0.0, 1.61 * s], [0.118 * s, 0.0, 0.0], hair)

            specs.append(
                PedestrianSpec(
                    ped_id=ped_id,
                    group_id=gid,
                    group_type=gtype,
                    role=role,
                    height_scale=s,
                    shirt_rgba=shirt,
                    pants_rgba=pants,
                    skin_rgba=skin,
                    hair_rgba=hair,
                    formation_offset=f_off,
                    spawn_xy=(sx, sy),
                    speed_mps=speed,
                )
            )

    return specs


@dataclass
class _PedestrianAgent:
    spec: PedestrianSpec
    mocap_id: int
    x: float
    y: float
    z: float
    yaw: float
    walk_phase: float = 0.0


@dataclass
class _SocialGroup:
    group_id: str
    group_type: str
    speed: float
    litter_interval: Tuple[float, float]
    litter_burst: Tuple[int, int]
    leader_x: float
    leader_y: float
    leader_yaw: float
    goal_xy: Point2D
    pause_timer: float = 0.0
    litter_timer: float = 20.0
    members: List[_PedestrianAgent] = field(default_factory=list)


class ParkPedestrianCrowd:
    """
    Drives all social groups (families, couples, loners, gangs) smoothly across
    Highams Park's 3D terrain, avoids the lake & obstacles, and periodically drops
    real textured GSO litter from the pre-compiled dynamic litter pool so Spots
    always have realistic park activity and gang-created litter hotspots!
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        obstacle_map: ParkObstacleMap,
        items_list: List[dict],
        pedestrian_specs: Sequence[PedestrianSpec],
        seed: int = 42,
    ) -> None:
        self.model = model
        self.data = data
        self.obstacle_map = obstacle_map
        self.items = items_list
        self.rng = random.Random(seed)
        self.sim_time_s: float = 0.0
        self.total_dropped_litter: int = 0
        self.recent_drop_events: List[Dict[str, Any]] = []

        # Precompute a rich set of reachable open-park patrol points for crowd roaming
        self._roam_points: List[Point2D] = self._build_roam_waypoints()
        self.groups: List[_SocialGroup] = []
        self.agents: List[_PedestrianAgent] = []

        tpl_by_gid = {t["group_id"]: t for t in _GROUP_TEMPLATES}
        grouped_specs: Dict[str, List[PedestrianSpec]] = {}
        for sp in pedestrian_specs:
            grouped_specs.setdefault(sp.group_id, []).append(sp)

        for gid, sp_list in grouped_specs.items():
            tpl = tpl_by_gid[gid]
            lx = sum(s.spawn_xy[0] for s in sp_list) / len(sp_list)
            ly = sum(s.spawn_xy[1] for s in sp_list) / len(sp_list)
            goal = self._pick_roam_goal(lx, ly, tpl["group_type"])
            init_yaw = math.atan2(goal[1] - ly, goal[0] - lx)

            # Stagger initial litter drop timers (gangs drop early to create lively hotspots!)
            lo, hi = tpl["litter_interval"]
            init_drop = self.rng.uniform(lo * 0.45, hi * 0.90)

            grp = _SocialGroup(
                group_id=gid,
                group_type=tpl["group_type"],
                speed=float(tpl["speed"]),
                litter_interval=(float(lo), float(hi)),
                litter_burst=(int(tpl["litter_burst"][0]), int(tpl["litter_burst"][1])),
                leader_x=lx,
                leader_y=ly,
                leader_yaw=init_yaw,
                goal_xy=goal,
                litter_timer=init_drop,
            )

            for sp in sp_list:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sp.ped_id)
                if bid < 0:
                    continue
                mid = int(model.body_mocapid[bid])
                if mid < 0:
                    continue
                ag = _PedestrianAgent(
                    spec=sp,
                    mocap_id=mid,
                    x=sp.spawn_xy[0],
                    y=sp.spawn_xy[1],
                    z=get_terrain_height(sp.spawn_xy[0], sp.spawn_xy[1]),
                    yaw=init_yaw,
                    walk_phase=self.rng.uniform(0.0, 2.0 * math.pi),
                )
                grp.members.append(ag)
                self.agents.append(ag)

            if grp.members:
                self.groups.append(grp)

        self._write_all_to_mujoco()

    def _build_roam_waypoints(self) -> List[Point2D]:
        """Collects well-distributed obstacle-free reachable waypoints across the park."""
        pts: List[Point2D] = []
        if not self.obstacle_map.reachable:
            return [(80.0, -160.0), (15.0, -320.0), (140.0, -100.0)]

        cells = sorted(self.obstacle_map.reachable)
        # Sample every ~6th cell in the main park area (avoiding far-off wooded corners)
        for ix, iy in cells[::6]:
            wx, wy = self.obstacle_map.grid_to_world(ix, iy)
            if -95.0 <= wx <= 245.0 and -355.0 <= wy <= 85.0:
                if not self.obstacle_map.is_point_blocked(wx, wy, robot_radius=1.0, lake_buffer=2.5):
                    pts.append((wx, wy))
        if not pts:
            for ix, iy in cells[::20]:
                pts.append(self.obstacle_map.grid_to_world(ix, iy))
        return pts

    def _pick_roam_goal(self, cur_x: float, cur_y: float, group_type: str) -> Point2D:
        """Picks a pleasant medium-distance roam target (~28-95m away) inside the park."""
        if not self._roam_points:
            return (cur_x, cur_y)
        best = self.rng.choice(self._roam_points)
        for _ in range(18):
            cand = self.rng.choice(self._roam_points)
            dist = math.hypot(cand[0] - cur_x, cand[1] - cur_y)
            if 22.0 <= dist <= 105.0:
                # Gangs prefer hanging around popular zones (meadow, playground, cafe plaza, lakeside)
                if group_type == "gang" and -60.0 <= cand[0] <= 210.0 and -345.0 <= cand[1] <= 40.0:
                    return cand
                best = cand
                if group_type != "gang":
                    return cand
        return best

    def reset(self) -> None:
        self.sim_time_s = 0.0
        self.total_dropped_litter = 0
        self.recent_drop_events.clear()
        for grp in self.groups:
            xs = [ag.spec.spawn_xy[0] for ag in grp.members]
            ys = [ag.spec.spawn_xy[1] for ag in grp.members]
            grp.leader_x = sum(xs) / len(xs)
            grp.leader_y = sum(ys) / len(ys)
            grp.goal_xy = self._pick_roam_goal(grp.leader_x, grp.leader_y, grp.group_type)
            grp.leader_yaw = math.atan2(grp.goal_xy[1] - grp.leader_y, grp.goal_xy[0] - grp.leader_x)
            grp.pause_timer = 0.0
            lo, hi = grp.litter_interval
            grp.litter_timer = self.rng.uniform(lo * 0.45, hi * 0.90)
            for ag in grp.members:
                ag.x = ag.spec.spawn_xy[0]
                ag.y = ag.spec.spawn_xy[1]
                ag.z = get_terrain_height(ag.x, ag.y)
                ag.yaw = grp.leader_yaw
        self._write_all_to_mujoco()

    def _is_grid_free(self, x: float, y: float) -> bool:
        """O(1) precomputed occupancy grid lookup so 21+ visitors cost <0.1ms/frame."""
        ix, iy = self.obstacle_map.world_to_grid(x, y)
        return not bool(self.obstacle_map.grid[ix, iy])

    def _acquire_drop_item(self, group_type: str = "gang") -> Optional[dict]:
        """Pulls an unused item from the pre-compiled dynamic litter pool (or recycles binned)."""
        pool = [it for it in self.items if it["state"] == "POOL_HIDDEN"]
        if not pool:
            pool = [it for it in self.items if it["state"] == "BINNED"]
        if not pool:
            return None
        # Families/couples/loners mostly drop casual snacks/cups/bottles; gangs drop anything!
        if group_type != "gang":
            casual = [it for it in pool if it["category"] != "HAZARDOUS"]
            if casual:
                return self.rng.choice(casual)
        return self.rng.choice(pool)

    def _drop_litter_by_group(self, grp: _SocialGroup) -> List[dict]:
        """Drops 1-2 litter items onto the 3D terrain behind a member of `grp`."""
        dropped: List[dict] = []
        n_items = self.rng.randint(grp.litter_burst[0], grp.litter_burst[1])
        for _ in range(n_items):
            dropper = self.rng.choice(grp.members)
            # Place item ~0.7-1.8m behind/beside the pedestrian on clear reachable grass
            ang = dropper.yaw + math.pi + self.rng.uniform(-0.8, 0.8)
            rad = self.rng.uniform(0.75, 1.85)
            dx = dropper.x + math.cos(ang) * rad
            dy = dropper.y + math.sin(ang) * rad

            # Never drop litter in the lake, outside the park, or behind the cafe rest bay
            if (
                self.obstacle_map.is_point_blocked(dx, dy, robot_radius=0.80, lake_buffer=2.6)
                or self.obstacle_map.world_to_grid(dx, dy) not in self.obstacle_map.reachable
                or (abs(dx - 6.0) < 9.0 and dy < -370.0)
            ):
                continue

            item = self._acquire_drop_item(grp.group_type)
            if item is None:
                break

            dz = get_terrain_height(dx, dy) + 0.018
            item["x"] = float(dx)
            item["y"] = float(dy)
            item["z"] = float(dz)
            item["state"] = "FREE"
            item["is_collectible"] = True
            item["inspected_closeup"] = False
            item["verified_category"] = None
            item["verified_sub_type"] = None
            item["verified_confidence"] = None
            item["verified_bbox"] = None
            item["dropped_by"] = grp.group_id
            item["dropped_at_s"] = round(self.sim_time_s, 1)

            yaw_r = self.rng.uniform(0.0, 2.0 * math.pi)
            self.data.mocap_pos[item["mocap_id"]] = [dx, dy, dz]
            self.data.mocap_quat[item["mocap_id"]] = [
                math.cos(0.5 * yaw_r), 0.0, 0.0, math.sin(0.5 * yaw_r)
            ]

            self.total_dropped_litter += 1
            zone = get_park_zone(dx, dy)
            evt = {
                "sim_time_s": round(self.sim_time_s, 1),
                "group_id": grp.group_id,
                "group_type": grp.group_type,
                "item_id": item["id"],
                "sub_type": item["sub_type"],
                "category": item["category"],
                "zone": zone,
                "x": round(dx, 1),
                "y": round(dy, 1),
            }
            self.recent_drop_events.append(evt)
            if len(self.recent_drop_events) > 12:
                self.recent_drop_events.pop(0)
            dropped.append(item)
            print(
                f"[Pedestrian] {grp.group_id} ({grp.group_type}) dropped "
                f"'{item['sub_type']}' in {zone} at ({dx:.1f}, {dy:.1f})"
            )

        return dropped

    def step(self, dt: float) -> List[dict]:
        """Advances all park visitors by `dt` seconds and returns any newly dropped litter items."""
        self.sim_time_s += dt
        newly_dropped: List[dict] = []

        for grp in self.groups:
            # --- 1. Group roaming & occasional scenic hangout pauses ---
            moving = True
            if grp.pause_timer > 0.0:
                grp.pause_timer -= dt
                moving = False
            else:
                dx = grp.goal_xy[0] - grp.leader_x
                dy = grp.goal_xy[1] - grp.leader_y
                dist = math.hypot(dx, dy)
                if dist < 2.5:
                    # Gangs linger a bit longer (chatting & dropping trash!); joggers keep moving
                    if grp.group_type == "gang":
                        grp.pause_timer = self.rng.uniform(4.0, 9.0)
                    elif grp.group_type in ("family", "couple"):
                        grp.pause_timer = self.rng.uniform(2.0, 5.5)
                    else:
                        grp.pause_timer = self.rng.uniform(0.0, 2.0)
                    grp.goal_xy = self._pick_roam_goal(grp.leader_x, grp.leader_y, grp.group_type)
                    moving = False
                else:
                    desired_yaw = math.atan2(dy, dx)
                    yaw_err = (desired_yaw - grp.leader_yaw + math.pi) % (2.0 * math.pi) - math.pi
                    grp.leader_yaw += max(-1.8 * dt, min(1.8 * dt, yaw_err * 2.6 * dt))

                    cand_x = grp.leader_x + math.cos(grp.leader_yaw) * grp.speed * dt
                    cand_y = grp.leader_y + math.sin(grp.leader_yaw) * grp.speed * dt

                    if self._is_grid_free(cand_x, cand_y):
                        grp.leader_x, grp.leader_y = cand_x, cand_y
                    else:
                        safe_x, safe_y, slide_ang = self.obstacle_map.resolve_hard_collisions(
                            cand_x, cand_y, fellow_positions=()
                        )
                        if slide_ang is not None and math.hypot(safe_x - grp.leader_x, safe_y - grp.leader_y) < grp.speed * dt * 0.25:
                            grp.goal_xy = self._pick_roam_goal(grp.leader_x, grp.leader_y, grp.group_type)
                        else:
                            grp.leader_x, grp.leader_y = safe_x, safe_y

            # --- 2. Update individual group members smoothly into formation ---
            cos_l = math.cos(grp.leader_yaw)
            sin_l = math.sin(grp.leader_yaw)
            for ag in grp.members:
                fx, fy = ag.spec.formation_offset
                target_x = grp.leader_x + fx * cos_l - fy * sin_l
                target_y = grp.leader_y + fx * sin_l + fy * cos_l

                mdx = target_x - ag.x
                mdy = target_y - ag.y
                mdist = math.hypot(mdx, mdy)

                if mdist > 0.12:
                    step_d = min(mdist, grp.speed * 1.25 * dt)
                    nx_p = ag.x + (mdx / mdist) * step_d
                    ny_p = ag.y + (mdy / mdist) * step_d
                    if self._is_grid_free(nx_p, ny_p):
                        ag.x, ag.y = nx_p, ny_p
                    target_yaw = math.atan2(mdy, mdx) if mdist > 0.5 else grp.leader_yaw
                    yerr = (target_yaw - ag.yaw + math.pi) % (2.0 * math.pi) - math.pi
                    ag.yaw += yerr * min(1.0, dt * 4.5)
                    stride_freq = 2.1 if ag.spec.role == "jogger" else (1.75 if ag.spec.role == "child" else 1.45)
                    ag.walk_phase = (ag.walk_phase + dt * stride_freq * 2.0 * math.pi) % (2.0 * math.pi)
                elif moving:
                    ag.walk_phase = (ag.walk_phase + dt * 1.4 * 2.0 * math.pi) % (2.0 * math.pi)

                ag.z = get_terrain_height(ag.x, ag.y)

            # --- 3. Dynamic litter dropping ---
            grp.litter_timer -= dt
            if grp.litter_timer <= 0.0:
                lo, hi = grp.litter_interval
                grp.litter_timer = self.rng.uniform(lo, hi)
                newly_dropped.extend(self._drop_litter_by_group(grp))

        self._write_all_to_mujoco()
        return newly_dropped

    def _write_all_to_mujoco(self) -> None:
        for ag in self.agents:
            bob = abs(math.sin(ag.walk_phase)) * 0.032 * ag.spec.height_scale
            sway_roll = math.sin(ag.walk_phase) * 0.035
            half_y = 0.5 * ag.yaw
            half_r = 0.5 * sway_roll
            cy, sy = math.cos(half_y), math.sin(half_y)
            cr, sr = math.cos(half_r), math.sin(half_r)
            # Combine Z-yaw and gentle X-roll walking sway: q_z * q_x
            qw = cy * cr
            qx = cy * sr
            qy = sy * sr
            qz = sy * cr

            self.data.mocap_pos[ag.mocap_id] = [ag.x, ag.y, ag.z + bob]
            self.data.mocap_quat[ag.mocap_id] = [qw, qx, qy, qz]

    def get_pedestrian_positions(self) -> List[Point2D]:
        return [(ag.x, ag.y) for ag in self.agents]

    def get_zone_crowd_stats(self) -> Dict[str, Dict[str, int]]:
        stats: Dict[str, Dict[str, int]] = {}
        for ag in self.agents:
            z = get_park_zone(ag.x, ag.y)
            if z not in stats:
                stats[z] = {"pedestrians": 0, "gang_members": 0}
            stats[z]["pedestrians"] += 1
            if ag.spec.group_type == "gang":
                stats[z]["gang_members"] += 1
        return stats

    def get_telemetry_summary(self) -> Dict[str, Any]:
        by_type: Dict[str, int] = {"family": 0, "couple": 0, "loner": 0, "gang": 0}
        for ag in self.agents:
            by_type[ag.spec.group_type] = by_type.get(ag.spec.group_type, 0) + 1
        return {
            "total_pedestrians": len(self.agents),
            "groups": len(self.groups),
            "by_type": by_type,
            "total_dropped_litter": self.total_dropped_litter,
            "recent_drops": list(self.recent_drop_events[-5:]),
        }
