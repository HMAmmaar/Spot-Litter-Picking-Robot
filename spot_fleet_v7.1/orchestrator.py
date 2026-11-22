#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7.1 / orchestrator.py
MuJoCo 4.0 Centralized Fleet Orchestrator (Global Map + Hungarian Optimizer +
Edge AI Strategy + Non-Blocking ZeroMQ PUB Telemetry on tcp://127.0.0.1:5555)
================================================================================
"""

from __future__ import annotations

import base64
import io
import itertools
import math
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:
    Image = None
    _HAS_PIL = False

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

try:
    import zmq
    _HAS_ZMQ = True
except ImportError:
    zmq = None
    _HAS_ZMQ = False

from edge_ai import EdgeAI_RoboticsBridge
from environment import ParkObstacleMap
from pedestrians import ParkPedestrianCrowd
from robot import SpotAutonomousLitterController
from spot_config import (
    BACKPACK_CAPACITY,
    BACKUP_CALL_COOLDOWN_S,
    LIVE_CAMERA_ENABLED,
    LIVE_CAMERA_HEIGHT,
    LIVE_CAMERA_JPEG_QUALITY,
    LIVE_CAMERA_PER_PUBLISH,
    LIVE_CAMERA_WIDTH,
    LLM_STRATEGY_INTERVAL_S,
    STRUGGLE_LOCAL_RADIUS_M,
    STRUGGLE_ZONE_BACKLOG,
    TELEMETRY_PUBLISH_INTERVAL_S,
    ZMQ_TELEMETRY_BIND_ADDRESS,
    ZONE_NAMES,
    get_park_zone,
)


class FleetOrchestrator:
    """
    Centralized Fleet Orchestrator for MuJoCo 4.0:
      1. SENSOR INGESTION: Fuses per-robot reports into `self.global_state`.
      2. EDGE STRATEGY: Queries `EdgeAI_RoboticsBridge.compute_zone_priority_weights()`
         every `LLM_STRATEGY_INTERVAL_S` seconds.
      3. HUNGARIAN OPTIMIZER: Solves weighted distance assignment for idle Spots
         whose backpacks are not yet full, and dispatches carrying robots to bins
         when no free litter remains.
      4. MUJOCO KINEMATICS & BACKPACK SYNC: Steps all Spot controllers, runs
         `mj_forward`, syncs carried mocap litter items into Spot's 5-slot back
         baskets & claws, and updates kinematics cleanly at 60 FPS.
      5. ZEROMQ TELEMETRY: Non-blocking `PUB` broadcast to `dashboard.py` at 15 Hz.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controllers: List[SpotAutonomousLitterController],
        obstacle_map: ParkObstacleMap,
        bins_list: List[dict],
        items_list: List[dict],
        edge_ai_bridge: EdgeAI_RoboticsBridge,
        zmq_bind_address: str = ZMQ_TELEMETRY_BIND_ADDRESS,
        enable_zmq: bool = True,
    ) -> None:
        self.model = model
        self.data = data
        self.controllers = controllers
        self.obstacle_map = obstacle_map
        self.bins = bins_list
        self.items = items_list
        self.edge_ai_bridge = edge_ai_bridge
        self.zmq_bind_address = zmq_bind_address

        self._is_shutdown = False
        self.sim_time_s = 0.0
        self.llm_strategy_interval_s = LLM_STRATEGY_INTERVAL_S
        self.time_since_last_llm_strategy = LLM_STRATEGY_INTERVAL_S
        self._telemetry_accum_s = TELEMETRY_PUBLISH_INTERVAL_S
        self.strategy_source = f"edge-local:{self.edge_ai_bridge.strategy_model_id}"
        self._mission_complete_logged = False

        self.zone_weights: Dict[str, float] = {z: 1.0 for z in ZONE_NAMES}
        self._backup_cooldown_s: float = 0.0
        self.latest_backup_alert: Optional[dict] = None
        self.total_backup_calls: int = 0
        self._patrol_rr_idx: int = 0

        # STRICT FOG-OF-WAR FLEET MAP: starts completely EMPTY at launch!
        # Items ONLY enter `discovered_trash` when physically spotted inside a robot's camera FOV.
        self.discovered_trash: Dict[str, dict] = {}
        self.total_discovered_count: int = 0

        # Derive lake X centerline dynamically so cross-lake penalty works at any park scale
        lake_xs = [p[0] for poly in obstacle_map.lake_polygons for p in poly]
        self._lake_center_x: float = (
            0.5 * (min(lake_xs) + max(lake_xs)) if lake_xs else -25.0
        )

        # Roaming park visitor crowd (families, couples, loners, gangs who drop litter)
        ped_specs = getattr(obstacle_map, "pedestrian_specs", None) or []
        self.pedestrians: Optional[ParkPedestrianCrowd] = (
            ParkPedestrianCrowd(
                model=model,
                data=data,
                obstacle_map=obstacle_map,
                items_list=items_list,
                pedestrian_specs=ped_specs,
            )
            if ped_specs
            else None
        )

        # Park patrol checkpoints for rested Spots leaving Humphry's Cafe to inspect the park
        self._patrol_waypoints: List[Tuple[float, float]] = [
            (25.0, -320.0),    # Cafe plaza & south meadow
            (-42.0, -285.0),   # Lakeside bins & south-west shoreline
            (55.0, -215.0),    # Playground & central lawn
            (135.0, -135.0),   # Central-east rolling meadow
            (195.0, -105.0),   # East ridge footpath
            (88.0, 28.0),      # North meadow & north bins
        ]

        self.global_state: Dict[str, dict] = {
            "robots": {},
            "pedestrians": {},
            "known_trash": {},
            "active_assignments": {},
            "zones": {
                z: {
                    "pedestrians": 0,
                    "gang_members": 0,
                    "trash_items": 0,
                    "struggling_robots": 0,
                }
                for z in ZONE_NAMES
            },
        }

        self.zmq_context = None
        self.zmq_pub_socket = None
        if enable_zmq:
            self._init_zmq_publisher()

        # Offscreen MuJoCo renderer for real-time first-person robot nose-camera feeds
        self._cam_renderer: Optional[mujoco.Renderer] = None
        self._live_cam_b64: Dict[str, str] = {}
        self._cam_rr_idx: int = 0
        if enable_zmq and LIVE_CAMERA_ENABLED and _HAS_PIL:
            self._init_live_camera_renderer()

    def _init_live_camera_renderer(self) -> None:
        try:
            self._cam_renderer = mujoco.Renderer(
                self.model, height=LIVE_CAMERA_HEIGHT, width=LIVE_CAMERA_WIDTH
            )
            print(
                f"[FleetOrchestrator Camera] Live MuJoCo POV streaming enabled "
                f"({LIVE_CAMERA_WIDTH}x{LIVE_CAMERA_HEIGHT} JPEG)"
            )
        except Exception as exc:
            self._cam_renderer = None
            print(f"[FleetOrchestrator Camera] Offscreen renderer unavailable ({exc}); using synthetic fallback.")

    def _render_robot_front_cam_b64(self, robot_id: str) -> Optional[str]:
        if self._cam_renderer is None or Image is None:
            return None
        cam_name = f"{robot_id}_front_cam"
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            return None
        try:
            self._cam_renderer.update_scene(self.data, camera=cam_id)
            rgb = self._cam_renderer.render()
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=LIVE_CAMERA_JPEG_QUALITY)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return None

    def _init_zmq_publisher(self) -> None:
        if not _HAS_ZMQ or zmq is None:
            print("[FleetOrchestrator ZMQ] pyzmq not installed; telemetry disabled.")
            return
        try:
            self.zmq_context = zmq.Context.instance()
            self.zmq_pub_socket = self.zmq_context.socket(zmq.PUB)
            self.zmq_pub_socket.setsockopt(zmq.LINGER, 0)
            self.zmq_pub_socket.setsockopt(zmq.SNDHWM, 2)
            self.zmq_pub_socket.bind(self.zmq_bind_address)
            print(f"[FleetOrchestrator ZMQ] PUB socket bound to {self.zmq_bind_address} (non-blocking)")
        except Exception as exc:
            self.zmq_pub_socket = None
            print(f"[FleetOrchestrator ZMQ] Could not bind PUB socket to {self.zmq_bind_address}: {exc}")

    def shutdown(self) -> None:
        self._is_shutdown = True
        if self._cam_renderer is not None:
            try:
                self._cam_renderer.close()
            except Exception:
                pass
            self._cam_renderer = None
        if self.zmq_pub_socket is not None:
            try:
                self.zmq_pub_socket.close(linger=0)
            except Exception:
                pass
            self.zmq_pub_socket = None
        for ctrl in self.controllers:
            ctrl.shutdown()

    def handle_key(self, keycode: int) -> None:
        """Keyboard handler compatible with `mujoco.viewer.launch_passive(key_callback=...)`."""
        if self._is_shutdown or not self.controllers:
            return
        ch = chr(keycode).upper() if 32 <= keycode < 127 else ""
        if ch == "P":
            new_mode = not self.controllers[0].auto_cleanup
            for ctrl in self.controllers:
                ctrl.auto_cleanup = new_mode
            print(f"[FleetOrchestrator] Fleet mode toggled to: {'AUTONOMOUS' if new_mode else 'HOLD'}")
        elif ch == "R":
            self.reset_mission()

    def reset_mission(self) -> None:
        """Reset all robots, park visitors, Fog-of-War discovery map, and ground-truth scene."""
        self.global_state["active_assignments"].clear()
        self.discovered_trash.clear()
        self.total_discovered_count = 0
        self._mission_complete_logged = False
        self._backup_cooldown_s = 0.0
        self.latest_backup_alert = None
        self.total_backup_calls = 0
        for b in self.bins:
            b["collected"] = 0
        for item in self.items:
            item["x"] = item["home_x"]
            item["y"] = item["home_y"]
            item["z"] = item["home_z"]
            item["state"] = "POOL_HIDDEN" if item.get("is_dynamic_pool") else "FREE"
            item["inspected_closeup"] = False
            item["verified_category"] = None
            item["verified_sub_type"] = None
            item["verified_confidence"] = None
            item["verified_bbox"] = None
            self.data.mocap_pos[item["mocap_id"]] = [item["x"], item["y"], item["z"]]
        if self.pedestrians is not None:
            self.pedestrians.reset()
        for ctrl in self.controllers:
            ctrl.reset_to_spawn()
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        print(
            f"[FleetOrchestrator] Reset all {len(self.controllers)} Spots to PATROL_PARK "
            f"(Fog-of-War fleet map cleared: 0 discovered targets)."
        )

    def gather_sensor_reports(self) -> None:
        """
        Strict Fog-of-War Sensor Fusion:
          - `self.discovered_trash` starts EMPTY at t=0.
          - Items ONLY appear on the fleet map when physically detected inside a
            Spot robot's unobstructed 15m / +/-45 deg optical camera FOV.
          - Stage 1 tags them `DETECTED_UNVERIFIED` with zero ground-truth class info.
          - Stage 2 (`INSPECT_TRASH`) upgrades them to `VERIFIED` ONLY after PaliGemma runs.
        """
        robots_map = {}
        active_assignments = {}

        # Remove picked-up / binned / avoided items from active Fog-of-War map
        stale_ids = [
            tid for tid, info in self.discovered_trash.items()
            if info["ref"]["state"] != "FREE" or not info["ref"]["is_collectible"]
        ]
        for tid in stale_ids:
            self.discovered_trash.pop(tid, None)

        for ctrl in self.controllers:
            report = ctrl.collect_local_sensor_report()
            rid = report["robot_id"]
            robots_map[rid] = {
                **report,
                "zone": get_park_zone(report["pos_x"], report["pos_y"]),
                "controller": ctrl,
            }
            if report["target_item_id"] is not None:
                active_assignments[report["target_item_id"]] = rid

            # Ingest ONLY optical FOV camera detections from this robot
            for t_obs in report["detected_items"]:
                tid = t_obs["id"]
                if tid not in self.discovered_trash:
                    self.total_discovered_count += 1
                    t_obs["discovered_at_s"] = round(self.sim_time_s, 1)
                    self.discovered_trash[tid] = t_obs
                    print(
                        f"[FOV DISCOVERY @ t={self.sim_time_s:.1f}s] {rid} spotted "
                        f"unverified anomaly '{tid}' at ({t_obs['x']:.1f}, {t_obs['y']:.1f}) "
                        f"in {t_obs['zone']} (dist={t_obs['dist_m']:.1f}m, status=DETECTED_UNVERIFIED)"
                    )
                else:
                    # Keep existing pin; upgrade to VERIFIED if Stage 2 inspection finished
                    existing = self.discovered_trash[tid]
                    if t_obs["inspected_closeup"] and existing.get("status") != "VERIFIED":
                        existing.update(t_obs)

        # Also sync Stage 2 verification on any already-discovered pin whose inspection just completed
        for tid, info in self.discovered_trash.items():
            ref = info["ref"]
            if ref.get("inspected_closeup", False) and info.get("status") != "VERIFIED":
                info["status"] = "VERIFIED"
                info["inspected_closeup"] = True
                info["x"] = float(ref["x"])
                info["y"] = float(ref["y"])
                info["category"] = ref.get("verified_category", "NON_RECYCLABLE")
                info["variant"] = info["category"]
                info["sub_type"] = ref.get("verified_sub_type", info["category"])
                info["confidence"] = ref.get("verified_confidence")
                info["bbox"] = ref.get("verified_bbox")
                info["zone"] = get_park_zone(info["x"], info["y"])

        crowd_by_zone = self.pedestrians.get_zone_crowd_stats() if self.pedestrians is not None else {}
        zone_summary = {
            z: {
                "pedestrians": crowd_by_zone.get(z, {}).get("pedestrians", 0),
                "gang_members": crowd_by_zone.get(z, {}).get("gang_members", 0),
                "trash_items": 0,
                "struggling_robots": 0,
            }
            for z in ZONE_NAMES
        }
        # Only count DISCOVERED items on the fleet map (strict Fog-of-War!)
        for t_obs in self.discovered_trash.values():
            z = t_obs["zone"]
            if z in zone_summary:
                zone_summary[z]["trash_items"] += 1

        # Flag zones where a working Spot is struggling / overwhelmed
        for r_info in robots_map.values():
            ctrl = r_info["controller"]
            rz = r_info["zone"]
            if rz not in zone_summary:
                continue
            is_working = ctrl.task_state in ("APPROACH_TRASH", "INSPECT_TRASH", "PICKUP_GRASP", "DELIVER_TO_BIN")
            if is_working and (ctrl.struggle_events > 0 or (len(ctrl.backpack) >= 3 and zone_summary[rz]["trash_items"] >= STRUGGLE_ZONE_BACKLOG)):
                zone_summary[rz]["struggling_robots"] += 1

        self.global_state["robots"] = robots_map
        self.global_state["known_trash"] = dict(self.discovered_trash)
        self.global_state["active_assignments"] = active_assignments
        self.global_state["zones"] = zone_summary
        if self.pedestrians is not None:
            self.global_state["pedestrians"] = self.pedestrians.get_telemetry_summary()

    def update_high_level_llm_strategy(self, dt: float) -> None:
        self.time_since_last_llm_strategy += dt
        if self.time_since_last_llm_strategy < self.llm_strategy_interval_s:
            return
        self.time_since_last_llm_strategy = 0.0

        zone_summary = self.global_state["zones"]
        self.zone_weights, self.strategy_source = self.edge_ai_bridge.compute_zone_priority_weights(
            zone_summary, self.sim_time_s
        )
        summary_str = " | ".join(
            f"{z}: {stats['trash_items']} items -> w={self.zone_weights.get(z, 1.0):.2f}"
            for z, stats in zone_summary.items()
        )
        print(f"[FleetOrchestrator Strategy @ t={self.sim_time_s:.1f}s] {summary_str}")

    @staticmethod
    def _solve_linear_sum_assignment(cost_matrix: np.ndarray) -> Tuple[List[int], List[int]]:
        if _HAS_SCIPY:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            return list(row_ind), list(col_ind)

        num_rows, num_cols = cost_matrix.shape
        if num_rows <= num_cols:
            best_cost = float("inf")
            best_cols: Tuple[int, ...] = tuple(range(num_rows))
            for cols in itertools.permutations(range(num_cols), num_rows):
                c = sum(float(cost_matrix[r, cols[r]]) for r in range(num_rows))
                if c < best_cost:
                    best_cost = c
                    best_cols = cols
            return list(range(num_rows)), list(best_cols)
        best_cost = float("inf")
        best_rows: Tuple[int, ...] = tuple(range(num_cols))
        for rows in itertools.permutations(range(num_rows), num_cols):
            c = sum(float(cost_matrix[rows[col], col]) for col in range(num_cols))
            if c < best_cost:
                best_cost = c
                best_rows = rows
        return list(best_rows), list(range(num_cols))

    def _pick_patrol_waypoint(self, ctrl: SpotAutonomousLitterController) -> Tuple[float, float]:
        """Selects an obstacle-free patrol checkpoint, prioritizing gang/crowd activity."""
        if self.pedestrians is not None:
            gang_groups = [g for g in self.pedestrians.groups if g.group_type == "gang"]
            if gang_groups:
                target_g = gang_groups[self._patrol_rr_idx % len(gang_groups)]
                self._patrol_rr_idx += 1
                gx, gy = target_g.leader_x, target_g.leader_y
                if (
                    not self.obstacle_map.is_point_blocked(gx, gy, robot_radius=0.8, lake_buffer=2.2)
                    and self.obstacle_map.world_to_grid(gx, gy) in self.obstacle_map.reachable
                ):
                    return (gx, gy)
        wp = self._patrol_waypoints[self._patrol_rr_idx % len(self._patrol_waypoints)]
        self._patrol_rr_idx += 1
        return wp

    def dispatch_cafe_patrol_checks(self) -> None:
        """Sends rested Spots out from behind Humphry's Cafe to inspect the park."""
        for ctrl in self.controllers:
            if ctrl.needs_patrol_goal and ctrl.task_state == "RESTING_AT_CAFE":
                goal_xy = self._pick_patrol_waypoint(ctrl)
                ctrl.start_patrol_check(goal_xy)
                zone = get_park_zone(goal_xy[0], goal_xy[1])
                print(
                    f"[{ctrl.robot_id}] Finished resting behind Humphry's Cafe -> "
                    f"heading out on patrol check toward {zone} ({goal_xy[0]:.0f}, {goal_xy[1]:.0f})"
                )

    def check_and_dispatch_gemma_backup(self, dt: float) -> None:
        """
        Monitors whether any Spot is struggling / overwhelmed by a litter surge (e.g.
        gangs dumping trash) or if trash has piled up while Spots are resting at the
        cafe. When triggered, asks Gemma-2 to call for backup and immediately mobilizes
        resting/returning/patrolling Spots from behind Humphry's Cafe to reinforce!
        """
        if self._backup_cooldown_s > 0.0:
            self._backup_cooldown_s = max(0.0, self._backup_cooldown_s - dt)
            return

        assigned_ids = set(self.global_state["active_assignments"].keys())
        unassigned_items = [
            t_info
            for tid, t_info in self.global_state["known_trash"].items()
            if tid not in assigned_ids
        ]
        if not unassigned_items:
            return

        # Eligible backup robots: resting at cafe, returning to cafe, patrolling, or idle
        backup_candidates = [
            c for c in self.controllers if c.is_available_for_backup()
        ]
        if not backup_candidates:
            return

        # Prefer pulling Spots that are actually resting / heading to cafe / patrolling
        resting_or_patrol = [
            c for c in backup_candidates
            if c.task_state in ("RESTING_AT_CAFE", "RETURN_TO_CAFE", "PATROL_PARK")
        ]

        # 1. Check if any working robot is struggling or overwhelmed in its zone / neighborhood
        struggling_robot: Optional[SpotAutonomousLitterController] = None
        target_zone: Optional[str] = None
        backlog_count: int = 0

        for ctrl in self.controllers:
            if ctrl.task_state not in ("APPROACH_TRASH", "INSPECT_TRASH", "PICKUP_GRASP", "DELIVER_TO_BIN"):
                continue
            cz = get_park_zone(ctrl.pos_x, ctrl.pos_y)
            nearby_items = [
                it for it in unassigned_items
                if math.hypot(it["x"] - ctrl.pos_x, it["y"] - ctrl.pos_y) <= STRUGGLE_LOCAL_RADIUS_M
            ]
            zone_items = [it for it in unassigned_items if it["zone"] == cz]
            local_pressure = max(len(nearby_items), len(zone_items))

            is_overwhelmed = (
                (ctrl.struggle_events >= 1 and local_pressure >= 2)
                or (len(ctrl.backpack) >= 3 and len(nearby_items) >= 3)
                or (local_pressure >= STRUGGLE_ZONE_BACKLOG and len(resting_or_patrol) > 0)
            )
            if is_overwhelmed and local_pressure > backlog_count:
                struggling_robot = ctrl
                target_zone = cz
                backlog_count = local_pressure

        # 2. Or: if Spots are resting at the cafe and a gang/crowd creates a >=3 item pileup
        if struggling_robot is None and resting_or_patrol:
            zone_counts: Dict[str, List[dict]] = {}
            for it in unassigned_items:
                zone_counts.setdefault(it["zone"], []).append(it)
            if zone_counts:
                hottest_zone, hot_list = max(zone_counts.items(), key=lambda kv: len(kv[1]))
                if len(hot_list) >= 3:
                    target_zone = hottest_zone
                    backlog_count = len(hot_list)

        if target_zone is None:
            return

        zone_items = [it for it in unassigned_items if it["zone"] == target_zone]
        if not zone_items:
            zone_items = unassigned_items

        requester_id = struggling_robot.robot_id if struggling_robot is not None else "park_monitor"
        pool_for_backup = resting_or_patrol if resting_or_patrol else backup_candidates
        decision = self.edge_ai_bridge.request_backup_dispatch(
            zone_summary=self.global_state["zones"],
            struggling_robot_id=requester_id,
            target_zone=target_zone,
            local_backlog=backlog_count,
            available_backup_count=min(len(pool_for_backup), len(zone_items)),
        )
        if not decision.get("needed"):
            return

        # Boost target zone priority immediately so Hungarian favors it too
        self.zone_weights[target_zone] = min(self.zone_weights.get(target_zone, 1.0), 0.45)

        n_send = max(1, min(int(decision.get("extra_robots", 1)), len(pool_for_backup), len(zone_items)))
        # Sort candidates so resting cafe Spots respond first, then nearest available
        target_cx = sum(it["x"] for it in zone_items) / len(zone_items)
        target_cy = sum(it["y"] for it in zone_items) / len(zone_items)
        pool_for_backup.sort(
            key=lambda c: (
                0 if c.task_state in ("RESTING_AT_CAFE", "RETURN_TO_CAFE") else 1,
                math.hypot(c.pos_x - target_cx, c.pos_y - target_cy),
            )
        )

        dispatched_ids: List[str] = []
        used_item_ids = set()
        for backup_bot in pool_for_backup[:n_send]:
            avail = [it for it in zone_items if it["id"] not in used_item_ids]
            if not avail:
                break
            chosen = min(
                avail,
                key=lambda it: math.hypot(it["x"] - backup_bot.pos_x, it["y"] - backup_bot.pos_y),
            )
            used_item_ids.add(chosen["id"])
            backup_bot.assign_backup_target(chosen["ref"], target_zone)
            self.global_state["active_assignments"][chosen["id"]] = backup_bot.robot_id
            dispatched_ids.append(backup_bot.robot_id)

        if dispatched_ids:
            self._backup_cooldown_s = BACKUP_CALL_COOLDOWN_S
            self.total_backup_calls += 1
            self.latest_backup_alert = {
                "sim_time_s": round(self.sim_time_s, 1),
                "requester": requester_id,
                "target_zone": target_zone,
                "dispatched_robots": dispatched_ids,
                "reason": decision.get("reason", ""),
                "source": decision.get("source", self.strategy_source),
            }
            print(
                f"[Gemma-2 BACKUP CALL @ t={self.sim_time_s:.1f}s] "
                f"{decision.get('reason')} -> sending {', '.join(dispatched_ids)} to {target_zone}!"
            )

    def assign_targets_with_hungarian_algorithm(self) -> None:
        idle_robots: List[SpotAutonomousLitterController] = [
            r_info["controller"]
            for r_info in self.global_state["robots"].values()
            if r_info["is_idle"]
        ]
        if not idle_robots:
            return

        assigned_item_ids = set(self.global_state["active_assignments"].keys())
        unassigned_items: List[dict] = [
            t_info
            for tid, t_info in self.global_state["known_trash"].items()
            if tid not in assigned_item_ids
        ]

        if unassigned_items:
            num_robots = len(idle_robots)
            num_items = len(unassigned_items)
            cost_matrix = np.zeros((num_robots, num_items), dtype=np.float64)

            for r_idx, robot in enumerate(idle_robots):
                for t_idx, item_info in enumerate(unassigned_items):
                    dist = math.hypot(item_info["x"] - robot.pos_x, item_info["y"] - robot.pos_y)
                    zone_mult = self.zone_weights.get(item_info["zone"], 1.0)
                    # Penalize cross-lake Euclidean shortcuts so Spots on the west shore
                    # naturally clean west-shore items before crossing around the lake
                    cross_lake_penalty = 0.0
                    if (robot.pos_x < self._lake_center_x) != (item_info["x"] < self._lake_center_x):
                        cross_lake_penalty = 35.0
                    cost_matrix[r_idx, t_idx] = dist * zone_mult + cross_lake_penalty

            row_indices, col_indices = self._solve_linear_sum_assignment(cost_matrix)
            dispatched_robots = set()
            for r_idx, t_idx in zip(row_indices, col_indices):
                robot = idle_robots[r_idx]
                chosen_info = unassigned_items[t_idx]
                target_ref = chosen_info["ref"]
                robot.assign_target(target_ref)
                self.global_state["active_assignments"][target_ref["id"]] = robot.robot_id
                dispatched_robots.add(robot.robot_id)

            # Any remaining idle robot with no discovered target: unload backpack if carrying,
            # otherwise autonomously enter PATROL_PARK to sweep the park with its camera FOV!
            for robot in idle_robots:
                if robot.robot_id not in dispatched_robots:
                    if not robot.trigger_delivery_if_carrying():
                        if robot.task_state != "PATROL_PARK":
                            robot.enter_patrol_park()
        else:
            # No discovered targets currently unassigned -> unload backpacks, else patrol park!
            for robot in idle_robots:
                if not robot.trigger_delivery_if_carrying():
                    if robot.task_state != "PATROL_PARK":
                        robot.enter_patrol_park()

    def broadcast_telemetry_via_zmq(self) -> None:
        if self.zmq_pub_socket is None or zmq is None:
            return

        robots_payload = {}
        vision_feeds_payload = {}

        # Render live first-person MuJoCo nose cameras round-robin (+ any robot in closeup)
        if self._cam_renderer is not None and self.controllers:
            to_render = set()
            n_ctrl = len(self.controllers)
            for _ in range(min(LIVE_CAMERA_PER_PUBLISH, n_ctrl)):
                to_render.add(self._cam_rr_idx % n_ctrl)
                self._cam_rr_idx = (self._cam_rr_idx + 1) % n_ctrl
            for idx, c in enumerate(self.controllers):
                if c.task_state == "INSPECT_TRASH" or c.robot_id not in self._live_cam_b64:
                    to_render.add(idx)
            for idx in to_render:
                rid_r = self.controllers[idx].robot_id
                b64 = self._render_robot_front_cam_b64(rid_r)
                if b64 is not None:
                    self._live_cam_b64[rid_r] = b64

        active_assign = self.global_state.get("active_assignments", {})

        for ctrl in self.controllers:
            rid = ctrl.robot_id
            assigned_target = None
            vector_target = None

            if ctrl.target_item is not None:
                is_ver = bool(ctrl.target_item.get("inspected_closeup", False))
                disc_entry = self.discovered_trash.get(ctrl.target_item["id"])
                tx = float(disc_entry["x"]) if disc_entry is not None else float(ctrl.target_item["x"])
                ty = float(disc_entry["y"]) if disc_entry is not None else float(ctrl.target_item["y"])
                t_variant = (
                    ctrl.target_item.get("verified_category", "VERIFIED")
                    if is_ver
                    else "UNVERIFIED"
                )
                t_sub = (
                    ctrl.target_item.get("verified_sub_type", t_variant)
                    if is_ver
                    else "Unverified Anomaly (Stage 1)"
                )
                assigned_target = {
                    "id": ctrl.target_item["id"],
                    "sub_type": t_sub,
                    "variant": t_variant,
                    "verified": is_ver,
                    "x": round(tx, 2),
                    "y": round(ty, 2),
                    "zone": get_park_zone(tx, ty),
                }
                vector_target = {
                    "x": round(tx, 2),
                    "y": round(ty, 2),
                    "kind": "TRASH_VERIFIED" if is_ver else "TRASH_UNVERIFIED",
                    "label": ctrl.target_item["id"],
                }
            elif ctrl.task_state in ("DELIVER_TO_BIN", "DROP_IN_BIN") or ctrl.backpack or ctrl._dropping_item is not None:
                assigned_target = {
                    "id": ctrl.target_bin["code"],
                    "sub_type": f"Backpack [{len(ctrl.backpack)}/{BACKPACK_CAPACITY}] -> {ctrl.target_bin['code']}",
                    "variant": ctrl.target_bin["category"],
                    "verified": True,
                    "x": round(ctrl.target_bin["x"], 2),
                    "y": round(ctrl.target_bin["y"], 2),
                    "zone": get_park_zone(ctrl.target_bin["x"], ctrl.target_bin["y"]),
                }
                vector_target = {
                    "x": round(ctrl.target_bin["x"], 2),
                    "y": round(ctrl.target_bin["y"], 2),
                    "kind": "BIN",
                    "label": ctrl.target_bin["code"],
                }
            elif ctrl.task_state == "PATROL_PARK" and ctrl.patrol_goal is not None:
                vector_target = {
                    "x": round(ctrl.patrol_goal[0], 2),
                    "y": round(ctrl.patrol_goal[1], 2),
                    "kind": "PATROL",
                    "label": "PATROL_WP",
                }
            elif ctrl.task_state == "RETURN_TO_CAFE":
                rx, ry, _ = ctrl.cafe_rest_slot
                vector_target = {
                    "x": round(rx, 2),
                    "y": round(ry, 2),
                    "kind": "CAFE_REST",
                    "label": "CAFE_BAY",
                }

            robots_payload[rid] = {
                "robot_id": rid,
                "color": ctrl.color_hex,
                "position": [round(ctrl.pos_x, 2), round(ctrl.pos_y, 2)],
                "z": round(ctrl.pos_z, 2),
                "yaw_deg": round(math.degrees(ctrl.yaw_rad), 1),
                "fov_range_m": ctrl.fov_range_m,
                "fov_half_deg": ctrl.fov_half_angle_deg,
                "zone": get_park_zone(ctrl.pos_x, ctrl.pos_y),
                "task_state": ctrl.task_state,
                "backpack_count": len(ctrl.backpack),
                "backpack_capacity": BACKPACK_CAPACITY,
                "backpack_categories": [it["category"] for it in ctrl.backpack],
                "assigned_target": assigned_target,
                "vector_target": vector_target,
                "total_deposited": ctrl.total_deposited_in_bin,
                "is_backup_responder": ctrl.is_backup_responder,
            }

            live_b64 = self._live_cam_b64.get(rid)
            if ctrl.latest_vision_feed is not None:
                feed_copy = dict(ctrl.latest_vision_feed)
                is_inspecting_now = (ctrl.task_state == "INSPECT_TRASH")
                feed_copy["active_closeup"] = is_inspecting_now
                # During live INSPECT_TRASH keep the 224x224 ground crop visible; otherwise stream live nose POV
                if not is_inspecting_now and live_b64 is not None:
                    feed_copy["image_b64"] = live_b64
                    feed_copy["live_pov"] = True
                else:
                    feed_copy["live_pov"] = False
                vision_feeds_payload[rid] = feed_copy
            elif live_b64 is not None:
                vision_feeds_payload[rid] = {
                    "robot_id": rid,
                    "active_closeup": False,
                    "live_pov": True,
                    "inspected": False,
                    "status": "PATROL_SCAN",
                    "detected_category": None,
                    "confidence": None,
                    "bbox": None,
                    "should_pick_up": None,
                    "sub_type": None,
                    "image_b64": live_b64,
                }

        # STRICT FOG-OF-WAR: Only broadcast targets actually discovered by robot camera FOVs!
        discovered_targets_payload = []
        unverified_cnt = 0
        verified_cnt = 0
        for tid, info in self.discovered_trash.items():
            st = info.get("status", "DETECTED_UNVERIFIED")
            if st == "VERIFIED":
                verified_cnt += 1
            else:
                unverified_cnt += 1
            discovered_targets_payload.append({
                "id": tid,
                "x": round(float(info["x"]), 2),
                "y": round(float(info["y"]), 2),
                "status": st,
                "category": info.get("category", "UNVERIFIED"),
                "sub_type": info.get("sub_type", "Unverified Anomaly"),
                "confidence": info.get("confidence"),
                "zone": info.get("zone", "ZONE_CENTER"),
                "discovered_by": info.get("discovered_by"),
                "assigned_to": active_assign.get(tid),
            })

        total_binned = sum(b["collected"] for b in self.bins)
        resting_count = sum(
            1 for c in self.controllers if c.task_state in ("RESTING_AT_CAFE", "RETURN_TO_CAFE")
        )
        patrol_count = sum(1 for c in self.controllers if c.task_state == "PATROL_PARK")

        # Optional live visitor markers for minimap context
        ped_points = []
        if self.pedestrians is not None:
            for ag in self.pedestrians.agents:
                ped_points.append({
                    "x": round(ag.x, 1),
                    "y": round(ag.y, 1),
                    "type": ag.spec.group_type,
                })

        payload = {
            "sim_time_s": round(self.sim_time_s, 2),
            "next_strategy_in_s": round(max(0.0, self.llm_strategy_interval_s - self.time_since_last_llm_strategy), 1),
            "num_robots": len(self.controllers),
            "backpack_capacity": BACKPACK_CAPACITY,
            "robots": robots_payload,
            "discovered_targets": discovered_targets_payload,
            "pedestrian_points": ped_points,
            "vision_feeds": vision_feeds_payload,
            "pedestrians": self.global_state.get("pedestrians", {}),
            "backup_alert": self.latest_backup_alert,
            "strategy": {
                "model_id": self.edge_ai_bridge.strategy_model_id,
                "source": self.strategy_source,
                "zone_weights": self.zone_weights,
                "zone_stats": self.global_state["zones"],
            },
            "fleet_totals": {
                "remaining_free_trash": len(discovered_targets_payload),
                "discovered_active": len(discovered_targets_payload),
                "discovered_unverified": unverified_cnt,
                "discovered_verified": verified_cnt,
                "total_discovered": self.total_discovered_count,
                "total_carried": sum(len(c.backpack) for c in self.controllers),
                "total_binned": total_binned,
                "resting_at_cafe": resting_count,
                "patrolling": patrol_count,
                "backup_calls": self.total_backup_calls,
            },
        }

        try:
            self.zmq_pub_socket.send_json(payload, flags=zmq.NOBLOCK)
        except Exception:
            pass

    def step(self, dt: float) -> None:
        """Advance the entire fleet simulation by one timestep `dt`."""
        if self._is_shutdown or not self.controllers:
            return
        if dt <= 0.0 or dt > 0.2:
            dt = 1.0 / 60.0

        self.sim_time_s += dt

        # 0. Step roaming park visitors (families, couples, loners, gangs dropping fresh litter)
        if self.pedestrians is not None:
            self.pedestrians.step(dt)
            ped_positions = self.pedestrians.get_pedestrian_positions()
            for ctrl in self.controllers:
                ctrl.pedestrian_positions = ped_positions

        # 1. Gather sensor reports into global map (including pedestrian & gang zone counts)
        self.gather_sensor_reports()

        # 2. Periodic high-level zone priority strategy (Gemma-2)
        self.update_high_level_llm_strategy(dt)

        # 3. Wake up rested Spots behind Humphry's Cafe for periodic patrol checks
        self.dispatch_cafe_patrol_checks()

        # 4. Gemma-2 Backup Call: if a robot is struggling or a gang dumps trash, send reinforcements!
        self.check_and_dispatch_gemma_backup(dt)

        # 5. Hungarian optimal target assignment (unload backpacks & rest at cafe when clear)
        self.assign_targets_with_hungarian_algorithm()

        # 6. Step each Spot robot's cached A*, terrain following, trot/crouch, arm, and backpack
        for ctrl in self.controllers:
            ctrl.step_robot_actuators(dt)

        # 7. Update MuJoCo forward kinematics for all robots, then sync carried mocap litter
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for ctrl in self.controllers:
            ctrl.sync_carried_mocap_items()
        mujoco.mj_kinematics(self.model, self.data)

        # Log when park is currently spotless (can resume dynamically when gangs drop new litter!)
        remaining_active = sum(1 for i in self.items if i["state"] in ("FREE", "PICKING", "CARRIED"))
        total_binned = sum(b["collected"] for b in self.bins)
        if remaining_active == 0 and total_binned > 0:
            if not self._mission_complete_logged:
                self._mission_complete_logged = True
                print(
                    f"[FleetOrchestrator @ t={self.sim_time_s:.1f}s] Park spotless! "
                    f"{total_binned} items sorted -> Spots resting behind Humphry's Cafe."
                )
        else:
            self._mission_complete_logged = False

        # 6. Publish throttled ZeroMQ telemetry at ~15 Hz
        self._telemetry_accum_s += dt
        if self._telemetry_accum_s >= TELEMETRY_PUBLISH_INTERVAL_S:
            self._telemetry_accum_s = 0.0
            self.broadcast_telemetry_via_zmq()
