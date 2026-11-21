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
from robot import SpotAutonomousLitterController
from spot_config import (
    BACKPACK_CAPACITY,
    LIVE_CAMERA_ENABLED,
    LIVE_CAMERA_HEIGHT,
    LIVE_CAMERA_JPEG_QUALITY,
    LIVE_CAMERA_PER_PUBLISH,
    LIVE_CAMERA_WIDTH,
    LLM_STRATEGY_INTERVAL_S,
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

        self.global_state: Dict[str, dict] = {
            "robots": {},
            "pedestrians": {},
            "known_trash": {},
            "active_assignments": {},
            "zones": {z: {"pedestrians": 0, "trash_items": 0} for z in ZONE_NAMES},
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
        """Reset all robots to their spawn positions and all litter items back to initial park spots."""
        self.global_state["active_assignments"].clear()
        self._mission_complete_logged = False
        for b in self.bins:
            b["collected"] = 0
        for item in self.items:
            item["x"] = item["home_x"]
            item["y"] = item["home_y"]
            item["z"] = item["home_z"]
            item["state"] = "FREE"
            item["inspected_closeup"] = False
            self.data.mocap_pos[item["mocap_id"]] = [item["x"], item["y"], item["z"]]
        for ctrl in self.controllers:
            ctrl.reset_to_spawn()
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        print(f"[FleetOrchestrator] Reset all {len(self.controllers)} Spots and {len(self.items)} litter items.")

    def gather_sensor_reports(self) -> None:
        robots_map = {}
        trash_map = {}
        active_assignments = {}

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

            for t_obs in report["detected_items"]:
                trash_map[t_obs["id"]] = t_obs

        # Ensure any remaining FREE collectible litter is visible to the global optimizer
        for item in self.items:
            if item["id"] not in trash_map and item["state"] == "FREE" and item["is_collectible"]:
                trash_map[item["id"]] = {
                    "id": item["id"],
                    "x": item["x"],
                    "y": item["y"],
                    "variant": item["variant"],
                    "sub_type": item["sub_type"],
                    "state": item["state"],
                    "is_collectible": item["is_collectible"],
                    "inspected_closeup": item.get("inspected_closeup", False),
                    "zone": get_park_zone(item["x"], item["y"]),
                    "ref": item,
                }

        zone_summary = {z: {"pedestrians": 0, "trash_items": 0} for z in ZONE_NAMES}
        for t_obs in trash_map.values():
            z = t_obs["zone"]
            if z in zone_summary:
                zone_summary[z]["trash_items"] += 1

        self.global_state["robots"] = robots_map
        self.global_state["known_trash"] = trash_map
        self.global_state["active_assignments"] = active_assignments
        self.global_state["zones"] = zone_summary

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
                    # naturally clean west-shore items before crossing the southern bridge
                    cross_lake_penalty = 0.0
                    if (robot.pos_x < -25.0) != (item_info["x"] < -25.0):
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

            # Any remaining idle robot that didn't get an item (fewer items than idle robots)
            # and already carries items in its backpack should go unload at the bins!
            for robot in idle_robots:
                if robot.robot_id not in dispatched_robots:
                    robot.trigger_delivery_if_carrying()
        else:
            # No free litter left anywhere in the park -> unload any partially filled backpacks!
            for robot in idle_robots:
                robot.trigger_delivery_if_carrying()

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
                if c.task_state == "VISION_CLASSIFY_CLOSEUP" or c.robot_id not in self._live_cam_b64:
                    to_render.add(idx)
            for idx in to_render:
                rid_r = self.controllers[idx].robot_id
                b64 = self._render_robot_front_cam_b64(rid_r)
                if b64 is not None:
                    self._live_cam_b64[rid_r] = b64

        for ctrl in self.controllers:
            rid = ctrl.robot_id
            assigned_target = None
            if ctrl.target_item is not None:
                assigned_target = {
                    "id": ctrl.target_item["id"],
                    "sub_type": ctrl.target_item["sub_type"],
                    "variant": ctrl.target_item["variant"],
                    "x": round(ctrl.target_item["x"], 2),
                    "y": round(ctrl.target_item["y"], 2),
                    "zone": get_park_zone(ctrl.target_item["x"], ctrl.target_item["y"]),
                }
            elif ctrl.backpack or ctrl._dropping_item is not None:
                assigned_target = {
                    "id": ctrl.target_bin["code"],
                    "sub_type": f"Backpack [{len(ctrl.backpack)}/{BACKPACK_CAPACITY}] -> {ctrl.target_bin['code']}",
                    "variant": ctrl.target_bin["category"],
                    "x": round(ctrl.target_bin["x"], 2),
                    "y": round(ctrl.target_bin["y"], 2),
                    "zone": get_park_zone(ctrl.target_bin["x"], ctrl.target_bin["y"]),
                }

            robots_payload[rid] = {
                "robot_id": rid,
                "position": [round(ctrl.pos_x, 2), round(ctrl.pos_y, 2)],
                "yaw_deg": round(math.degrees(ctrl.yaw_rad), 1),
                "zone": get_park_zone(ctrl.pos_x, ctrl.pos_y),
                "task_state": ctrl.task_state,
                "backpack_count": len(ctrl.backpack),
                "backpack_capacity": BACKPACK_CAPACITY,
                "backpack_categories": [it["category"] for it in ctrl.backpack],
                "assigned_target": assigned_target,
                "total_deposited": ctrl.total_deposited_in_bin,
            }

            live_b64 = self._live_cam_b64.get(rid)
            if ctrl.latest_vision_feed is not None:
                feed_copy = dict(ctrl.latest_vision_feed)
                feed_copy["active_closeup"] = (ctrl.task_state == "VISION_CLASSIFY_CLOSEUP")
                if live_b64 is not None:
                    feed_copy["image_b64"] = live_b64
                    feed_copy["live_pov"] = True
                vision_feeds_payload[rid] = feed_copy
            elif live_b64 is not None:
                vision_feeds_payload[rid] = {
                    "robot_id": rid,
                    "active_closeup": False,
                    "live_pov": True,
                    "detected_category": None,
                    "confidence": None,
                    "should_pick_up": None,
                    "sub_type": None,
                    "image_b64": live_b64,
                }

        remaining_free = sum(1 for i in self.items if i["is_collectible"] and i["state"] == "FREE")
        total_binned = sum(b["collected"] for b in self.bins)

        payload = {
            "sim_time_s": round(self.sim_time_s, 2),
            "next_strategy_in_s": round(max(0.0, self.llm_strategy_interval_s - self.time_since_last_llm_strategy), 1),
            "num_robots": len(self.controllers),
            "backpack_capacity": BACKPACK_CAPACITY,
            "robots": robots_payload,
            "vision_feeds": vision_feeds_payload,
            "strategy": {
                "model_id": self.edge_ai_bridge.strategy_model_id,
                "source": self.strategy_source,
                "zone_weights": self.zone_weights,
                "zone_stats": self.global_state["zones"],
            },
            "fleet_totals": {
                "remaining_free_trash": remaining_free,
                "total_carried": sum(len(c.backpack) for c in self.controllers),
                "total_binned": total_binned,
                "total_litter": len(self.items),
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

        # 1. Gather sensor reports into global map
        self.gather_sensor_reports()

        # 2. Periodic high-level zone priority strategy
        self.update_high_level_llm_strategy(dt)

        # 3. Hungarian optimal target assignment (and end-of-mission unload dispatch)
        self.assign_targets_with_hungarian_algorithm()

        # 4. Step each Spot robot's cached A*, trot gait, arm animation, and backpack logic
        for ctrl in self.controllers:
            ctrl.step_robot_actuators(dt)

        # 5. Update MuJoCo forward kinematics for all robots, then sync carried mocap litter
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for ctrl in self.controllers:
            ctrl.sync_carried_mocap_items()
        mujoco.mj_kinematics(self.model, self.data)

        # Log mission completion once all litter is binned
        total_binned = sum(b["collected"] for b in self.bins)
        if not self._mission_complete_logged and total_binned >= len(self.items):
            self._mission_complete_logged = True
            print(
                f"[FleetOrchestrator] MISSION COMPLETE @ t={self.sim_time_s:.1f}s! "
                f"All {total_binned}/{len(self.items)} litter items sorted into Highams Park bins!"
            )

        # 6. Publish throttled ZeroMQ telemetry at ~15 Hz
        self._telemetry_accum_s += dt
        if self._telemetry_accum_s >= TELEMETRY_PUBLISH_INTERVAL_S:
            self._telemetry_accum_s = 0.0
            self.broadcast_telemetry_via_zmq()
