#!/usr/bin/env python3
"""
================================================================================
MUJOCO 4.0 — AUTONOMOUS HIGHAMS PARK SPOT FLEET (VERSION 7.1)
Dynamic MjSpec Multi-Spot Assembly + 5-Item Back Basket + Cached Grid A*
+ Hungarian Fleet Orchestrator + ZeroMQ Telemetry Dashboard
================================================================================
HOW TO RUN:
  1. From workspace root (or inside spot_fleet_v7.1/):
       python spot_fleet_v7.1/main.py
     Optional flags:
       python spot_fleet_v7.1/main.py --robots 5
       python spot_fleet_v7.1/main.py --robots 10
       python spot_fleet_v7.1/main.py --headless --steps 3600
  2. (Optional) In a second terminal, run the live web dashboard:
       python spot_fleet_v7.1/dashboard.py
     Then open http://127.0.0.1:8000
  3. Viewer Controls:
       [ / ]  Cycle cameras (overview, top_down, lakeside_bins, cafe_plaza)
       P      Pause / Resume autonomous fleet cleanup
       R      Reset all Spots and litter items
================================================================================
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

# Ensure sibling modules in spot_fleet_v7.1/ are importable from any working directory
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import mujoco
import mujoco.viewer

from edge_ai import EdgeAI_RoboticsBridge
from environment import build_mujoco_fleet_scene
from orchestrator import FleetOrchestrator
from robot import SpotAutonomousLitterController
from spot_config import BACKPACK_CAPACITY, NUM_ROBOTS, SIM_DT, get_robot_color


def create_fleet_simulation(num_robots: int = NUM_ROBOTS, enable_zmq: bool = True):
    """Build the MuJoCo 4.0 Highams Park scene, Spot controllers, and FleetOrchestrator."""
    model, data, obstacle_map, bins_list, items_list, spawn_specs = build_mujoco_fleet_scene(
        num_robots=num_robots
    )

    edge_ai_bridge = EdgeAI_RoboticsBridge()

    cafe_slots = getattr(obstacle_map, "cafe_rest_slots", None) or []
    patrol_routes = getattr(obstacle_map, "patrol_routes", None) or []
    controllers: List[SpotAutonomousLitterController] = []
    for idx, (robot_id, spawn_xyz, spawn_yaw_deg) in enumerate(spawn_specs):
        rest_slot = cafe_slots[idx] if idx < len(cafe_slots) else None
        route = patrol_routes[idx] if idx < len(patrol_routes) else None
        ctrl = SpotAutonomousLitterController(
            model=model,
            data=data,
            robot_id=robot_id,
            spawn_xyz=spawn_xyz,
            spawn_yaw_deg=spawn_yaw_deg,
            obstacle_map=obstacle_map,
            bins_list=bins_list,
            items_list=items_list,
            edge_ai_bridge=edge_ai_bridge,
            fleet_controllers=controllers,
            cafe_rest_slot=rest_slot,
            patrol_route=route,
            color_hex=get_robot_color(idx),
        )
        controllers.append(ctrl)

    orchestrator = FleetOrchestrator(
        model=model,
        data=data,
        controllers=controllers,
        obstacle_map=obstacle_map,
        bins_list=bins_list,
        items_list=items_list,
        edge_ai_bridge=edge_ai_bridge,
        enable_zmq=enable_zmq,
    )

    # Initial forward pass so initial viewer frame is crisp
    mujoco.mj_forward(model, data)

    n_peds = len(orchestrator.pedestrians.agents) if orchestrator.pedestrians is not None else 0
    n_paths = len(getattr(obstacle_map, "footpaths", []) or [])
    print(
        f"[SpotFleet v7.1 MuJoCo] Ready! {len(controllers)} Spots in PATROL_PARK "
        f"(STRICT Fog-of-War: 0 known targets at launch | 15m +/-45deg FOV optical discovery) | "
        f"{n_paths} OSM footpaths | {n_peds} park visitors | {len(bins_list)} sorting bins"
    )
    return model, data, orchestrator


def run_headless(num_robots: int, steps: int, enable_zmq: bool) -> None:
    model, data, orchestrator = create_fleet_simulation(num_robots=num_robots, enable_zmq=enable_zmq)
    t0 = time.perf_counter()
    try:
        for step_idx in range(steps):
            orchestrator.step(SIM_DT)
            if (step_idx + 1) % 600 == 0:
                binned = sum(b["collected"] for b in orchestrator.bins)
                carried = sum(len(c.backpack) for c in orchestrator.controllers)
                disc_active = len(orchestrator.discovered_trash)
                disc_total = orchestrator.total_discovered_count
                patrolling = sum(1 for c in orchestrator.controllers if c.task_state == "PATROL_PARK")
                resting = sum(
                    1 for c in orchestrator.controllers
                    if c.task_state in ("RESTING_AT_CAFE", "RETURN_TO_CAFE")
                )
                dropped = (
                    orchestrator.pedestrians.total_dropped_litter
                    if orchestrator.pedestrians is not None
                    else 0
                )
                print(
                    f"  [t={orchestrator.sim_time_s:5.1f}s] "
                    f"discovered={disc_total:2d} (active_pins={disc_active:2d}) | "
                    f"carried={carried:2d} | binned={binned:2d} | "
                    f"patrol={patrolling} | cafe_rest={resting} | ped_drops={dropped:2d} | backups={orchestrator.total_backup_calls}"
                )
    finally:
        elapsed = time.perf_counter() - t0
        fps = steps / max(1e-6, elapsed)
        binned = sum(b["collected"] for b in orchestrator.bins)
        carried = sum(len(c.backpack) for c in orchestrator.controllers)
        dropped = (
            orchestrator.pedestrians.total_dropped_litter
            if orchestrator.pedestrians is not None
            else 0
        )
        print(
            f"[Headless Summary] {steps} ticks in {elapsed:.2f}s ({fps:.1f} FPS) | "
            f"discovered={orchestrator.total_discovered_count}, binned={binned}, carried={carried}, "
            f"ped_drops={dropped}, backup_calls={orchestrator.total_backup_calls}"
        )
        orchestrator.shutdown()


def run_interactive(num_robots: int, speed: float, enable_zmq: bool) -> None:
    model, data, orchestrator = create_fleet_simulation(num_robots=num_robots, enable_zmq=enable_zmq)

    print("Launching MuJoCo 4.0 viewer (press [ / ] for cameras, P to pause/resume, R to reset)...")
    try:
        with mujoco.viewer.launch_passive(
            model,
            data,
            key_callback=orchestrator.handle_key,
        ) as viewer:
            # Start with a wide angled overview across Highams Park (adapts to full-scale 3D terrain)
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            if model.stat.extent > 200.0 and orchestrator.controllers:
                cx = sum(c.pos_x for c in orchestrator.controllers) / len(orchestrator.controllers)
                cy = sum(c.pos_y for c in orchestrator.controllers) / len(orchestrator.controllers)
                cz = sum(c.pos_z for c in orchestrator.controllers) / len(orchestrator.controllers)
                viewer.cam.lookat[:] = [cx, cy, cz]
                viewer.cam.distance = 220.0
                viewer.cam.azimuth = 132.0
                viewer.cam.elevation = -28.0
            else:
                viewer.cam.lookat[:] = [-3.0, -1.0, 0.5]
                viewer.cam.distance = 72.0
                viewer.cam.azimuth = 132.0
                viewer.cam.elevation = -30.0

            dt_wall = SIM_DT / max(0.1, speed)
            while viewer.is_running():
                tick_start = time.perf_counter()
                orchestrator.step(SIM_DT)
                viewer.sync()
                remaining = dt_wall - (time.perf_counter() - tick_start)
                if remaining > 0.0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("\n[SpotFleet v7.1 MuJoCo] Stopped by user.")
    finally:
        orchestrator.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo 4.0 Highams Park Spot Fleet Simulation (v7.1)")
    parser.add_argument("--robots", type=int, default=NUM_ROBOTS, help=f"Number of Spot robots (default: {NUM_ROBOTS})")
    parser.add_argument("--speed", type=float, default=1.0, help="Simulation speed multiplier (default: 1.0)")
    parser.add_argument("--headless", action="store_true", help="Run headless without opening the MuJoCo viewer")
    parser.add_argument("--steps", type=int, default=3600, help="Number of 60Hz ticks in headless mode (default: 3600)")
    parser.add_argument("--no-zmq", action="store_true", help="Disable ZeroMQ telemetry publishing")
    args = parser.parse_args()

    if args.headless:
        run_headless(num_robots=args.robots, steps=args.steps, enable_zmq=not args.no_zmq)
    else:
        run_interactive(num_robots=args.robots, speed=args.speed, enable_zmq=not args.no_zmq)


if __name__ == "__main__":
    main()
