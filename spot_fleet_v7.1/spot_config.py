#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7.1 / spot_config.py
MuJoCo 4.0 Fleet Configuration, Asset Paths, Backpack Slots & Park Zone Mapping
================================================================================
"""

import math
from pathlib import Path
from typing import Tuple

# ==============================================================================
# FLEET & BACKPACK CONFIGURATION (Easily scale NUM_ROBOTS to 5, 10, 15, ...)
# ==============================================================================
NUM_ROBOTS: int = 5
BACKPACK_CAPACITY: int = 5

# Simulation & Planning Rates
SIM_DT: float = 1.0 / 60.0
ASTAR_REPLAN_INTERVAL_S: float = 0.50
ASTAR_GRID_RES_M: float = 0.50
TELEMETRY_PUBLISH_INTERVAL_S: float = 1.0 / 15.0  # 15 Hz ZMQ broadcast

# Live First-Person Robot Camera Streaming (MuJoCo Offscreen Renderer -> ZMQ -> Dashboard)
LIVE_CAMERA_ENABLED: bool = True
LIVE_CAMERA_WIDTH: int = 256
LIVE_CAMERA_HEIGHT: int = 192
LIVE_CAMERA_JPEG_QUALITY: int = 72
LIVE_CAMERA_PER_PUBLISH: int = 1  # 1 camera per 15Hz publish (~3 FPS live POV per Spot at 60 FPS sim)

# Safety & Navigation Margins
LAKE_BUFFER_M: float = 1.50
ROBOT_RADIUS_M: float = 0.55
INTER_ROBOT_RADIUS_M: float = 0.95
PEDESTRIAN_AVOID_RADIUS_M: float = 1.05

# Spot Rest & Charging Bay directly behind Humphry's Cafe (verified obstacle-free & reachable)
CAFE_REST_CENTER_XY: Tuple[float, float] = (5.8, -375.2)
CAFE_REST_SLOT_SPACING_M: float = 2.20
CAFE_REST_FACING_YAW_DEG: float = 90.0  # Facing north toward cafe & park meadow
CAFE_REST_MIN_S: float = 14.0
CAFE_REST_MAX_S: float = 26.0
PATROL_SWEEP_TIMEOUT_S: float = 28.0

# Dynamic Pedestrian Crowd & Litter Spawning
DYNAMIC_LITTER_POOL_SIZE: int = 32
STRUGGLE_ZONE_BACKLOG: int = 4
STRUGGLE_LOCAL_RADIUS_M: float = 48.0
BACKUP_CALL_COOLDOWN_S: float = 12.0

# Strict Fog-of-War Optical Camera Discovery (Stage 1 -> Stage 2)
CAMERA_FOV_RANGE_M: float = 15.0        # Realistic optical line-of-sight discovery range
CAMERA_FOV_HALF_ANGLE_DEG: float = 45.0 # +/- 45 deg horizontal camera cone (90 deg total FOV)
INSPECT_TRIGGER_DIST_M: float = 1.80    # Close-range distance to trigger Stage 2 INSPECT_TRASH
PATROL_WAYPOINTS_BEFORE_REST: int = 4   # Patrol checkpoints before resting behind Humphry's Cafe

# Distinct, high-contrast robot colors for dynamic N >= 5 fleet minimap & HUD
ROBOT_COLOR_PALETTE: Tuple[str, ...] = (
    "#00e5ff",  # spot_0: electric cyan
    "#ff9f1c",  # spot_1: amber gold
    "#a855f7",  # spot_2: vivid purple
    "#22c55e",  # spot_3: emerald green
    "#f43f5e",  # spot_4: coral rose
    "#38bdf8",  # spot_5: sky blue
    "#facc15",  # spot_6: bright yellow
    "#fb7185",  # spot_7: pink
    "#34d399",  # spot_8: mint
    "#c084fc",  # spot_9: lavender
    "#fb923c",  # spot_10: tangerine
    "#2dd4bf",  # spot_11: teal
)


def get_robot_color(index: int) -> str:
    """Returns a deterministic vibrant color hex string for any robot index (supports any N)."""
    if 0 <= index < len(ROBOT_COLOR_PALETTE):
        return ROBOT_COLOR_PALETTE[index]
    # Golden-angle hue spacing for arbitrary N > 12
    hue = (index * 137.508) % 360.0
    # Convert HSL(hue, 85%, 60%) -> hex
    c = (1.0 - abs(2.0 * 0.60 - 1.0)) * 0.85
    x = c * (1.0 - abs((hue / 60.0) % 2.0 - 1.0))
    m = 0.60 - c / 2.0
    if hue < 60:
        r, g, b = c, x, 0.0
    elif hue < 120:
        r, g, b = x, c, 0.0
    elif hue < 180:
        r, g, b = 0.0, c, x
    elif hue < 240:
        r, g, b = 0.0, x, c
    elif hue < 300:
        r, g, b = x, 0.0, c
    else:
        r, g, b = c, 0.0, x
    return f"#{int((r + m) * 255):02x}{int((g + m) * 255):02x}{int((b + m) * 255):02x}"

# Visual Storage Basket attached behind Spot's arm mount (local `body` frame)
# Torso spans x in [-0.43, +0.44], y in [-0.12, +0.12], top z = +0.094
# Arm base sits forward at x = +0.292, z = +0.188
BASKET_CENTER_LOCAL: Tuple[float, float, float] = (-0.20, 0.0, 0.105)
BASKET_HALF_EXTENTS: Tuple[float, float, float] = (0.22, 0.155, 0.065)

# 5 defined local (x, y, z) litter slot offsets inside Spot's back basket
BASKET_SLOT_OFFSETS: Tuple[Tuple[float, float, float], ...] = (
    (-0.08, -0.075, 0.115),  # Slot 0: front-right
    (-0.08,  0.075, 0.115),  # Slot 1: front-left
    (-0.21,  0.000, 0.115),  # Slot 2: center
    (-0.33, -0.075, 0.115),  # Slot 3: rear-right
    (-0.33,  0.075, 0.115),  # Slot 4: rear-left
)

# ==============================================================================
# WORKSPACE & ASSET PATH RESOLUTION
# ==============================================================================
MODULE_DIR: Path = Path(__file__).resolve().parent
WORKSPACE_ROOT: Path = (
    MODULE_DIR.parent
    if (MODULE_DIR.parent / "park.xml").exists()
    else Path.cwd().resolve()
)

PARK_XML_PATH: Path = WORKSPACE_ROOT / "park.xml"
PARK_LITTER_JSON: Path = WORKSPACE_ROOT / "park_litter.json"
PARK_BINS_JSON: Path = WORKSPACE_ROOT / "park_bins.json"
PARK_OBSTACLES_JSON: Path = WORKSPACE_ROOT / "park_obstacles.json"
OSM_HIGHAMS_PARK_PATH: Path = WORKSPACE_ROOT / "mapping data" / "highams_park.osm"
SPOT_ARM_XML_PATH: Path = (
    WORKSPACE_ROOT / "mujoco_menagerie" / "boston_dynamics_spot" / "spot_arm.xml"
)

# ==============================================================================
# ZEROMQ TELEMETRY & EDGE AI CONFIGURATION
# ==============================================================================
ZMQ_TELEMETRY_BIND_ADDRESS: str = "tcp://127.0.0.1:5555"
ZMQ_TELEMETRY_CONNECT_ADDRESS: str = "tcp://127.0.0.1:5555"

VISION_MODEL_ID: str = "google/paligemma-3b-mix-224"
STRATEGY_MODEL_ID: str = "google/gemma-2-2b-it"
USE_4BIT_QUANTIZATION: bool = True
# Keep fast local fallback active until Modal GPU endpoints are wired in
ENABLE_LOCAL_HF_MODELS: bool = False
LLM_STRATEGY_INTERVAL_S: float = 30.0

# Canonical Waste Sorting Categories (matching park_bins.json & park_litter.json)
WASTE_CATEGORIES: Tuple[str, ...] = (
    "HAZARDOUS",
    "RECYCLABLE",
    "NON_RECYCLABLE",
)

# Semantic Park Zones (90.0m x 90.0m Highams Park)
ZONE_NAMES: Tuple[str, ...] = (
    "ZONE_CENTER",
    "ZONE_NW",
    "ZONE_NE",
    "ZONE_SW",
    "ZONE_SE",
)

# Preferred initial spawn anchors around Highams Park (verified non-lake & obstacle-free).
# Additional robots beyond len(PREFERRED_SPAWN_ANCHORS) are automatically placed via
# obstacle-free rejection sampling across the reachable park grid.
PREFERRED_SPAWN_ANCHORS: Tuple[Tuple[float, float, float], ...] = (
    (0.0,   0.0,   35.0),   # spot_0: Central lakeside promenade
    (16.0, -8.5,  140.0),   # spot_1: Humphry's Cafe approach
    (22.0, 22.0,  220.0),   # spot_2: Northeast playground meadow
    (-2.0, -28.0,  60.0),   # spot_3: South lakeside promenade
    (-35.5, 10.0, -90.0),   # spot_4: West lakeside woodland trail
    (12.0, 10.0,  180.0),   # spot_5: Central-east lawn
    (32.0, -18.0, 120.0),   # spot_6: Far southeast lawn
    (34.0,  8.0,  200.0),   # spot_7: Far east lawn
    (8.0,  32.0,  260.0),   # spot_8: North-central lawn
    (-35.5, -18.0, 90.0),   # spot_9: Southwest lakeside trail
)


def get_park_zone(x: float, y: float) -> str:
    """Maps any (x, y) world coordinate in Highams Park to one of 5 semantic zones."""
    dx = x - 80.0
    dy = y + 160.0
    if math.hypot(dx, dy) <= 75.0:
        return "ZONE_CENTER"
    if dx < 0.0 and dy >= 0.0:
        return "ZONE_NW"
    if dx >= 0.0 and dy >= 0.0:
        return "ZONE_NE"
    if dx < 0.0 and dy < 0.0:
        return "ZONE_SW"
    return "ZONE_SE"
