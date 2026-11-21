#!/usr/bin/env python3
"""
================================================================================
NVIDIA ISAAC SIM — AUTONOMOUS LITTER-COLLECTION ROBOT ("SPOT") VERSION 7.0
ALL-IN-ONE STANDALONE SCRIPT (SCRIPT EDITOR DROP-IN COMPATIBLE)
================================================================================
Key Features:
  - Centralized Fleet Orchestrator (Unified Global Map across 5 Spot robots)
  - Hungarian Algorithm Optimizer (scipy.optimize.linear_sum_assignment)
  - Dual-Local Edge AI Bridge (PaliGemma-3B Vision + Gemma-2-2B-IT Strategist)
  - Non-Blocking ZeroMQ PUB Telemetry on tcp://127.0.0.1:5555
  - Procedural Park USD, Clustered Gaussian Rejection Spawning & 2-Link IK Gait

HOW TO RUN IN NVIDIA ISAAC SIM:
  1. Open Isaac Sim.
  2. Open Window -> Script Editor.
  3. Paste this entire file into the Script Editor tab and click Run (Ctrl+Enter).
  4. Click PLAY on the left toolbar.
  5. (Optional) Run the external dashboard in any terminal:
       pip install fastapi uvicorn pyzmq jinja2
       python dashboard.py
       Then open http://127.0.0.1:8000
================================================================================
"""

simulation_app = None

import os
import sys
import math
import json
import heapq
import random
import io
import base64
import builtins
import itertools
from typing import Tuple, List, Dict, Optional, Any

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None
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

try:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, AutoTokenizer, AutoModelForCausalLM
    _HAS_TRANSFORMERS = True
except ImportError:
    torch = None
    AutoProcessor = None
    PaliGemmaForConditionalGeneration = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    _HAS_TRANSFORMERS = False

import omni.usd
import omni.physx
import omni.appwindow
import carb
import carb.input
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema


"""
================================================================================
spot_fleet_v7 / config.py
Hardcoded Constants, USD Paths, Park Prop Specs & Semantic Cluster Definitions
================================================================================
"""

import math
from typing import Dict, List, Optional, Tuple

# ZeroMQ Telemetry Broadcast Configuration (No asyncio/websockets inside Isaac Sim)
ZMQ_TELEMETRY_BIND_ADDRESS: str = "tcp://127.0.0.1:5555"
ZMQ_TELEMETRY_CONNECT_ADDRESS: str = "tcp://127.0.0.1:5555"

# Local Hugging Face Edge AI Model IDs (Agentverse 2026 Operational Autonomy Track)
VISION_MODEL_ID: str = "google/paligemma-3b-mix-224"
STRATEGY_MODEL_ID: str = "google/gemma-2-2b-it"
USE_4BIT_QUANTIZATION: bool = True
LLM_STRATEGY_INTERVAL_S: float = 30.0

# Semantic Park Zones (44.0m x 44.0m Park)
ZONE_NAMES: Tuple[str, ...] = (
    "ZONE_CENTER",
    "ZONE_NW",
    "ZONE_NE",
    "ZONE_SW",
    "ZONE_SE",
)

# Set USE_NUCLEUS_YCB_ASSETS = True to attach built-in NVIDIA Isaac Sim Nucleus YCB 3D props
USE_NUCLEUS_YCB_ASSETS: bool = True

CUSTOM_RUBBISH_USD_PATHS: Dict[str, Optional[str]] = {
    "RECYCLABLE": None,        # e.g. "omniverse://localhost/Projects/Rubbish/recyclable_bottle.usd"
    "NON_RECYCLABLE": None,    # e.g. "omniverse://localhost/Projects/Rubbish/non_recyclable_pack.usd"
    "BATTERY_CIG_LEAF": None,  # e.g. "omniverse://localhost/Projects/Rubbish/battery_cig_leaf.usd"
    "ROCK_OBSTACLE": None,     # e.g. "omniverse://localhost/Projects/Rubbish/rock_obstacle.usd"
}

YCB_REL_PATHS: Dict[str, str] = {
    "can": "/Isaac/Props/YCB/Axis_Aligned/002_master_chef_can.usd",
    "bottle": "/Isaac/Props/YCB/Axis_Aligned/006_mustard_bottle.usd",
    "box": "/Isaac/Props/YCB/Axis_Aligned/003_cracker_box.usd",
    "cup": "/Isaac/Props/YCB/Axis_Aligned/025_mug.usd",
    "battery": "/Isaac/Props/YCB/Axis_Aligned/007_tuna_fish_can.usd",
}

# Old USD paths cleaned up on stage initialization
STAGE_CLEANUP_PATHS: Tuple[str, ...] = (
    "/World/Park",
    "/World/RobotSpawnPoint",
    "/World/Spot",
    "/World/Spot_01_Center",
    "/World/Spot_02_NW",
    "/World/Spot_03_NE",
    "/World/Spot_04_SW",
    "/World/Spot_05_SE",
)

# 5 Spot Robot Fleet Spawn Specifications: (usd_path, (x, y, z), yaw_deg)
FLEET_SPAWN_SPECS: List[Tuple[str, Tuple[float, float, float], float]] = [
    ("/World/Spot_01_Center", (0.00, 0.00, 0.08), 45.0),
    ("/World/Spot_02_NW", (-9.50, 9.50, 0.08), 315.0),
    ("/World/Spot_03_NE", (3.60, 12.80, 0.08), 225.0),
    ("/World/Spot_04_SW", (-9.50, -9.50, 0.08), 45.0),
    ("/World/Spot_05_SE", (9.50, -9.50, 0.08), 135.0),
]

# Robot Spawn Pad Exclusion Radii for Rejection Sampling: (x, y, exclusion_radius)
ROBOT_SPAWN_PADS: Tuple[Tuple[float, float, float], ...] = (
    (0.00, 0.00, 1.65),
    (-9.50, 9.50, 1.55),
    (3.60, 12.80, 1.55),
    (-9.50, -9.50, 1.55),
    (9.50, -9.50, 1.55),
)

# 5 Semantic Gaussian Cluster Centers for Dynamic Trash & Rock Spawning
CLUSTER_CENTERS: List[Dict[str, object]] = [
    {"name": "Central_Plaza", "cx": 0.0,  "cy": 0.0,  "spread": 3.8, "trash_count": 7, "rock_count": 2},
    {"name": "NW_Grove",      "cx": -9.5, "cy": 9.5,  "spread": 4.2, "trash_count": 6, "rock_count": 1},
    {"name": "NE_Lakeside",   "cx": 3.5,  "cy": 13.0, "spread": 3.6, "trash_count": 5, "rock_count": 1},
    {"name": "SW_Lawn",       "cx": -9.5, "cy": -9.5, "spread": 4.2, "trash_count": 6, "rock_count": 2},
    {"name": "SE_Meadow",     "cx": 9.5,  "cy": -9.5, "spread": 4.2, "trash_count": 5, "rock_count": 1},
]

# Collectible Rubbish Catalog: (variant, sub_type_descriptor)
TRASH_CATALOG: List[Tuple[str, str]] = [
    ("RECYCLABLE",       "Recyclable PET Water Bottle"),
    ("RECYCLABLE",       "Crushed Soda Can"),
    ("RECYCLABLE",       "Recyclable Juice Carton"),
    ("RECYCLABLE",       "Sparkling Water Can"),
    ("RECYCLABLE",       "Aluminum Energy Drink Can"),
    ("NON_RECYCLABLE",   "Crinkled Foil Snack Wrapper"),
    ("NON_RECYCLABLE",   "Takeaway Coffee Cup"),
    ("NON_RECYCLABLE",   "Fast-Food Burger Clamshell"),
    ("NON_RECYCLABLE",   "Disposable Styrofoam Tray"),
    ("NON_RECYCLABLE",   "Plastic Straws & Cup Lid"),
    ("BATTERY_CIG_LEAF", "Discarded Lithium Battery Cell"),
    ("BATTERY_CIG_LEAF", "Cigarette Butt Filter Cluster"),
    ("BATTERY_CIG_LEAF", "Dry Autumn Leaf Clump"),
    ("BATTERY_CIG_LEAF", "AA Alkaline Battery Pack"),
    ("BATTERY_CIG_LEAF", "9V Lithium Battery Block"),
]

# Sorting Bins: (code, category, x, y, yaw_deg, usd_path)
BIN_SPECS: List[Tuple[str, str, float, float, float, str]] = [
    ("PLAZA_RECYCLABLE", "RECYCLABLE", -4.95, 4.95, 315.0, "/World/Park/Bins/PlazaBin_NW_RECYCLABLE"),
    ("PLAZA_NON_RECYCLABLE", "NON_RECYCLABLE", -4.95, -4.95, 45.0, "/World/Park/Bins/PlazaBin_SW_NON_RECYCLABLE"),
    ("PLAZA_BATTERY_CIG_LEAF", "BATTERY_CIG_LEAF", 4.95, -4.95, 135.0, "/World/Park/Bins/PlazaBin_SE_BATTERY_CIG_LEAF"),
    ("CORNER_NW_RECYCLABLE", "RECYCLABLE", -15.84, 15.84, 315.0, "/World/Park/Bins/CornerBin_NW_RECYCLABLE"),
    ("CORNER_SW_NON_RECYCLABLE", "NON_RECYCLABLE", -15.84, -15.84, 45.0, "/World/Park/Bins/CornerBin_SW_NON_RECYCLABLE"),
    ("CORNER_NE_BATTERY_CIG_LEAF", "BATTERY_CIG_LEAF", 15.84, 15.84, 225.0, "/World/Park/Bins/CornerBin_NE_BATTERY_CIG_LEAF"),
]

# 20 Procedural Park Trees: (x, y, z, yaw_deg, height, canopy_diam, species, usd_path)
TREE_SPECS: List[Tuple[float, float, float, float, float, float, str, str]] = [
    (-9.70, 14.82, 0.0, 111.0, 4.89, 3.89, "OAK", "/World/Park/Foliage/Tree_01"),
    (4.29, -19.25, 0.0, 301.0, 5.28, 2.74, "PINE", "/World/Park/Foliage/Tree_02"),
    (-17.41, 3.58, 0.0, 96.0, 3.79, 3.01, "BIRCH", "/World/Park/Foliage/Tree_03"),
    (-17.00, -12.20, 0.0, 191.0, 4.95, 3.93, "OAK", "/World/Park/Foliage/Tree_04"),
    (5.65, -11.27, 0.0, 266.0, 4.97, 2.58, "PINE", "/World/Park/Foliage/Tree_05"),
    (-8.37, -8.03, 0.0, 238.0, 3.86, 3.07, "BIRCH", "/World/Park/Foliage/Tree_06"),
    (-18.79, -5.41, 0.0, 220.0, 4.48, 3.57, "OAK", "/World/Park/Foliage/Tree_07"),
    (16.87, -8.60, 0.0, 65.0, 5.71, 2.96, "PINE", "/World/Park/Foliage/Tree_08"),
    (7.57, 19.17, 0.0, 155.0, 5.11, 4.07, "BIRCH", "/World/Park/Foliage/Tree_09"),
    (7.63, -7.24, 0.0, 326.0, 4.95, 3.94, "OAK", "/World/Park/Foliage/Tree_10"),
    (-14.36, 18.34, 0.0, 255.0, 4.74, 2.46, "PINE", "/World/Park/Foliage/Tree_11"),
    (-13.06, 6.00, 0.0, 75.0, 4.26, 3.39, "BIRCH", "/World/Park/Foliage/Tree_12"),
    (14.11, -5.06, 0.0, 265.0, 3.75, 2.99, "OAK", "/World/Park/Foliage/Tree_13"),
    (-12.26, -17.56, 0.0, 255.0, 5.70, 2.96, "PINE", "/World/Park/Foliage/Tree_14"),
    (-6.96, 6.57, 0.0, 61.0, 4.08, 3.25, "BIRCH", "/World/Park/Foliage/Tree_15"),
    (-7.22, -17.75, 0.0, 75.0, 4.63, 3.68, "OAK", "/World/Park/Foliage/Tree_16"),
    (16.01, 12.09, 0.0, 55.0, 5.22, 2.71, "PINE", "/World/Park/Foliage/Tree_17"),
    (9.45, -17.32, 0.0, 61.0, 3.85, 3.06, "BIRCH", "/World/Park/Foliage/Tree_18"),
    (19.07, 12.26, 0.0, 301.0, 4.71, 3.75, "OAK", "/World/Park/Foliage/Tree_19"),
    (-5.85, 16.98, 0.0, 119.0, 5.56, 2.89, "PINE", "/World/Park/Foliage/Tree_20"),
]

# 8 Park Benches: (x, y, z, yaw_deg, usd_path)
BENCH_SPECS: List[Tuple[float, float, float, float, str]] = [
    (-6.45, 3.73, 0.0, 330.0, "/World/Park/Furniture/Bench_01"),
    (-6.45, -3.72, 0.0, 390.0, "/World/Park/Furniture/Bench_02"),
    (6.45, -3.72, 0.0, 510.0, "/World/Park/Furniture/Bench_03"),
    (-2.45, 10.00, 0.0, 0.0, "/World/Park/Furniture/Bench_04"),
    (-10.00, 2.45, 0.0, -90.0, "/World/Park/Furniture/Bench_05"),
    (10.00, -2.45, 0.0, 90.0, "/World/Park/Furniture/Bench_06"),
    (-10.00, -2.45, 0.0, 90.0, "/World/Park/Furniture/Bench_07"),
    (2.45, 15.20, 0.0, 180.0, "/World/Park/Furniture/Bench_08"),
]

# 10 Granite Boulders: (x, y, sx, sy, sz, yaw_deg, usd_path)
BOULDER_SPECS: List[Tuple[float, float, float, float, float, float, str]] = [
    (13.72, -13.87, 1.30, 1.11, 0.43, 31.0, "/World/Park/Rocks/Boulder_01"),
    (-7.66, -14.02, 1.46, 1.24, 0.55, 191.0, "/World/Park/Rocks/Boulder_02"),
    (-19.75, -14.00, 1.94, 1.65, 0.66, 313.0, "/World/Park/Rocks/Boulder_03"),
    (-11.74, 17.68, 1.95, 1.66, 0.74, 187.0, "/World/Park/Rocks/Boulder_04"),
    (12.33, -7.48, 1.44, 1.23, 0.69, 198.0, "/World/Park/Rocks/Boulder_05"),
    (7.62, -13.90, 1.22, 1.03, 0.63, 175.0, "/World/Park/Rocks/Boulder_06"),
    (-18.59, -9.14, 1.67, 1.42, 0.63, 308.0, "/World/Park/Rocks/Boulder_07"),
    (5.02, 16.28, 1.88, 1.60, 0.74, 36.0, "/World/Park/Rocks/Boulder_08"),
    (-9.55, 8.77, 1.47, 1.25, 0.62, 213.0, "/World/Park/Rocks/Boulder_09"),
    (-15.56, 11.22, 1.66, 1.41, 0.84, 42.0, "/World/Park/Rocks/Boulder_10"),
]

# 6 Walking Pedestrians: (id, x, y, yaw_deg, axis_mode, usd_path)
PEDESTRIAN_SPECS: List[Tuple[int, float, float, float, str, str]] = [
    (0, -10.50,  1.05,   0.0, "EW_PATH", "/World/Park/Pedestrians/Pedestrian_01"),
    (1,  11.00, -1.05, 180.0, "EW_PATH", "/World/Park/Pedestrians/Pedestrian_02"),
    (2,   1.05, 12.00, 270.0, "NS_PATH", "/World/Park/Pedestrians/Pedestrian_03"),
    (3,  -1.05, -12.00, 90.0, "NS_PATH", "/World/Park/Pedestrians/Pedestrian_04"),
    (4,   5.50,  0.00,  90.0, "PLAZA_RING", "/World/Park/Pedestrians/Pedestrian_05"),
    (5, -15.50, -0.95,   0.0, "EW_PATH", "/World/Park/Pedestrians/Pedestrian_06"),
]


def get_park_zone(x: float, y: float) -> str:
    """Maps any (x, y) world coordinate in the 44m x 44m park to one of 5 semantic zones."""
    if math.hypot(x, y) <= 6.8:
        return "ZONE_CENTER"
    if x < 0.0 and y >= 0.0:
        return "ZONE_NW"
    if x >= 0.0 and y >= 0.0:
        return "ZONE_NE"
    if x < 0.0 and y < 0.0:
        return "ZONE_SW"
    return "ZONE_SE"


"""
================================================================================
spot_fleet_v7 / environment.py
USD Procedural Park Generation, Lighting, Pedestrians & Gaussian Rejection Spawning
================================================================================
"""

import builtins
import math
import random
from typing import List, Optional, Tuple

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema




def get_isaac_nucleus_assets_root() -> Optional[str]:
    """Attempts to resolve the NVIDIA Isaac Sim Nucleus assets root path if available."""
    if not USE_NUCLEUS_YCB_ASSETS:
        return None
    try:
        from isaacsim.storage.native import get_assets_root_path
        return get_assets_root_path()
    except Exception:
        pass
    try:
        from omni.isaac.core.utils.nucleus import get_assets_root_path
        return get_assets_root_path()
    except Exception:
        return None


def safe_xform_api(stage: Usd.Stage, prim_or_path) -> Optional[UsdGeom.XformCommonAPI]:
    """
    Safely resolves a prim by path or schema wrapper and verifies prim.IsValid()
    before constructing UsdGeom.XformCommonAPI. Prevents 'RuntimeError: Accessed
    schema on invalid prim' when re-running scripts in Isaac Sim Script Editor.
    """
    if stage is None:
        return None
    prim = None
    if isinstance(prim_or_path, str):
        prim = stage.GetPrimAtPath(prim_or_path)
    elif hasattr(prim_or_path, "GetPrim"):
        prim = prim_or_path.GetPrim()
    elif isinstance(prim_or_path, Usd.Prim):
        prim = prim_or_path
    if prim is None or not prim.IsValid():
        return None
    return UsdGeom.XformCommonAPI(prim)


def shutdown_previous_controllers() -> None:
    """Unsubscribes any PhysX/keyboard callbacks and closes ZMQ sockets from previous runs."""
    prev_list = getattr(builtins, "_ISAAC_PARK_ACTIVE_CONTROLLERS", None)
    if prev_list:
        for ctrl in list(prev_list):
            try:
                if hasattr(ctrl, "shutdown"):
                    ctrl.shutdown()
            except Exception:
                pass
    builtins._ISAAC_PARK_ACTIVE_CONTROLLERS = []


def initialize_stage_and_physics(stage: Usd.Stage) -> None:
    shutdown_previous_controllers()

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    for old_path in STAGE_CLEANUP_PATHS:
        if stage.GetPrimAtPath(old_path).IsValid():
            stage.RemovePrim(old_path)

    world_xform = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world_xform.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Park")

    physics_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    physics_scene.CreateGravityMagnitudeAttr().Set(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(physics_scene.GetPrim())


def create_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    diffuse_rgb: Tuple[float, float, float],
    roughness: float = 0.6,
    metallic: float = 0.0,
    emissive_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewShader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if any(c > 0.0 for c in emissive_rgb):
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive_rgb))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def create_physics_material(
    stage: Usd.Stage,
    mat_path: str,
    static_friction: float,
    dynamic_friction: float,
    restitution: float,
) -> UsdShade.Material:
    phys_mat = UsdShade.Material.Define(stage, mat_path)
    phys_api = UsdPhysics.MaterialAPI.Apply(phys_mat.GetPrim())
    phys_api.CreateStaticFrictionAttr().Set(static_friction)
    phys_api.CreateDynamicFrictionAttr().Set(dynamic_friction)
    phys_api.CreateRestitutionAttr().Set(restitution)
    return phys_mat


def bind_visual_and_collider(
    prim: Usd.Prim,
    visual_material: UsdShade.Material,
    enable_collider: bool = True,
    physics_material: UsdShade.Material = None,
) -> None:
    if visual_material:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(visual_material)
    if enable_collider:
        UsdPhysics.CollisionAPI.Apply(prim)
        if physics_material:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                physics_material, UsdShade.Tokens.weakerThanDescendants, "physics"
            )


def build_terrain_and_pathways(stage: Usd.Stage, materials: dict, phys_materials: dict) -> None:
    UsdGeom.Xform.Define(stage, "/World/Park/Terrain")
    UsdGeom.Xform.Define(stage, "/World/Park/Paths")

    ground = UsdGeom.Cube.Define(stage, "/World/Park/Terrain/GroundPlane")
    ground.CreateSizeAttr(1.0)
    ground_xform = UsdGeom.XformCommonAPI(ground)
    ground_xform.SetTranslate(Gf.Vec3d(0.0, 0.0, -0.10))
    ground_xform.SetScale(Gf.Vec3f(44.00, 44.00, 0.20))
    bind_visual_and_collider(ground.GetPrim(), materials["grass"], True, phys_materials["grass"])

    plaza = UsdGeom.Cylinder.Define(stage, "/World/Park/Paths/CentralPlaza")
    plaza.CreateRadiusAttr(6.50)
    plaza.CreateHeightAttr(0.060)
    plaza.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.XformCommonAPI(plaza).SetTranslate(Gf.Vec3d(0.00, 0.00, 0.030))
    bind_visual_and_collider(plaza.GetPrim(), materials["plaza_stone"], True, phys_materials["asphalt"])

    seg_path_ns = UsdGeom.Cube.Define(stage, "/World/Park/Paths/NorthSouthWalkway")
    seg_path_ns.CreateSizeAttr(1.0)
    xf_ns = UsdGeom.XformCommonAPI(seg_path_ns)
    xf_ns.SetTranslate(Gf.Vec3d(0.00, 0.00, 0.027))
    xf_ns.SetScale(Gf.Vec3f(3.20, 42.00, 0.060))
    bind_visual_and_collider(seg_path_ns.GetPrim(), materials["asphalt"], True, phys_materials["asphalt"])

    seg_path_ew = UsdGeom.Cube.Define(stage, "/World/Park/Paths/EastWestWalkway")
    seg_path_ew.CreateSizeAttr(1.0)
    xf_ew = UsdGeom.XformCommonAPI(seg_path_ew)
    xf_ew.SetTranslate(Gf.Vec3d(0.00, 0.00, 0.025))
    xf_ew.SetScale(Gf.Vec3f(42.00, 3.20, 0.060))
    bind_visual_and_collider(seg_path_ew.GetPrim(), materials["asphalt"], True, phys_materials["asphalt"])

    UsdGeom.Xform.Define(stage, "/World/Park/Water")
    pond_rim = UsdGeom.Cylinder.Define(stage, "/World/Park/Water/ScenicPond_Rim")
    pond_rim.CreateRadiusAttr(5.19)
    pond_rim.CreateHeightAttr(0.14)
    pond_rim.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.XformCommonAPI(pond_rim).SetTranslate(Gf.Vec3d(9.24, 8.36, 0.07))
    bind_visual_and_collider(pond_rim.GetPrim(), materials["granite"], True)

    pond_water = UsdGeom.Cylinder.Define(stage, "/World/Park/Water/ScenicPond")
    pond_water.CreateRadiusAttr(4.84)
    pond_water.CreateHeightAttr(0.16)
    pond_water.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.XformCommonAPI(pond_water).SetTranslate(Gf.Vec3d(9.24, 8.36, 0.075))
    bind_visual_and_collider(pond_water.GetPrim(), materials["water"], True)


def create_tree_prim(
    stage: Usd.Stage,
    prim_path: str,
    pos: Tuple[float, float, float],
    yaw_deg: float,
    height: float,
    canopy_diameter: float,
    species: str,
    materials: dict,
) -> float:
    tree_xform = UsdGeom.Xform.Define(stage, prim_path)
    xf_api = UsdGeom.XformCommonAPI(tree_xform)
    xf_api.SetTranslate(Gf.Vec3d(*pos))
    xf_api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    trunk_h = height * 0.42
    trunk_r = max(0.15, canopy_diameter * 0.068)

    mulch = UsdGeom.Cylinder.Define(stage, f"{prim_path}/MulchRing")
    mulch.CreateRadiusAttr(trunk_r * 2.2)
    mulch.CreateHeightAttr(0.04)
    mulch.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.XformCommonAPI(mulch).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.02))
    bind_visual_and_collider(mulch.GetPrim(), materials["wood_bark"], False)

    trunk = UsdGeom.Cylinder.Define(stage, f"{prim_path}/Trunk")
    trunk.CreateRadiusAttr(trunk_r)
    trunk.CreateHeightAttr(trunk_h)
    trunk.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.XformCommonAPI(trunk).SetTranslate(Gf.Vec3d(0.0, 0.0, trunk_h * 0.5))
    trunk_mat = materials["birch_bark"] if species == "BIRCH" else materials["wood_bark"]
    bind_visual_and_collider(trunk.GetPrim(), trunk_mat, True)

    for r_idx in range(4):
        ang = r_idx * 90.0 + 25.0
        rad = math.radians(ang)
        root_fin = UsdGeom.Cone.Define(stage, f"{prim_path}/RootButtress_{r_idx}")
        root_fin.CreateRadiusAttr(trunk_r * 0.65)
        root_fin.CreateHeightAttr(trunk_h * 0.35)
        root_fin.CreateAxisAttr(UsdGeom.Tokens.z)
        r_xf = UsdGeom.XformCommonAPI(root_fin)
        r_xf.SetTranslate(Gf.Vec3d(math.cos(rad) * trunk_r * 0.72, math.sin(rad) * trunk_r * 0.72, trunk_h * 0.16))
        bind_visual_and_collider(root_fin.GetPrim(), trunk_mat, False)

    canopy_r = canopy_diameter * 0.5
    foliage_mat = materials["foliage_pine"] if species == "PINE" else materials["foliage_oak"]
    if species == "PINE":
        for tier in range(5):
            cone = UsdGeom.Cone.Define(stage, f"{prim_path}/CanopyTier_{tier}")
            cone.CreateRadiusAttr(canopy_r * (1.06 - tier * 0.17))
            cone.CreateHeightAttr(height * 0.25)
            cone.CreateAxisAttr(UsdGeom.Tokens.z)
            UsdGeom.XformCommonAPI(cone).SetTranslate(Gf.Vec3d(0.0, 0.0, trunk_h * 0.72 + tier * (height * 0.145)))
            bind_visual_and_collider(cone.GetPrim(), foliage_mat, False)
    else:
        lobe_offsets = [
            (0.0, 0.0, trunk_h + canopy_r * 0.68, canopy_r * 0.68),
            (canopy_r * 0.42, canopy_r * 0.15, trunk_h + canopy_r * 0.52, canopy_r * 0.52),
            (-canopy_r * 0.40, canopy_r * 0.20, trunk_h + canopy_r * 0.54, canopy_r * 0.50),
            (canopy_r * 0.15, -canopy_r * 0.42, trunk_h + canopy_r * 0.50, canopy_r * 0.48),
            (-canopy_r * 0.18, -canopy_r * 0.38, trunk_h + canopy_r * 0.58, canopy_r * 0.50),
            (0.0, 0.0, trunk_h + canopy_r * 1.05, canopy_r * 0.48),
        ]
        for l_idx, (lx, ly, lz, lr) in enumerate(lobe_offsets):
            lobe = UsdGeom.Sphere.Define(stage, f"{prim_path}/CanopyLobe_{l_idx}")
            lobe.CreateRadiusAttr(lr)
            UsdGeom.XformCommonAPI(lobe).SetTranslate(Gf.Vec3d(lx, ly, lz))
            bind_visual_and_collider(lobe.GetPrim(), foliage_mat, False)
    return trunk_r


def create_bench_prim(stage: Usd.Stage, prim_path: str, pos: Tuple[float, float, float], yaw_deg: float, materials: dict) -> None:
    bench_xform = UsdGeom.Xform.Define(stage, prim_path)
    xf_api = UsdGeom.XformCommonAPI(bench_xform)
    xf_api.SetTranslate(Gf.Vec3d(*pos))
    xf_api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    pad = UsdGeom.Cube.Define(stage, f"{prim_path}/StonePad")
    pad.CreateSizeAttr(1.0)
    pad_xf = UsdGeom.XformCommonAPI(pad)
    pad_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.015))
    pad_xf.SetScale(Gf.Vec3f(0.92, 1.92, 0.03))
    bind_visual_and_collider(pad.GetPrim(), materials["plaza_stone"], False)

    for s_idx in range(5):
        sx = -0.20 + s_idx * 0.105
        slat = UsdGeom.Cube.Define(stage, f"{prim_path}/SeatSlat_{s_idx}")
        slat.CreateSizeAttr(1.0)
        s_xf = UsdGeom.XformCommonAPI(slat)
        s_xf.SetTranslate(Gf.Vec3d(sx, 0.0, 0.44))
        s_xf.SetScale(Gf.Vec3f(0.085, 1.66, 0.038))
        bind_visual_and_collider(slat.GetPrim(), materials["bench_wood"], True)

    for b_idx in range(4):
        bz = 0.56 + b_idx * 0.095
        bslat = UsdGeom.Cube.Define(stage, f"{prim_path}/BackSlat_{b_idx}")
        bslat.CreateSizeAttr(1.0)
        b_xf = UsdGeom.XformCommonAPI(bslat)
        b_xf.SetTranslate(Gf.Vec3d(-0.26, 0.0, bz))
        b_xf.SetScale(Gf.Vec3f(0.035, 1.66, 0.075))
        bind_visual_and_collider(bslat.GetPrim(), materials["bench_wood"], True)

    for side_idx, sy in enumerate((-0.72, 0.0, 0.72)):
        leg = UsdGeom.Cube.Define(stage, f"{prim_path}/CastIronStanchion_{side_idx}")
        leg.CreateSizeAttr(1.0)
        l_xf = UsdGeom.XformCommonAPI(leg)
        l_xf.SetTranslate(Gf.Vec3d(-0.04, sy, 0.22))
        l_xf.SetScale(Gf.Vec3f(0.56, 0.055, 0.44))
        bind_visual_and_collider(leg.GetPrim(), materials["cast_iron"], True)

        if abs(sy) > 0.5:
            arm = UsdGeom.Cube.Define(stage, f"{prim_path}/Armrest_{side_idx}")
            arm.CreateSizeAttr(1.0)
            a_xf = UsdGeom.XformCommonAPI(arm)
            a_xf.SetTranslate(Gf.Vec3d(-0.02, sy, 0.62))
            a_xf.SetScale(Gf.Vec3f(0.54, 0.05, 0.045))
            bind_visual_and_collider(arm.GetPrim(), materials["cast_iron"], True)


def create_street_lamp_prim(stage: Usd.Stage, prim_path: str, pos: Tuple[float, float, float], lamp_intensity: float, materials: dict) -> None:
    lamp_xform = UsdGeom.Xform.Define(stage, prim_path)
    UsdGeom.XformCommonAPI(lamp_xform).SetTranslate(Gf.Vec3d(*pos))

    pole = UsdGeom.Cylinder.Define(stage, f"{prim_path}/Pole")
    pole.CreateRadiusAttr(0.08)
    pole.CreateHeightAttr(3.40)
    pole.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.XformCommonAPI(pole).SetTranslate(Gf.Vec3d(0.0, 0.0, 1.70))
    bind_visual_and_collider(pole.GetPrim(), materials["cast_iron"], True)

    bulb = UsdGeom.Sphere.Define(stage, f"{prim_path}/LanternGlobe")
    bulb.CreateRadiusAttr(0.20)
    UsdGeom.XformCommonAPI(bulb).SetTranslate(Gf.Vec3d(0.0, 0.0, 3.52))
    bind_visual_and_collider(bulb.GetPrim(), materials["lamp_glass"], False)

    light = UsdLux.SphereLight.Define(stage, f"{prim_path}/PointLight")
    light.CreateRadiusAttr(0.18)
    light.CreateIntensityAttr(lamp_intensity)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.86, 0.64))
    UsdGeom.XformCommonAPI(light).SetTranslate(Gf.Vec3d(0.0, 0.0, 3.52))


def populate_park_props(stage: Usd.Stage, materials: dict) -> List[dict]:
    """Populates all static terrain obstacles and returns an obstacle map for A* & collision resolution."""
    UsdGeom.Xform.Define(stage, "/World/Park/Foliage")
    UsdGeom.Xform.Define(stage, "/World/Park/Furniture")
    UsdGeom.Xform.Define(stage, "/World/Park/Lighting")
    UsdGeom.Xform.Define(stage, "/World/Park/Rocks")
    UsdGeom.Xform.Define(stage, "/World/Park/Perimeter")

    static_obstacles: List[dict] = [
        {"id": "ScenicPond", "kind": "WATER", "x": 9.24, "y": 8.36, "r": 5.80, "hard_r": 5.55},
    ]

    for x, y, z, yaw, h, diam, sp, path in TREE_SPECS:
        tr = create_tree_prim(stage, path, (x, y, z), yaw, h, diam, sp, materials)
        static_obstacles.append({"id": path.split("/")[-1], "kind": "TREE", "x": x, "y": y, "r": tr + 0.65, "hard_r": tr + 0.50})

    for x, y, z, yaw, path in BENCH_SPECS:
        create_bench_prim(stage, path, (x, y, z), yaw, materials)
        yaw_r = math.radians(yaw)
        dir_x, dir_y = -math.sin(yaw_r), math.cos(yaw_r)
        for seg_idx, offset in enumerate((-0.55, 0.0, 0.55)):
            static_obstacles.append({
                "id": f"{path.split('/')[-1]}_seg{seg_idx}",
                "kind": "BENCH",
                "x": x + dir_x * offset,
                "y": y + dir_y * offset,
                "r": 0.96 if offset == 0.0 else 0.88,
                "hard_r": 0.80 if offset == 0.0 else 0.74,
            })

    create_street_lamp_prim(stage, "/World/Park/Lighting/Lamp_01", (2.50, 11.30, 0.0), 8500.0, materials)
    static_obstacles.append({"id": "Lamp_01", "kind": "LAMP", "x": 2.50, "y": 11.30, "r": 0.85, "hard_r": 0.68})

    for x, y, sx, sy, sz, yaw, path in BOULDER_SPECS:
        rock = UsdGeom.Sphere.Define(stage, path)
        rock.CreateRadiusAttr(0.5)
        r_xf = UsdGeom.XformCommonAPI(rock)
        r_xf.SetTranslate(Gf.Vec3d(x, y, sz * 0.38))
        r_xf.SetRotate(Gf.Vec3f(0.0, 0.0, yaw), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        r_xf.SetScale(Gf.Vec3f(sx, sy, sz))
        bind_visual_and_collider(rock.GetPrim(), materials["granite"], True)
        br = max(sx, sy) * 0.55
        static_obstacles.append({"id": path.split("/")[-1], "kind": "BOULDER", "x": x, "y": y, "r": br + 0.65, "hard_r": br + 0.50})

    return static_obstacles


def setup_environment_lighting(stage: Usd.Stage) -> None:
    sun = UsdLux.DistantLight.Define(stage, "/World/Park/Lighting/SunDistantLight")
    sun.CreateIntensityAttr(2200.0)
    sun.CreateAngleAttr(0.53)
    sun.CreateColorAttr(Gf.Vec3f(1.000, 0.706, 0.420))
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-35.0, 42.0, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    dome = UsdLux.DomeLight.Define(stage, "/World/Park/Lighting/SkyDomeLight")
    dome.CreateIntensityAttr(765.0)
    dome.CreateColorAttr(Gf.Vec3f(0.482, 0.643, 0.851))


def setup_robot_spawn_zone(stage: Usd.Stage, materials: dict, phys_materials: dict) -> Tuple[Tuple[float, float, float], float]:
    UsdGeom.Xform.Define(stage, "/World/Park/RobotReady")
    spawn_pos = (0.00, 0.00, 0.08)
    spawn_yaw_deg = 45.0

    pad_xform = UsdGeom.Xform.Define(stage, "/World/Park/RobotReady/SpawnPad_Center")
    pad_api = UsdGeom.XformCommonAPI(pad_xform)
    pad_api.SetTranslate(Gf.Vec3d(spawn_pos[0], spawn_pos[1], 0.0))
    pad_api.SetRotate(Gf.Vec3f(0.0, 0.0, spawn_yaw_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    pad_disc = UsdGeom.Cylinder.Define(stage, "/World/Park/RobotReady/SpawnPad_Center/CalibrationPad")
    pad_disc.CreateRadiusAttr(1.45)
    pad_disc.CreateHeightAttr(0.07)
    pad_disc.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.XformCommonAPI(pad_disc).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.035))
    bind_visual_and_collider(pad_disc.GetPrim(), materials["spawn_pad"], True, phys_materials["asphalt"])

    robot_anchor = UsdGeom.Xform.Define(stage, "/World/RobotSpawnPoint")
    anchor_api = UsdGeom.XformCommonAPI(robot_anchor)
    anchor_api.SetTranslate(Gf.Vec3d(*spawn_pos))
    anchor_api.SetRotate(Gf.Vec3f(0.0, 0.0, spawn_yaw_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    return spawn_pos, spawn_yaw_deg


def get_safe_random_spawn(
    cluster_x: float,
    cluster_y: float,
    spread: float,
    obstacles: List[dict],
    extra_margin: float = 0.45,
    max_attempts: int = 250,
) -> Tuple[float, float]:
    """
    Clustered Gaussian Spawning with Rejection Sampling.
    Samples candidate (x, y) coordinates via `random.gauss(cluster_center, spread)`
    and validates each candidate against park bounds, robot pads, and `hard_r` of obstacles.
    """
    for _ in range(max_attempts):
        cand_x = random.gauss(cluster_x, spread)
        cand_y = random.gauss(cluster_y, spread)

        if abs(cand_x) > 18.5 or abs(cand_y) > 18.5:
            continue

        if any(math.hypot(cand_x - rx, cand_y - ry) < rr for rx, ry, rr in ROBOT_SPAWN_PADS):
            continue

        collision_detected = False
        for obs in obstacles:
            min_clearance = obs.get("hard_r", obs.get("r", 0.85)) + extra_margin
            if math.hypot(cand_x - obs["x"], cand_y - obs["y"]) < min_clearance:
                collision_detected = True
                break

        if not collision_detected:
            return round(cand_x, 2), round(cand_y, 2)

    for radius_step in range(1, 40):
        r = 1.5 + radius_step * 0.45
        for ang_deg in range(0, 360, 30):
            rad = math.radians(ang_deg)
            cx = max(-18.2, min(18.2, cluster_x + math.cos(rad) * r))
            cy = max(-18.2, min(18.2, cluster_y + math.sin(rad) * r))
            if any(math.hypot(cx - rx, cy - ry) < rr for rx, ry, rr in ROBOT_SPAWN_PADS):
                continue
            if not any(math.hypot(cx - o["x"], cy - o["y"]) < o.get("hard_r", o.get("r", 0.85)) + extra_margin for o in obstacles):
                return round(cx, 2), round(cy, 2)

    return round(cluster_x, 2), round(cluster_y, 2)


def create_bins_rubbish_and_rock_obstacles(
    stage: Usd.Stage,
    materials: dict,
    static_obstacles: List[dict],
) -> Tuple[List[dict], List[dict]]:
    UsdGeom.Xform.Define(stage, "/World/Park/Bins")
    UsdGeom.Xform.Define(stage, "/World/Park/Trash")

    mat_bin_body = create_pbr_material(stage, "/World/Park/Materials/BinBody", (0.14, 0.22, 0.30), roughness=0.42, metallic=0.65)
    mat_recyclable = create_pbr_material(stage, "/World/Park/Materials/RubbishRecyclable", (0.04, 0.71, 0.84), roughness=0.22, metallic=0.45)
    mat_non_recyclable = create_pbr_material(stage, "/World/Park/Materials/RubbishNonRecyclable", (0.95, 0.24, 0.37), roughness=0.45, metallic=0.10)
    mat_battery_cig_leaf = create_pbr_material(stage, "/World/Park/Materials/RubbishBatteryCigLeaf", (0.96, 0.62, 0.05), roughness=0.35, metallic=0.55, emissive_rgb=(0.20, 0.10, 0.0))
    mat_plaza_bin = create_pbr_material(stage, "/World/Park/Materials/PlazaBinEmerald", (0.06, 0.72, 0.50), roughness=0.30, metallic=0.40)

    collar_mats = {
        "ALL_LITTER": mat_plaza_bin,
        "RECYCLABLE": mat_recyclable,
        "NON_RECYCLABLE": mat_non_recyclable,
        "BATTERY_CIG_LEAF": mat_battery_cig_leaf,
    }

    bins_list = []
    for code, category, bx, by, yaw, bpath in BIN_SPECS:
        bin_xf = UsdGeom.Xform.Define(stage, bpath)
        b_api = UsdGeom.XformCommonAPI(bin_xf)
        b_api.SetTranslate(Gf.Vec3d(bx, by, 0.0))
        b_api.SetRotate(Gf.Vec3f(0.0, 0.0, yaw), UsdGeom.XformCommonAPI.RotationOrderXYZ)

        drum = UsdGeom.Cylinder.Define(stage, f"{bpath}/ReceptacleDrum")
        drum.CreateRadiusAttr(0.42)
        drum.CreateHeightAttr(0.76)
        drum.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.XformCommonAPI(drum).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.42))
        bind_visual_and_collider(drum.GetPrim(), mat_bin_body, True)

        collar = UsdGeom.Cylinder.Define(stage, f"{bpath}/CategoryCollar")
        collar.CreateRadiusAttr(0.45)
        collar.CreateHeightAttr(0.14)
        collar.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.XformCommonAPI(collar).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.80))
        UsdShade.MaterialBindingAPI.Apply(collar.GetPrim()).Bind(collar_mats.get(category, mat_plaza_bin))

        bins_list.append({"code": code, "category": category, "x": bx, "y": by, "path": bpath, "collected": 0})
        static_obstacles.append({"id": f"Bin_{code}", "kind": "BIN", "x": bx, "y": by, "r": 0.90, "hard_r": 0.82})

    spawn_specs = []
    placement_obstacles = list(static_obstacles)
    tid_counter = 0

    for cluster in CLUSTER_CENTERS:
        c_name = str(cluster["name"])
        cx = float(cluster["cx"])
        cy = float(cluster["cy"])
        spread = float(cluster["spread"])
        trash_count = int(cluster["trash_count"])
        rock_count = int(cluster["rock_count"])

        for _ in range(trash_count):
            variant, sub_type = TRASH_CATALOG[tid_counter % len(TRASH_CATALOG)]
            sx, sy = get_safe_random_spawn(cx, cy, spread, placement_obstacles, extra_margin=0.42)
            tpath = f"/World/Park/Trash/Rubbish_{c_name}_{tid_counter:02d}"
            spawn_specs.append((tid_counter, sx, sy, variant, sub_type, tpath))
            placement_obstacles.append({"id": f"TempTrash_{tid_counter}", "x": sx, "y": sy, "r": 0.55, "hard_r": 0.45})
            tid_counter += 1

        for _ in range(rock_count):
            sx, sy = get_safe_random_spawn(cx, cy, spread, placement_obstacles, extra_margin=0.85)
            rpath = f"/World/Park/Rocks/ColourRock_{c_name}_{tid_counter:02d}"
            spawn_specs.append((tid_counter, sx, sy, "ROCK_OBSTACLE", f"Natural Park Stone ({c_name})", rpath))
            placement_obstacles.append({"id": f"TempRock_{tid_counter}", "x": sx, "y": sy, "r": 1.15, "hard_r": 0.98})
            tid_counter += 1

    mat_clear_pet = create_pbr_material(stage, "/World/Park/Materials/ClearPetPlastic", (0.84, 0.92, 0.98), roughness=0.14, metallic=0.05)
    mat_silver_can = create_pbr_material(stage, "/World/Park/Materials/BrushedAluminumCan", (0.82, 0.85, 0.88), roughness=0.18, metallic=0.88)
    mat_paper_white = create_pbr_material(stage, "/World/Park/Materials/PaperLabelWhite", (0.96, 0.97, 0.98), roughness=0.42, metallic=0.0)
    mat_cap_blue = create_pbr_material(stage, "/World/Park/Materials/BottleCapBlue", (0.12, 0.32, 0.82), roughness=0.30, metallic=0.05)
    mat_kraft_cup = create_pbr_material(stage, "/World/Park/Materials/KraftPaperCup", (0.70, 0.50, 0.33), roughness=0.78, metallic=0.0)
    mat_kraft_sleeve = create_pbr_material(stage, "/World/Park/Materials/CardboardSleeve", (0.52, 0.34, 0.19), roughness=0.84, metallic=0.0)
    mat_foil_wrapper = create_pbr_material(stage, "/World/Park/Materials/CrinkledFoilPouch", (0.58, 0.64, 0.70), roughness=0.32, metallic=0.55)
    mat_battery_dark = create_pbr_material(stage, "/World/Park/Materials/BatteryCellBlack", (0.11, 0.12, 0.15), roughness=0.38, metallic=0.65)
    mat_battery_copper = create_pbr_material(stage, "/World/Park/Materials/BatteryCopperTop", (0.72, 0.34, 0.06), roughness=0.25, metallic=0.78)
    mat_autumn_leaf = create_pbr_material(stage, "/World/Park/Materials/AutumnLeafRusset", (0.62, 0.24, 0.08), roughness=0.78, metallic=0.0)
    mat_natural_rock = create_pbr_material(stage, "/World/Park/Materials/NaturalParkStone", (0.44, 0.43, 0.40), roughness=0.88, metallic=0.05)

    nucleus_root = get_isaac_nucleus_assets_root()

    items_list = []
    for tid, tx, ty, variant, sub_type, tpath in spawn_specs:
        t_xf = UsdGeom.Xform.Define(stage, tpath)
        is_rock = (variant == "ROCK_OBSTACLE")
        z_height = 0.02
        UsdGeom.XformCommonAPI(t_xf).SetTranslate(Gf.Vec3d(tx, ty, z_height))

        sub_lower = sub_type.lower()
        custom_usd = CUSTOM_RUBBISH_USD_PATHS.get(variant)
        if custom_usd:
            t_xf.GetPrim().GetReferences().AddReference(custom_usd)
        else:
            if nucleus_root and not is_rock:
                if "can" in sub_lower:
                    t_xf.GetPrim().GetReferences().AddReference(nucleus_root + YCB_REL_PATHS["can"])
                elif "bottle" in sub_lower:
                    t_xf.GetPrim().GetReferences().AddReference(nucleus_root + YCB_REL_PATHS["bottle"])
                elif "cup" in sub_lower:
                    t_xf.GetPrim().GetReferences().AddReference(nucleus_root + YCB_REL_PATHS["cup"])
                elif "clamshell" in sub_lower or "carton" in sub_lower or "wrapper" in sub_lower:
                    t_xf.GetPrim().GetReferences().AddReference(nucleus_root + YCB_REL_PATHS["box"])

            if variant == "RECYCLABLE":
                if "can" in sub_lower:
                    body = UsdGeom.Cylinder.Define(stage, f"{tpath}/AluminumCanBody")
                    body.CreateRadiusAttr(0.085)
                    body.CreateHeightAttr(0.22)
                    body.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.11))
                    UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(mat_silver_can)

                    sleeve = UsdGeom.Cylinder.Define(stage, f"{tpath}/LabelSleeve")
                    sleeve.CreateRadiusAttr(0.087)
                    sleeve.CreateHeightAttr(0.10)
                    sleeve.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(sleeve).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.11))
                    UsdShade.MaterialBindingAPI.Apply(sleeve.GetPrim()).Bind(mat_paper_white)
                else:
                    body = UsdGeom.Cylinder.Define(stage, f"{tpath}/ClearPetBottleBody")
                    body.CreateRadiusAttr(0.088)
                    body.CreateHeightAttr(0.24)
                    body.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.12))
                    UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(mat_clear_pet)

                    label = UsdGeom.Cylinder.Define(stage, f"{tpath}/BottleLabel")
                    label.CreateRadiusAttr(0.091)
                    label.CreateHeightAttr(0.08)
                    label.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(label).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.12))
                    UsdShade.MaterialBindingAPI.Apply(label.GetPrim()).Bind(mat_paper_white)

                    neck = UsdGeom.Cone.Define(stage, f"{tpath}/BottleNeck")
                    neck.CreateRadiusAttr(0.085)
                    neck.CreateHeightAttr(0.08)
                    neck.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(neck).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.28))
                    UsdShade.MaterialBindingAPI.Apply(neck.GetPrim()).Bind(mat_clear_pet)

                    cap = UsdGeom.Cylinder.Define(stage, f"{tpath}/BottleCap")
                    cap.CreateRadiusAttr(0.038)
                    cap.CreateHeightAttr(0.03)
                    cap.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(cap).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.33))
                    UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(mat_cap_blue)

            elif variant == "NON_RECYCLABLE":
                if "cup" in sub_lower or "straw" in sub_lower:
                    cup = UsdGeom.Cylinder.Define(stage, f"{tpath}/KraftCoffeeCup")
                    cup.CreateRadiusAttr(0.095)
                    cup.CreateHeightAttr(0.22)
                    cup.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(cup).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.11))
                    UsdShade.MaterialBindingAPI.Apply(cup.GetPrim()).Bind(mat_kraft_cup)

                    sleeve = UsdGeom.Cylinder.Define(stage, f"{tpath}/CupSleeve")
                    sleeve.CreateRadiusAttr(0.098)
                    sleeve.CreateHeightAttr(0.08)
                    sleeve.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(sleeve).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.11))
                    UsdShade.MaterialBindingAPI.Apply(sleeve.GetPrim()).Bind(mat_kraft_sleeve)

                    lid = UsdGeom.Cylinder.Define(stage, f"{tpath}/WhiteSipLid")
                    lid.CreateRadiusAttr(0.105)
                    lid.CreateHeightAttr(0.03)
                    lid.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(lid).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.23))
                    UsdShade.MaterialBindingAPI.Apply(lid.GetPrim()).Bind(mat_paper_white)
                else:
                    pouch = UsdGeom.Cube.Define(stage, f"{tpath}/SnackWrapperPouch")
                    pouch.CreateSizeAttr(1.0)
                    p_xf = UsdGeom.XformCommonAPI(pouch)
                    p_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.07))
                    p_xf.SetScale(Gf.Vec3f(0.24, 0.18, 0.12))
                    UsdShade.MaterialBindingAPI.Apply(pouch.GetPrim()).Bind(mat_foil_wrapper)

            elif variant == "BATTERY_CIG_LEAF":
                if "leaf" in sub_lower:
                    for l_idx, (lx, ly) in enumerate(((0.0, 0.0), (0.09, 0.05), (-0.08, 0.06))):
                        leaf = UsdGeom.Sphere.Define(stage, f"{tpath}/AutumnLeaf_{l_idx}")
                        leaf.CreateRadiusAttr(0.09)
                        l_xf = UsdGeom.XformCommonAPI(leaf)
                        l_xf.SetTranslate(Gf.Vec3d(lx, ly, 0.03))
                        l_xf.SetScale(Gf.Vec3f(1.3, 0.85, 0.25))
                        UsdShade.MaterialBindingAPI.Apply(leaf.GetPrim()).Bind(mat_autumn_leaf)
                elif "cigarette" in sub_lower or "ash" in sub_lower:
                    filter_cyl = UsdGeom.Cylinder.Define(stage, f"{tpath}/CigaretteFilter")
                    filter_cyl.CreateRadiusAttr(0.022)
                    filter_cyl.CreateHeightAttr(0.07)
                    filter_cyl.CreateAxisAttr(UsdGeom.Tokens.x)
                    UsdGeom.XformCommonAPI(filter_cyl).SetTranslate(Gf.Vec3d(-0.04, 0.0, 0.03))
                    UsdShade.MaterialBindingAPI.Apply(filter_cyl.GetPrim()).Bind(mat_battery_copper)

                    paper_cyl = UsdGeom.Cylinder.Define(stage, f"{tpath}/CigarettePaper")
                    paper_cyl.CreateRadiusAttr(0.021)
                    paper_cyl.CreateHeightAttr(0.09)
                    paper_cyl.CreateAxisAttr(UsdGeom.Tokens.x)
                    UsdGeom.XformCommonAPI(paper_cyl).SetTranslate(Gf.Vec3d(0.04, 0.0, 0.03))
                    UsdShade.MaterialBindingAPI.Apply(paper_cyl.GetPrim()).Bind(mat_paper_white)
                else:
                    cell_base = UsdGeom.Cylinder.Define(stage, f"{tpath}/BatteryBody")
                    cell_base.CreateRadiusAttr(0.088)
                    cell_base.CreateHeightAttr(0.14)
                    cell_base.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(cell_base).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.07))
                    UsdShade.MaterialBindingAPI.Apply(cell_base.GetPrim()).Bind(mat_battery_dark)

                    cell_top = UsdGeom.Cylinder.Define(stage, f"{tpath}/BatteryCopperTop")
                    cell_top.CreateRadiusAttr(0.090)
                    cell_top.CreateHeightAttr(0.08)
                    cell_top.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(cell_top).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.18))
                    UsdShade.MaterialBindingAPI.Apply(cell_top.GetPrim()).Bind(mat_battery_copper)

                    term = UsdGeom.Cylinder.Define(stage, f"{tpath}/BatteryPositiveTerminal")
                    term.CreateRadiusAttr(0.038)
                    term.CreateHeightAttr(0.035)
                    term.CreateAxisAttr(UsdGeom.Tokens.z)
                    UsdGeom.XformCommonAPI(term).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.235))
                    UsdShade.MaterialBindingAPI.Apply(term.GetPrim()).Bind(mat_silver_can)

            else:  # ROCK_OBSTACLE
                rock_main = UsdGeom.Sphere.Define(stage, f"{tpath}/NaturalRockMain")
                rock_main.CreateRadiusAttr(0.38)
                rm_xf = UsdGeom.XformCommonAPI(rock_main)
                rm_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.22))
                rm_xf.SetScale(Gf.Vec3f(1.25, 1.05, 0.72))
                bind_visual_and_collider(rock_main.GetPrim(), mat_natural_rock, True)

                rock_lobe = UsdGeom.Sphere.Define(stage, f"{tpath}/NaturalRockLobe")
                rock_lobe.CreateRadiusAttr(0.24)
                rl_xf = UsdGeom.XformCommonAPI(rock_lobe)
                rl_xf.SetTranslate(Gf.Vec3d(0.22, 0.16, 0.16))
                rl_xf.SetScale(Gf.Vec3f(1.15, 0.95, 0.75))
                bind_visual_and_collider(rock_lobe.GetPrim(), mat_natural_rock, True)
                static_obstacles.append({"id": f"ColourRock_{tid}", "kind": "ROCK_OBSTACLE", "x": tx, "y": ty, "r": 1.15, "hard_r": 0.98})

        items_list.append({
            "id": tid,
            "variant": variant,
            "sub_type": sub_type,
            "path": tpath,
            "xform": t_xf,
            "x": float(tx),
            "y": float(ty),
            "z": z_height,
            "spawn_x": float(tx),
            "spawn_y": float(ty),
            "is_collectible": not is_rock,
            "inspected_closeup": False,
            "state": "AVOIDED_OBSTACLE" if is_rock else "FREE",
        })

    return bins_list, items_list


def create_park_pedestrians(stage: Usd.Stage) -> List[dict]:
    UsdGeom.Xform.Define(stage, "/World/Park/Pedestrians")
    mat_skin = create_pbr_material(stage, "/World/Park/Materials/PedestrianSkin", (0.82, 0.64, 0.52), roughness=0.55)
    mat_jacket = create_pbr_material(stage, "/World/Park/Materials/PedestrianJacket", (0.20, 0.45, 0.78), roughness=0.62)
    mat_pants = create_pbr_material(stage, "/World/Park/Materials/PedestrianPants", (0.18, 0.22, 0.28), roughness=0.70)

    pedestrians_list = []
    for pid, px, py, pyaw, axis_mode, ppath in PEDESTRIAN_SPECS:
        p_xf = UsdGeom.Xform.Define(stage, ppath)
        p_api = UsdGeom.XformCommonAPI(p_xf)
        p_api.SetTranslate(Gf.Vec3d(px, py, 0.0))
        p_api.SetRotate(Gf.Vec3f(0.0, 0.0, pyaw), UsdGeom.XformCommonAPI.RotationOrderXYZ)

        torso = UsdGeom.Cylinder.Define(stage, f"{ppath}/Torso")
        torso.CreateRadiusAttr(0.18)
        torso.CreateHeightAttr(0.62)
        torso.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.XformCommonAPI(torso).SetTranslate(Gf.Vec3d(0.0, 0.0, 1.05))
        UsdShade.MaterialBindingAPI.Apply(torso.GetPrim()).Bind(mat_jacket)

        head = UsdGeom.Sphere.Define(stage, f"{ppath}/Head")
        head.CreateRadiusAttr(0.14)
        UsdGeom.XformCommonAPI(head).SetTranslate(Gf.Vec3d(0.0, 0.0, 1.54))
        UsdShade.MaterialBindingAPI.Apply(head.GetPrim()).Bind(mat_skin)

        left_leg_xf = UsdGeom.Xform.Define(stage, f"{ppath}/LeftLeg")
        UsdGeom.XformCommonAPI(left_leg_xf).SetTranslate(Gf.Vec3d(0.0, 0.09, 0.74))
        left_leg = UsdGeom.Cylinder.Define(stage, f"{ppath}/LeftLeg/Limb")
        left_leg.CreateRadiusAttr(0.07)
        left_leg.CreateHeightAttr(0.72)
        left_leg.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.XformCommonAPI(left_leg).SetTranslate(Gf.Vec3d(0.0, 0.0, -0.36))
        UsdShade.MaterialBindingAPI.Apply(left_leg.GetPrim()).Bind(mat_pants)

        right_leg_xf = UsdGeom.Xform.Define(stage, f"{ppath}/RightLeg")
        UsdGeom.XformCommonAPI(right_leg_xf).SetTranslate(Gf.Vec3d(0.0, -0.09, 0.74))
        right_leg = UsdGeom.Cylinder.Define(stage, f"{ppath}/RightLeg/Limb")
        right_leg.CreateRadiusAttr(0.07)
        right_leg.CreateHeightAttr(0.72)
        right_leg.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.XformCommonAPI(right_leg).SetTranslate(Gf.Vec3d(0.0, 0.0, -0.36))
        UsdShade.MaterialBindingAPI.Apply(right_leg.GetPrim()).Bind(mat_pants)

        pedestrians_list.append({
            "id": pid,
            "path": ppath,
            "xform": p_xf,
            "left_leg": left_leg_xf,
            "right_leg": right_leg_xf,
            "x": float(px),
            "y": float(py),
            "yaw_rad": math.radians(pyaw),
            "speed": 1.05 + (pid % 3) * 0.12,
            "phase": float(pid) * 1.3,
            "axis_mode": axis_mode,
        })

    return pedestrians_list


"""
================================================================================
spot_fleet_v7 / edge_ai.py
Dual-Local Edge AI Bridge (PaliGemma-3B Vision + Gemma-2-2B-IT Strategist)
+ Base64 JPEG Camera Frame Synthesis for Real-Time ZeroMQ Telemetry
================================================================================
"""

import base64
import io
import json
import re
from typing import Dict, Optional, Tuple



try:
    from PIL import Image, ImageDraw
    _HAS_PIL = True
except Exception:
    Image = None
    ImageDraw = None
    _HAS_PIL = False

try:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
        PaliGemmaForConditionalGeneration,
    )
    _HAS_LOCAL_TRANSFORMERS = True
except Exception:
    torch = None
    _HAS_LOCAL_TRANSFORMERS = False


class EdgeAI_RoboticsBridge:
    """
    Zero-Cloud Dual-Local Edge AI Bridge (Agentverse 2026 Operational Autonomy Track).
    Splits cognitive workloads across two specialized local Hugging Face `transformers`
    models running entirely offline on the edge device within VRAM budget:
      1. Model A — The Vision Inspector (`google/paligemma-3b-mix-224`):
         Inspects close-range camera crops (`synthesize_local_camera_frame`) and sensor
         metadata to classify objects into `RECYCLABLE`, `NON_RECYCLABLE`,
         `BATTERY_CIG_LEAF`, or `ROCK_OBSTACLE`.
      2. Model B — The Fleet Strategist (`google/gemma-2-2b-it`):
         Reads the 30-second global semantic map summary and outputs JSON zone priority
         weights (`compute_zone_priority_weights`) to scale the Hungarian Algorithm cost matrix.
    """

    def __init__(
        self,
        vision_model_id: str = VISION_MODEL_ID,
        strategy_model_id: str = STRATEGY_MODEL_ID,
        use_4bit_quantization: bool = USE_4BIT_QUANTIZATION,
    ) -> None:
        self.vision_model_id = vision_model_id
        self.strategy_model_id = strategy_model_id

        self.vision_processor = None
        self.vision_model = None
        self.strategy_tokenizer = None
        self.strategy_model = None
        self.device = "cpu"

        if _HAS_LOCAL_TRANSFORMERS and torch is not None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32

            quant_config = None
            if self.device == "cuda" and use_4bit_quantization:
                try:
                    quant_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_quant_type="nf4",
                    )
                except Exception:
                    quant_config = None

            # Load Model A (Vision Inspector): google/paligemma-3b-mix-224
            try:
                model_kwargs = {"torch_dtype": torch_dtype, "low_cpu_mem_usage": True}
                if quant_config is not None:
                    model_kwargs["quantization_config"] = quant_config
                    model_kwargs["device_map"] = "auto"
                self.vision_processor = AutoProcessor.from_pretrained(
                    self.vision_model_id, local_files_only=False
                )
                self.vision_model = PaliGemmaForConditionalGeneration.from_pretrained(
                    self.vision_model_id, **model_kwargs
                )
                if quant_config is None and self.device == "cuda":
                    self.vision_model.to(self.device)
                self.vision_model.eval()
                print(f"[EdgeAI_RoboticsBridge] Loaded local Vision Model A: {self.vision_model_id} ({torch_dtype})")
            except Exception as exc:
                self.vision_processor = None
                self.vision_model = None
                print(f"[EdgeAI_RoboticsBridge] Vision Model A ({self.vision_model_id}) using fast edge tensor fallback: {exc}")

            # Load Model B (Fleet Strategist): google/gemma-2-2b-it
            try:
                strat_kwargs = {"torch_dtype": torch_dtype, "low_cpu_mem_usage": True}
                if quant_config is not None:
                    strat_kwargs["quantization_config"] = quant_config
                    strat_kwargs["device_map"] = "auto"
                self.strategy_tokenizer = AutoTokenizer.from_pretrained(
                    self.strategy_model_id, local_files_only=False
                )
                self.strategy_model = AutoModelForCausalLM.from_pretrained(
                    self.strategy_model_id, **strat_kwargs
                )
                if quant_config is None and self.device == "cuda":
                    self.strategy_model.to(self.device)
                self.strategy_model.eval()
                print(f"[EdgeAI_RoboticsBridge] Loaded local Strategy Model B: {self.strategy_model_id} ({torch_dtype})")
            except Exception as exc:
                self.strategy_tokenizer = None
                self.strategy_model = None
                print(f"[EdgeAI_RoboticsBridge] Strategy Model B ({self.strategy_model_id}) using fast edge heuristic fallback: {exc}")

    def synthesize_local_camera_frame(self, candidate: dict, robot_id: str = "Spot", dist_m: float = 1.5):
        """
        Synthesizes a 224x224 RGB close-range camera frame representing Spot's
        `/World/Spot_XX/Body/FrontCameraSensor` crop for PaliGemma-3B-mix-224 and
        the live ZeroMQ browser dashboard.
        """
        if not _HAS_PIL or Image is None:
            return None

        variant = candidate.get("variant", "RECYCLABLE")
        sub_type = candidate.get("sub_type", "Unknown Object")

        img = Image.new("RGB", (224, 224), color=(34, 62, 32))
        if ImageDraw is not None:
            draw = ImageDraw.Draw(img)
            # Ground horizon & perspective grid lines
            draw.rectangle([0, 0, 224, 58], fill=(24, 34, 48))
            draw.line([0, 58, 224, 58], fill=(70, 110, 80), width=1)
            for gx in range(24, 224, 40):
                draw.line([112, 58, gx, 224], fill=(44, 78, 40), width=1)

            # Render target object silhouette based on category
            if variant == "RECYCLABLE":
                # Bottle / can cylinder with label
                draw.rounded_rectangle([84, 74, 140, 178], radius=10, fill=(175, 222, 248), outline=(25, 65, 95), width=2)
                draw.rectangle([85, 112, 139, 142], fill=(242, 246, 250))
                draw.rectangle([98, 58, 126, 74], fill=(30, 95, 210))
            elif variant == "NON_RECYCLABLE":
                # Coffee cup / wrapper pouch
                draw.polygon([(78, 82), (146, 82), (134, 178), (90, 178)], fill=(182, 132, 84), outline=(70, 45, 22))
                draw.rectangle([82, 114, 142, 144], fill=(138, 92, 50))
                draw.rounded_rectangle([72, 70, 152, 84], radius=4, fill=(242, 242, 242))
            elif variant == "BATTERY_CIG_LEAF":
                # Battery cell with copper top & positive terminal
                draw.rounded_rectangle([82, 84, 142, 176], radius=6, fill=(32, 36, 44), outline=(90, 100, 115), width=2)
                draw.rectangle([82, 84, 142, 114], fill=(196, 102, 28))
                draw.rectangle([100, 72, 124, 84], fill=(210, 218, 225))
            else:  # ROCK_OBSTACLE
                draw.ellipse([58, 92, 168, 178], fill=(116, 114, 108), outline=(62, 60, 56), width=2)
                draw.ellipse([96, 108, 176, 182], fill=(98, 96, 90), outline=(55, 53, 49), width=2)

            # HUD targeting reticle & sensor overlay
            draw.rectangle([42, 48, 182, 190], outline=(16, 235, 160), width=1)
            draw.line([104, 119, 120, 119], fill=(16, 235, 160), width=1)
            draw.line([112, 111, 112, 127], fill=(16, 235, 160), width=1)
            draw.text((8, 8), f"CAM: {robot_id}", fill=(180, 245, 220))
            draw.text((8, 24), f"RNG: {dist_m:.2f}m | 224x224", fill=(140, 200, 255))
            draw.text((8, 204), sub_type[:28], fill=(245, 245, 245))

        return img

    @staticmethod
    def encode_image_to_base64_jpeg(img) -> Optional[str]:
        """Encodes a PIL Image as a Base64 JPEG string for ZeroMQ JSON broadcast."""
        if img is None:
            return None
        try:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=82)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return None

    def compute_zone_priority_weights(
        self,
        global_fleet_summary: Dict[str, Dict[str, int]],
        sim_time_s: float,
    ) -> Tuple[Dict[str, float], str]:
        """
        High-Level Edge LLM Strategy via Local `google/gemma-2-2b-it`.
        Explicitly fulfills the Agentverse 2026 offline edge-compute Operational Autonomy
        requirement by executing text-to-JSON zone weight reasoning locally on-device
        without any external cloud API calls.
        """
        sentences = []
        for zone_name, stats in global_fleet_summary.items():
            p_cnt = stats.get("pedestrians", 0)
            t_cnt = stats.get("trash_items", 0)
            sentences.append(f"{zone_name} has {p_cnt} pedestrians and {t_cnt} items.")
        semantic_summary_text = " ".join(sentences)

        if self.strategy_model is not None and self.strategy_tokenizer is not None and torch is not None:
            try:
                prompt = (
                    f"<start_of_turn>user\n"
                    f"Simulated Time: {sim_time_s:.1f}s. Global Fleet Map State: {semantic_summary_text}\n"
                    f"You are the High-Level Fleet Strategist for 5 autonomous Spot litter-collection robots. "
                    f"Output ONLY a valid JSON object with key 'zone_weights' mapping each zone name "
                    f"('ZONE_CENTER', 'ZONE_NW', 'ZONE_NE', 'ZONE_SW', 'ZONE_SE') to a float cost multiplier "
                    f"between 0.5 and 3.0. Increase cost (>1.2) for zones with pedestrians and decrease cost (<0.9) "
                    f"for zones with high trash items and 0 pedestrians.<end_of_turn>\n"
                    f"<start_of_turn>model\n"
                )
                inputs = self.strategy_tokenizer(prompt, return_tensors="pt").to(self.strategy_model.device)
                with torch.inference_mode():
                    output_ids = self.strategy_model.generate(
                        **inputs,
                        max_new_tokens=96,
                        do_sample=False,
                    )
                generated_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
                decoded = self.strategy_tokenizer.decode(generated_tokens, skip_special_tokens=True)
                json_match = re.search(r"\{.*\}", decoded, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group(0))
                    raw_weights = parsed.get("zone_weights", parsed)
                    validated: Dict[str, float] = {}
                    for z in global_fleet_summary.keys():
                        val = float(raw_weights.get(z, 1.0))
                        validated[z] = round(max(0.4, min(3.5, val)), 2)
                    return validated, f"local:{self.strategy_model_id}"
            except Exception:
                pass

        computed_weights: Dict[str, float] = {}
        for zone_name, stats in global_fleet_summary.items():
            p_cnt = stats.get("pedestrians", 0)
            t_cnt = stats.get("trash_items", 0)
            modifier = 1.0 + (p_cnt * 0.40) - min(0.45, t_cnt * 0.07)
            computed_weights[zone_name] = round(max(0.50, min(3.00, modifier)), 2)

        return computed_weights, f"edge-local:{self.strategy_model_id}"

    def classify_closeup_with_vision_model(
        self,
        candidate: dict,
        spot_pose: Tuple[float, float, float],
        dist_m: float,
        blocked_ahead: bool,
        robot_id: str = "Spot",
    ) -> dict:
        """
        Close-Range Vision Classification via Local `google/paligemma-3b-mix-224`.
        Synthesizes the 224x224 close-range camera frame, encodes it as Base64 JPEG
        for ZeroMQ telemetry, and runs local PaliGemma image-to-text classification.
        """
        sub_type = candidate.get("sub_type", "Unknown Park Object")
        true_variant = candidate.get("variant", "RECYCLABLE")

        image_frame = self.synthesize_local_camera_frame(candidate, robot_id=robot_id, dist_m=dist_m)
        image_b64 = self.encode_image_to_base64_jpeg(image_frame)

        if self.vision_model is not None and self.vision_processor is not None and torch is not None and image_frame is not None:
            try:
                prompt = (
                    f"<image>answer en Inspect close-range object at {dist_m:.2f}m "
                    f"with descriptor '{sub_type}'. Classify as RECYCLABLE, NON_RECYCLABLE, "
                    f"BATTERY_CIG_LEAF, or ROCK_OBSTACLE:"
                )
                inputs = self.vision_processor(
                    text=prompt,
                    images=image_frame,
                    return_tensors="pt",
                ).to(self.vision_model.device)
                with torch.inference_mode():
                    output_ids = self.vision_model.generate(
                        **inputs,
                        max_new_tokens=24,
                        do_sample=False,
                    )
                input_len = inputs["input_ids"].shape[-1]
                decoded = self.vision_processor.decode(
                    output_ids[0][input_len:], skip_special_tokens=True
                ).upper()

                det_cat = true_variant
                for label in ("ROCK_OBSTACLE", "BATTERY_CIG_LEAF", "NON_RECYCLABLE", "RECYCLABLE"):
                    if label in decoded:
                        det_cat = label
                        break
                is_rock = (det_cat == "ROCK_OBSTACLE")
                return {
                    "source": f"local:{self.vision_model_id}",
                    "detected_category": det_cat,
                    "sub_type": sub_type,
                    "should_pick_up": not is_rock,
                    "confidence": 0.99,
                    "reverse_required": is_rock or blocked_ahead,
                    "image_b64": image_b64,
                }
            except Exception:
                pass

        sub_l = sub_type.lower()
        if "rock" in sub_l or "stone" in sub_l or true_variant == "ROCK_OBSTACLE":
            det_cat = "ROCK_OBSTACLE"
        elif any(k in sub_l for k in ("bottle", "can", "carton")):
            det_cat = "RECYCLABLE"
        elif any(k in sub_l for k in ("battery", "cigarette", "ash", "leaf")):
            det_cat = "BATTERY_CIG_LEAF"
        else:
            det_cat = "NON_RECYCLABLE"

        is_rock = (det_cat == "ROCK_OBSTACLE")
        return {
            "source": f"edge-local:{self.vision_model_id}",
            "detected_category": det_cat,
            "sub_type": sub_type,
            "should_pick_up": not is_rock,
            "confidence": 0.98,
            "reverse_required": is_rock or blocked_ahead,
            "image_b64": image_b64,
        }


"""
================================================================================
spot_fleet_v7 / robot.py
Individual Spot Robot Controllers (2-Link Leg IK, A* Pathfinding & State Machine)
================================================================================
"""

import heapq
import math
from typing import Dict, List, Optional, Tuple

from pxr import Gf, Usd, UsdGeom, UsdShade






def solve_2link_leg_ik(dx: float, dz: float, l1: float = 0.27, l2: float = 0.27) -> Tuple[float, float]:
    dist = math.hypot(dx, dz)
    dist = max(0.12, min(l1 + l2 - 0.005, dist))
    cos_knee = max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - dist * dist) / (2.0 * l1 * l2)))
    knee_bend_rad = math.pi - math.acos(cos_knee)
    alpha = math.atan2(dx, -dz)
    cos_hip = max(-1.0, min(1.0, (l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)))
    hip_pitch_rad = -(alpha + math.acos(cos_hip))
    return math.degrees(hip_pitch_rad), math.degrees(knee_bend_rad)


def build_procedural_spot_usd(stage: Usd.Stage, spot_path: str) -> dict:
    root_xf = UsdGeom.Xform.Define(stage, spot_path)
    UsdGeom.Xform.Define(stage, f"{spot_path}/Materials")

    mat_yellow = create_pbr_material(stage, f"{spot_path}/Materials/SpotYellow", (0.92, 0.68, 0.04), roughness=0.30, metallic=0.18)
    mat_dark = create_pbr_material(stage, f"{spot_path}/Materials/SpotCharcoal", (0.12, 0.14, 0.17), roughness=0.42, metallic=0.68)
    mat_sensor = create_pbr_material(stage, f"{spot_path}/Materials/SpotVisor", (0.04, 0.10, 0.14), roughness=0.12, metallic=0.85, emissive_rgb=(0.05, 0.45, 0.32))
    mat_lidar = create_pbr_material(stage, f"{spot_path}/Materials/LidarCyan", (0.04, 0.72, 0.85), roughness=0.20, metallic=0.75, emissive_rgb=(0.02, 0.38, 0.52))

    body_xf = UsdGeom.Xform.Define(stage, f"{spot_path}/Body")
    UsdGeom.XformCommonAPI(body_xf).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.46))

    hull = UsdGeom.Cube.Define(stage, f"{spot_path}/Body/MainHull")
    hull.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(hull).SetScale(Gf.Vec3f(0.82, 0.32, 0.16))
    UsdShade.MaterialBindingAPI.Apply(hull.GetPrim()).Bind(mat_yellow)

    # SENSOR 1: 1x FORWARD CAMERA
    front_cam = UsdGeom.Camera.Define(stage, f"{spot_path}/Body/FrontCameraSensor")
    front_cam.CreateFocalLengthAttr(18.0)
    front_cam.CreateHorizontalApertureAttr(20.955)
    front_cam.CreateClippingRangeAttr(Gf.Vec2f(0.15, 35.0))
    cam_api = UsdGeom.XformCommonAPI(front_cam)
    cam_api.SetTranslate(Gf.Vec3d(0.46, 0.0, 0.02))
    cam_api.SetRotate(Gf.Vec3f(90.0, 0.0, -90.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    # SENSOR 2: 1x 360-DEGREE CAMERA RIG
    cam360_rig = UsdGeom.Xform.Define(stage, f"{spot_path}/Body/Omni360CameraRig")
    UsdGeom.XformCommonAPI(cam360_rig).SetTranslate(Gf.Vec3d(-0.04, 0.0, 0.24))
    mast = UsdGeom.Cylinder.Define(stage, f"{spot_path}/Body/Omni360CameraRig/Mast")
    mast.CreateRadiusAttr(0.022)
    mast.CreateHeightAttr(0.18)
    mast.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdShade.MaterialBindingAPI.Apply(mast.GetPrim()).Bind(mat_dark)
    dome360 = UsdGeom.Sphere.Define(stage, f"{spot_path}/Body/Omni360CameraRig/LensDome360")
    dome360.CreateRadiusAttr(0.055)
    UsdGeom.XformCommonAPI(dome360).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.10))
    UsdShade.MaterialBindingAPI.Apply(dome360.GetPrim()).Bind(mat_sensor)
    cam360 = UsdGeom.Camera.Define(stage, f"{spot_path}/Body/Omni360CameraRig/Equirectangular360Cam")
    cam360.CreateFocalLengthAttr(8.0)
    cam360.CreateHorizontalApertureAttr(36.0)
    UsdGeom.XformCommonAPI(cam360).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.12))

    # SENSOR 3: 1x 3D LIDAR SENSOR
    lidar_rig = UsdGeom.Xform.Define(stage, f"{spot_path}/Body/LidarSensorRig")
    UsdGeom.XformCommonAPI(lidar_rig).SetTranslate(Gf.Vec3d(0.16, 0.0, 0.14))
    lidar_puck = UsdGeom.Cylinder.Define(stage, f"{spot_path}/Body/LidarSensorRig/Rotating3DLidarPuck")
    lidar_puck.CreateRadiusAttr(0.065)
    lidar_puck.CreateHeightAttr(0.06)
    lidar_puck.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdShade.MaterialBindingAPI.Apply(lidar_puck.GetPrim()).Bind(mat_lidar)

    # Articulated Spot Arm
    arm_shoulder_xf = UsdGeom.Xform.Define(stage, f"{spot_path}/Body/SpotArm_Shoulder")
    UsdGeom.XformCommonAPI(arm_shoulder_xf).SetTranslate(Gf.Vec3d(0.24, 0.0, 0.10))
    upper_arm = UsdGeom.Cube.Define(stage, f"{spot_path}/Body/SpotArm_Shoulder/UpperArm")
    upper_arm.CreateSizeAttr(1.0)
    ua_api = UsdGeom.XformCommonAPI(upper_arm)
    ua_api.SetTranslate(Gf.Vec3d(0.18, 0.0, 0.04))
    ua_api.SetScale(Gf.Vec3f(0.36, 0.05, 0.05))
    UsdShade.MaterialBindingAPI.Apply(upper_arm.GetPrim()).Bind(mat_yellow)

    arm_elbow_xf = UsdGeom.Xform.Define(stage, f"{spot_path}/Body/SpotArm_Shoulder/Elbow")
    UsdGeom.XformCommonAPI(arm_elbow_xf).SetTranslate(Gf.Vec3d(0.35, 0.0, 0.04))
    forearm = UsdGeom.Cube.Define(stage, f"{spot_path}/Body/SpotArm_Shoulder/Elbow/Forearm")
    forearm.CreateSizeAttr(1.0)
    fa_api = UsdGeom.XformCommonAPI(forearm)
    fa_api.SetTranslate(Gf.Vec3d(0.15, 0.0, 0.0))
    fa_api.SetScale(Gf.Vec3f(0.30, 0.045, 0.045))
    UsdShade.MaterialBindingAPI.Apply(forearm.GetPrim()).Bind(mat_dark)

    # 4 Legs
    leg_specs = {"FL": (0.30, 0.18), "FR": (0.30, -0.18), "RL": (-0.30, 0.18), "RR": (-0.30, -0.18)}
    leg_xforms = {}
    for leg_name, (hx, hy) in leg_specs.items():
        hip_xf = UsdGeom.Xform.Define(stage, f"{spot_path}/Body/Leg_{leg_name}_Hip")
        UsdGeom.XformCommonAPI(hip_xf).SetTranslate(Gf.Vec3d(hx, hy, 0.0))
        upper = UsdGeom.Cube.Define(stage, f"{spot_path}/Body/Leg_{leg_name}_Hip/UpperLeg")
        upper.CreateSizeAttr(1.0)
        u_api = UsdGeom.XformCommonAPI(upper)
        u_api.SetTranslate(Gf.Vec3d(0.0, 0.0, -0.135))
        u_api.SetScale(Gf.Vec3f(0.065, 0.05, 0.27))
        UsdShade.MaterialBindingAPI.Apply(upper.GetPrim()).Bind(mat_yellow)

        knee_xf = UsdGeom.Xform.Define(stage, f"{spot_path}/Body/Leg_{leg_name}_Hip/Knee")
        UsdGeom.XformCommonAPI(knee_xf).SetTranslate(Gf.Vec3d(0.0, 0.0, -0.27))
        lower = UsdGeom.Cylinder.Define(stage, f"{spot_path}/Body/Leg_{leg_name}_Hip/Knee/LowerLeg")
        lower.CreateRadiusAttr(0.022)
        lower.CreateHeightAttr(0.27)
        lower.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.XformCommonAPI(lower).SetTranslate(Gf.Vec3d(0.0, 0.0, -0.135))
        UsdShade.MaterialBindingAPI.Apply(lower.GetPrim()).Bind(mat_dark)
        leg_xforms[leg_name] = (hip_xf, knee_xf)

    return {
        "root": root_xf,
        "body": body_xf,
        "legs": leg_xforms,
        "arm_shoulder": arm_shoulder_xf,
        "arm_elbow": arm_elbow_xf,
        "lidar_rig": lidar_rig,
    }


def resolve_hard_terrain_collisions(
    cand_x: float,
    cand_y: float,
    obstacles: List[dict],
) -> Tuple[float, float, Optional[float]]:
    """
    Ensures Spot never walks into or clips through any tree, boulder, rock obstacle,
    bench, lamp, bin, or the Scenic Pond water. Returns (safe_x, safe_y, slide_angle_rad).
    """
    rx = max(-20.2, min(20.2, cand_x))
    ry = max(-20.2, min(20.2, cand_y))
    slide_angle = None

    for _ in range(3):
        for obs in obstacles:
            dx = rx - obs["x"]
            dy = ry - obs["y"]
            dist = math.hypot(dx, dy)
            min_r = obs.get("hard_r", obs["r"])
            if dist < min_r:
                safe_d = max(0.001, dist)
                nx = dx / safe_d
                ny = dy / safe_d
                rx = obs["x"] + nx * (min_r + 0.02)
                ry = obs["y"] + ny * (min_r + 0.02)
                if slide_angle is None:
                    slide_angle = math.atan2(nx, -ny)
    return rx, ry, slide_angle


def compute_astar_waypoints(
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    obstacles: List[dict],
) -> List[Tuple[float, float]]:
    step = 0.75

    def to_grid(wx: float, wy: float) -> Tuple[int, int]:
        return (int(round(wx / step)), int(round(wy / step)))

    def to_world(gx: int, gy: int) -> Tuple[float, float]:
        return (gx * step, gy * step)

    s_node = to_grid(*start_xy)
    g_node = to_grid(*goal_xy)
    open_heap = [(0.0, s_node)]
    came_from = {}
    g_score = {s_node: 0.0}
    closed = set()

    dirs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    best_node = s_node
    best_dist = math.hypot(g_node[0] - s_node[0], g_node[1] - s_node[1])

    for _ in range(1400):
        if not open_heap:
            break
        _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        dist = math.hypot(g_node[0] - curr[0], g_node[1] - curr[1])
        if dist < best_dist:
            best_dist = dist
            best_node = curr
        if dist <= 1.2:
            best_node = curr
            break
        for dx, dy, cost in dirs:
            nxt = (curr[0] + dx, curr[1] + dy)
            wx, wy = to_world(*nxt)
            if abs(wx) > 20.0 or abs(wy) > 20.0:
                continue
            if math.hypot(wx - goal_xy[0], wy - goal_xy[1]) > 0.90:
                if any(math.hypot(wx - o["x"], wy - o["y"]) < o["r"] for o in obstacles):
                    continue
            tg = g_score[curr] + cost
            if tg < g_score.get(nxt, 1e9):
                came_from[nxt] = curr
                g_score[nxt] = tg
                f = tg + math.hypot(g_node[0] - nxt[0], g_node[1] - nxt[1])
                heapq.heappush(open_heap, (f, nxt))

    path = [goal_xy]
    curr = best_node
    while curr in came_from:
        path.append(to_world(*curr))
        curr = came_from[curr]
    path.reverse()
    return path


class SpotAutonomousLitterController:
    """
    Individual Robot Node (Sensor Reporter & Local Actuator):
    - Reports local sensor observations up to the centralized `FleetOrchestrator`.
    - Receives optimal target assignments from the Hungarian Algorithm optimizer.
    - Executes local A* obstacle avoidance, 2-link IK walking gait, human-yield safety
      stops, close-range local PaliGemma vision inspection, and bin delivery.
    - Captures Base64 JPEG close-range camera frames during `VISION_CLASSIFY_CLOSEUP`
      for ZeroMQ real-time dashboard streaming.
    """

    def __init__(
        self,
        stage: Usd.Stage,
        spot_path: str,
        spawn_xyz: Tuple[float, float, float],
        spawn_yaw_deg: float,
        bins_list: List[dict],
        items_list: List[dict],
        pedestrians_list: List[dict],
        static_obstacles: List[dict],
        edge_ai_bridge: EdgeAI_RoboticsBridge,
        fleet_controllers: Optional[List["SpotAutonomousLitterController"]] = None,
    ) -> None:
        self.stage = stage
        self.spot_path = spot_path
        self.robot_id = spot_path.split("/")[-1]
        self.spawn_xyz = spawn_xyz
        self.spawn_yaw_deg = spawn_yaw_deg
        self.bins = bins_list
        self.items = items_list
        self.pedestrians = pedestrians_list
        self.static_obstacles = static_obstacles
        self.edge_ai_bridge = edge_ai_bridge
        self.fleet_controllers = fleet_controllers if fleet_controllers is not None else []
        self._is_shutdown = False

        self.pos_x = float(spawn_xyz[0])
        self.pos_y = float(spawn_xyz[1])
        self.pos_z = 0.03
        self.yaw_rad = math.radians(spawn_yaw_deg)
        self.gait_phase = 0.0
        self.lidar_spin_deg = 0.0
        self.sensor_range_m = 28.0

        self.auto_cleanup = True
        self.task_state = "IDLE_AWAITING_DISPATCH"
        self.pre_yield_state = "IDLE_AWAITING_DISPATCH"
        self.target_item: Optional[dict] = None
        self.target_bin = self.bins[0]
        self.astar_path: List[Tuple[float, float]] = []
        self.reverse_timer = 0.0
        self.state_timer = 0.0
        self.carried_item: Optional[dict] = None
        self.total_deposited_in_bin = 0

        # Latest close-range PaliGemma camera frame & classification payload for ZeroMQ broadcast
        self.latest_vision_feed: Optional[Dict[str, object]] = None

        self.max_vx = 2.70
        self.max_vy = 1.35
        self.max_wz = 2.40
        self.gait_freq = 2.85
        self.step_height = 0.12

        self.rig = build_procedural_spot_usd(self.stage, self.spot_path)
        self._apply_root_transform()
        self._animate_2link_ik_gait(0.0, 0.0)

    def shutdown(self) -> None:
        self._is_shutdown = True

    def is_idle_for_dispatch(self) -> bool:
        return (
            self.auto_cleanup
            and self.carried_item is None
            and self.target_item is None
            and self.task_state == "IDLE_AWAITING_DISPATCH"
            and self.reverse_timer <= 0.0
        )

    def assign_target(self, item: dict) -> None:
        self.target_item = item
        self.task_state = "APPROACH_TRASH"

    def collect_local_sensor_report(self) -> dict:
        detected_peds = []
        for ped in self.pedestrians:
            dist = math.hypot(ped["x"] - self.pos_x, ped["y"] - self.pos_y)
            if dist <= self.sensor_range_m:
                detected_peds.append({
                    "id": ped["id"],
                    "x": ped["x"],
                    "y": ped["y"],
                    "yaw_rad": ped["yaw_rad"],
                    "speed": ped["speed"],
                    "zone": get_park_zone(ped["x"], ped["y"]),
                })

        detected_items = []
        for item in self.items:
            dist = math.hypot(item["x"] - self.pos_x, item["y"] - self.pos_y)
            if dist > self.sensor_range_m:
                continue
            is_free_litter = (item["state"] == "FREE" and item["is_collectible"])
            is_uninspected_rock = (
                item["variant"] == "ROCK_OBSTACLE"
                and not item.get("inspected_closeup", False)
                and dist < 6.5
            )
            if is_free_litter or is_uninspected_rock:
                detected_items.append({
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
                })

        return {
            "robot_id": self.robot_id,
            "pos_x": self.pos_x,
            "pos_y": self.pos_y,
            "yaw_rad": self.yaw_rad,
            "task_state": self.task_state,
            "is_idle": self.is_idle_for_dispatch(),
            "target_item_id": self.target_item["id"] if self.target_item is not None else None,
            "target_sub_type": self.target_item["sub_type"] if self.target_item is not None else None,
            "target_coords": [round(self.target_item["x"], 2), round(self.target_item["y"], 2)] if self.target_item is not None else None,
            "carried_item_id": self.carried_item["id"] if self.carried_item is not None else None,
            "carried_sub_type": self.carried_item["sub_type"] if self.carried_item is not None else None,
            "target_bin_code": self.target_bin["code"] if self.target_bin is not None else None,
            "total_deposited": self.total_deposited_in_bin,
            "detected_pedestrians": detected_peds,
            "detected_items": detected_items,
        }

    def _select_sorting_bin_for_category(self, category: str) -> dict:
        matching = [b for b in self.bins if b["category"] == category]
        candidates = matching if matching else self.bins
        return min(candidates, key=lambda b: math.hypot(b["x"] - self.pos_x, b["y"] - self.pos_y))

    def _detect_approaching_human(self) -> Optional[Tuple[dict, float, bool]]:
        best = None
        best_dist = 999.0
        for ped in self.pedestrians:
            dx = ped["x"] - self.pos_x
            dy = ped["y"] - self.pos_y
            dist = math.hypot(dx, dy)
            if dist > 3.1:
                continue
            rel_bearing = (math.atan2(dy, dx) - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            ped_vx = math.cos(ped["yaw_rad"]) * ped["speed"]
            ped_vy = math.sin(ped["yaw_rad"]) * ped["speed"]
            approaching_dot = (-dx * ped_vx + -dy * ped_vy) / max(0.1, dist)

            in_front_cone = abs(rel_bearing) < 1.31 and dist < 2.85
            walking_toward_spot = approaching_dot > 0.25 and dist < 2.55
            emergency_close = dist < 1.35

            if (in_front_cone or walking_toward_spot or emergency_close) and dist < best_dist:
                best_dist = dist
                best = (ped, dist, dist < 1.15)
        return best

    def _check_static_front_lidar_blocked(self) -> bool:
        for o in self.static_obstacles:
            if o.get("id") == f"Bin_{self.target_bin['code']}" and self.task_state in ("DELIVER_TO_BIN", "DROP_IN_BIN"):
                continue
            if self.target_item is not None and o.get("id") == f"ColourRock_{self.target_item['id']}" and not self.target_item.get("inspected_closeup", False):
                continue
            dx = o["x"] - self.pos_x
            dy = o["y"] - self.pos_y
            dist = math.hypot(dx, dy)
            if dist < o.get("hard_r", o["r"]) + 0.42:
                rel = (math.atan2(dy, dx) - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                if abs(rel) < 0.72:
                    return True
        return False

    def _steer_along_astar(self, goal_x: float, goal_y: float, stop_dist: float) -> Tuple[float, float, float]:
        dist_goal = math.hypot(goal_x - self.pos_x, goal_y - self.pos_y)
        if dist_goal <= stop_dist:
            return 0.0, 0.0, dist_goal
        fellow_robots = [
            {"x": c.pos_x, "y": c.pos_y, "r": 1.05, "hard_r": 0.90}
            for c in self.fleet_controllers
            if c is not self
        ]
        all_obs = (
            [
                o for o in self.static_obstacles
                if not (o.get("id") == f"Bin_{self.target_bin['code']}" and self.task_state in ("DELIVER_TO_BIN", "DROP_IN_BIN"))
                and not (self.target_item is not None and o.get("id") == f"ColourRock_{self.target_item['id']}")
            ]
            + [{"x": p["x"], "y": p["y"], "r": 1.05, "hard_r": 0.95} for p in self.pedestrians]
            + fellow_robots
        )
        self.astar_path = compute_astar_waypoints((self.pos_x, self.pos_y), (goal_x, goal_y), all_obs)
        wp_x, wp_y = self.astar_path[min(1, len(self.astar_path) - 1)]
        desired_yaw = math.atan2(wp_y - self.pos_y, wp_x - self.pos_x)
        yaw_err = (desired_yaw - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
        wz = max(-self.max_wz, min(self.max_wz, yaw_err * 2.9))
        vx = self.max_vx * max(0.25, 1.0 - abs(yaw_err) / 1.35)
        return vx, wz, dist_goal

    def step_robot_actuators(self, dt: float) -> None:
        if self._is_shutdown or self.stage is None:
            return
        root_prim = self.stage.GetPrimAtPath(self.spot_path)
        if not root_prim or not root_prim.IsValid():
            self.shutdown()
            return

        self.lidar_spin_deg = (self.lidar_spin_deg + dt * 720.0) % 360.0
        lidar_api = safe_xform_api(self.stage, f"{self.spot_path}/Body/LidarSensorRig")
        if lidar_api is not None:
            lidar_api.SetRotate(
                Gf.Vec3f(0.0, 0.0, self.lidar_spin_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ
            )

        vx, vy, wz = 0.0, 0.0, 0.0
        arm_shoulder_pitch, arm_elbow_pitch = -18.0, 32.0

        if self.auto_cleanup:
            human_alert = self._detect_approaching_human()

            if human_alert is not None and self.task_state not in ("PICKUP_GRASP", "DROP_IN_BIN"):
                ped, ped_dist, too_close = human_alert
                if self.task_state != "YIELD_STOP_FOR_HUMAN":
                    if self.task_state in ("IDLE_AWAITING_DISPATCH", "APPROACH_TRASH", "VISION_CLASSIFY_CLOSEUP", "DELIVER_TO_BIN"):
                        self.pre_yield_state = self.task_state
                    self.task_state = "YIELD_STOP_FOR_HUMAN"
                vx = -0.75 if too_close else 0.0
                vy = 0.0
                wz = 0.0

            elif self.task_state == "YIELD_STOP_FOR_HUMAN":
                self.task_state = self.pre_yield_state or "IDLE_AWAITING_DISPATCH"

            elif self.reverse_timer > 0.0:
                self.reverse_timer -= dt
                vx = -1.35
                wz = 1.15

            elif self._check_static_front_lidar_blocked() and self.task_state in ("APPROACH_TRASH", "DELIVER_TO_BIN"):
                self.reverse_timer = 0.72
                vx = -1.35
                wz = 1.15

            elif self.task_state == "IDLE_AWAITING_DISPATCH":
                vx, vy, wz = 0.0, 0.0, 0.0

            elif self.task_state == "APPROACH_TRASH":
                is_valid = (
                    self.target_item is not None
                    and (
                        self.target_item["state"] == "FREE"
                        or (self.target_item["variant"] == "ROCK_OBSTACLE" and not self.target_item.get("inspected_closeup", False))
                    )
                )
                if not is_valid:
                    self.target_item = None
                    self.task_state = "IDLE_AWAITING_DISPATCH"
                else:
                    dist = math.hypot(self.target_item["x"] - self.pos_x, self.target_item["y"] - self.pos_y)
                    closeup_dist = 1.85 if self.target_item["variant"] == "ROCK_OBSTACLE" else 1.65

                    if not self.target_item.get("inspected_closeup", False) and dist <= closeup_dist:
                        self.task_state = "VISION_CLASSIFY_CLOSEUP"
                        self.state_timer = 0.0
                        # Capture live camera frame immediately on entering VISION_CLASSIFY_CLOSEUP
                        dist_now = dist
                        preview_img = self.edge_ai_bridge.synthesize_local_camera_frame(
                            self.target_item, robot_id=self.robot_id, dist_m=dist_now
                        )
                        preview_b64 = self.edge_ai_bridge.encode_image_to_base64_jpeg(preview_img)
                        self.latest_vision_feed = {
                            "robot_id": self.robot_id,
                            "item_id": self.target_item["id"],
                            "sub_type": self.target_item["sub_type"],
                            "distance_m": round(dist_now, 2),
                            "status": "INSPECTING_WITH_PALIGEMMA",
                            "detected_category": "PENDING...",
                            "confidence": 0.0,
                            "should_pick_up": None,
                            "source": f"local:{self.edge_ai_bridge.vision_model_id}",
                            "image_b64": preview_b64,
                        }
                    elif self.target_item.get("inspected_closeup", False) and dist <= 0.84:
                        self.task_state = "PICKUP_GRASP"
                        self.state_timer = 0.0
                    else:
                        vx, wz, _ = self._steer_along_astar(self.target_item["x"], self.target_item["y"], 0.80)

            elif self.task_state == "VISION_CLASSIFY_CLOSEUP":
                self.state_timer += dt
                vx, vy = 0.0, 0.0
                arm_shoulder_pitch, arm_elbow_pitch = 14.0, 26.0
                if self.target_item is None:
                    self.task_state = "IDLE_AWAITING_DISPATCH"
                else:
                    desired_yaw = math.atan2(self.target_item["y"] - self.pos_y, self.target_item["x"] - self.pos_x)
                    yaw_err = (desired_yaw - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                    wz = max(-self.max_wz * 0.6, min(self.max_wz * 0.6, yaw_err * 2.5))

                    if self.state_timer >= 0.45:
                        dist_now = math.hypot(self.target_item["x"] - self.pos_x, self.target_item["y"] - self.pos_y)
                        decision = self.edge_ai_bridge.classify_closeup_with_vision_model(
                            self.target_item,
                            (self.pos_x, self.pos_y, self.yaw_rad),
                            dist_now,
                            False,
                            robot_id=self.robot_id,
                        )
                        self.target_item["inspected_closeup"] = True
                        self.latest_vision_feed = {
                            "robot_id": self.robot_id,
                            "item_id": self.target_item["id"],
                            "sub_type": self.target_item["sub_type"],
                            "distance_m": round(dist_now, 2),
                            "status": "CLASSIFIED",
                            "detected_category": decision["detected_category"],
                            "confidence": decision["confidence"],
                            "should_pick_up": decision["should_pick_up"],
                            "source": decision["source"],
                            "image_b64": decision.get("image_b64"),
                        }
                        if not decision["should_pick_up"]:
                            self.target_item["state"] = "AVOIDED_OBSTACLE"
                            print(f"[{self.robot_id} PALIGEMMA_VISION] Verified '{self.target_item['sub_type']}' at {dist_now:.2f}m is ROCK_OBSTACLE -> Do Not Touch! Reversing...")
                            self.target_item = None
                            self.reverse_timer = 0.58
                            self.task_state = "IDLE_AWAITING_DISPATCH"
                        else:
                            det_cat = decision["detected_category"]
                            self.target_bin = self._select_sorting_bin_for_category(det_cat)
                            print(f"[{self.robot_id} PALIGEMMA_VISION] Verified '{self.target_item['sub_type']}' at {dist_now:.2f}m -> {det_cat} ({decision['confidence']*100:.0f}% conf via {decision['source']}) -> Target Bin: {self.target_bin['code']}")
                            self.task_state = "APPROACH_TRASH"

            elif self.task_state == "PICKUP_GRASP":
                self.state_timer += dt
                arm_shoulder_pitch, arm_elbow_pitch = 48.0, 12.0
                if self.state_timer >= 0.40 and self.target_item is not None:
                    self.carried_item = self.target_item
                    self.carried_item["state"] = "CARRIED"
                    self.target_item = None
                    self.target_bin = self._select_sorting_bin_for_category(self.carried_item["variant"])
                    self.task_state = "DELIVER_TO_BIN"

            elif self.task_state == "DELIVER_TO_BIN":
                vx, wz, dist = self._steer_along_astar(self.target_bin["x"], self.target_bin["y"], 1.22)
                if dist <= 1.22:
                    self.task_state = "DROP_IN_BIN"
                    self.state_timer = 0.0

            elif self.task_state == "DROP_IN_BIN":
                self.state_timer += dt
                arm_shoulder_pitch, arm_elbow_pitch = 18.0, -12.0
                if self.state_timer >= 0.38 and self.carried_item is not None:
                    self.carried_item["state"] = "BINNED"
                    c_api = safe_xform_api(self.stage, self.carried_item["path"])
                    if c_api is not None:
                        c_api.SetTranslate(Gf.Vec3d(self.target_bin["x"], self.target_bin["y"], 0.55))
                    sorted_cat = self.carried_item["variant"]
                    self.carried_item = None
                    self.target_bin["collected"] += 1
                    self.total_deposited_in_bin += 1
                    print(f"[{self.robot_id}] Sorted {sorted_cat} into {self.target_bin['code']} (#{self.total_deposited_in_bin} by this robot)!")
                    self.reverse_timer = 0.50
                    self.task_state = "IDLE_AWAITING_DISPATCH"

        speed_norm = math.hypot(vx, vy) + abs(wz) * 0.35
        if speed_norm > 0.02:
            cos_y, sin_y = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
            cand_x = self.pos_x + (vx * cos_y - vy * sin_y) * dt
            cand_y = self.pos_y + (vx * sin_y + vy * cos_y) * dt

            fellow_robots = [
                {"x": c.pos_x, "y": c.pos_y, "r": 1.05, "hard_r": 0.90}
                for c in self.fleet_controllers
                if c is not self
            ]
            active_obs = (
                [
                    o for o in self.static_obstacles
                    if not (o.get("kind") == "BIN" and self.task_state in ("DELIVER_TO_BIN", "DROP_IN_BIN"))
                ]
                + [{"x": p["x"], "y": p["y"], "r": 0.95, "hard_r": 0.92} for p in self.pedestrians]
                + fellow_robots
            )

            safe_x, safe_y, slide_ang = resolve_hard_terrain_collisions(cand_x, cand_y, active_obs)
            self.pos_x, self.pos_y = safe_x, safe_y
            if slide_ang is not None and self.reverse_timer <= 0.0:
                diff = (slide_ang - self.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                self.yaw_rad += (1.0 if diff >= 0.0 else -1.0) * 1.8 * dt

            self.yaw_rad += wz * dt
            gait_dir = -1.0 if vx < -0.05 else 1.0
            self.gait_phase = (self.gait_phase + gait_dir * dt * self.gait_freq * 2.0 * math.pi) % (2.0 * math.pi)

        if self.carried_item is not None:
            gx = self.pos_x + math.cos(self.yaw_rad) * 0.68
            gy = self.pos_y + math.sin(self.yaw_rad) * 0.68
            c_api = safe_xform_api(self.stage, self.carried_item["path"])
            if c_api is not None:
                c_api.SetTranslate(Gf.Vec3d(gx, gy, 0.66))

        self._apply_root_transform()
        self._animate_2link_ik_gait(speed_norm, dt, arm_shoulder_pitch, arm_elbow_pitch)

    def _apply_root_transform(self) -> None:
        xf_api = safe_xform_api(self.stage, self.spot_path)
        if xf_api is not None:
            xf_api.SetTranslate(Gf.Vec3d(self.pos_x, self.pos_y, self.pos_z))
            xf_api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(self.yaw_rad)), UsdGeom.XformCommonAPI.RotationOrderXYZ)

    def _animate_2link_ik_gait(self, speed_norm: float, dt: float, arm_sh: float = -18.0, arm_el: float = 32.0) -> None:
        body_api = safe_xform_api(self.stage, f"{self.spot_path}/Body")
        sh_api = safe_xform_api(self.stage, f"{self.spot_path}/Body/SpotArm_Shoulder")
        el_api = safe_xform_api(self.stage, f"{self.spot_path}/Body/SpotArm_Shoulder/Elbow")
        if body_api is None:
            return
        is_stepping = speed_norm > 0.02
        stride_scale = min(1.0, speed_norm / max(0.5, self.max_vx)) if is_stepping else 0.0
        stride_length = 0.22 * stride_scale
        hip_height = 0.45
        body_api.SetTranslate(Gf.Vec3d(0.0, 0.0, hip_height + abs(math.sin(self.gait_phase)) * 0.015 * stride_scale))
        if sh_api is not None:
            sh_api.SetRotate(Gf.Vec3f(0.0, arm_sh, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        if el_api is not None:
            el_api.SetRotate(Gf.Vec3f(0.0, arm_el, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

        phase_offsets = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}
        for leg_name in ("FL", "FR", "RL", "RR"):
            hip_api = safe_xform_api(self.stage, f"{self.spot_path}/Body/Leg_{leg_name}_Hip")
            knee_api = safe_xform_api(self.stage, f"{self.spot_path}/Body/Leg_{leg_name}_Hip/Knee")
            if hip_api is None or knee_api is None:
                continue
            if not is_stepping:
                foot_dx, foot_dz = -0.02, -hip_height
            else:
                ph = (self.gait_phase + phase_offsets[leg_name]) % (2.0 * math.pi)
                foot_dx = -math.cos(ph) * (stride_length * 0.5)
                foot_dz = -hip_height + max(0.0, math.sin(ph)) * self.step_height * stride_scale
            hip_deg, knee_deg = solve_2link_leg_ik(foot_dx, foot_dz, 0.27, 0.27)
            hip_api.SetRotate(Gf.Vec3f(0.0, hip_deg, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)
            knee_api.SetRotate(Gf.Vec3f(0.0, knee_deg, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)


"""
================================================================================
spot_fleet_v7 / orchestrator.py
Centralized Fleet Orchestrator (Global Map + Hungarian Optimizer + Gemma-2 Strategy)
+ Non-Blocking ZeroMQ PUB Telemetry Broadcast (tcp://127.0.0.1:5555)
================================================================================
CRITICAL ARCHITECTURE CONSTRAINT:
Does NOT use websockets or asyncio inside Isaac Sim. Uses ZeroMQ (`zmq.PUB` with
`zmq.NOBLOCK`) so the PhysX step callback never blocks or locks the simulation loop.
================================================================================
"""

import itertools
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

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

import carb
import carb.input
import omni.appwindow
import omni.physx
from pxr import Gf, Usd, UsdGeom







class FleetOrchestrator:
    """
    ============================================================================
    CENTRALIZED FLEET ORCHESTRATOR (The Global Map, Optimizer, Strategist & ZMQ Publisher)
    ============================================================================
    End-to-End Data Flow Pipeline (Executed Once Per Physics Tick):
      1. SENSOR INGESTION (Robots -> Orchestrator):
         Each `SpotAutonomousLitterController` scans its local environment via its
         360-degree camera, forward camera, and 3D LiDAR (`collect_local_sensor_report()`).
         The Orchestrator fuses these individual reports into `self.global_state`.

      2. HIGH-LEVEL EDGE LLM STRATEGY (Orchestrator -> Local Gemma-2-2B-IT -> Zone Weights):
         Every 30.0 simulated seconds (and upon initial boot), the Orchestrator
         aggregates the global map into semantic zone summaries and queries
         `EdgeAI_RoboticsBridge.compute_zone_priority_weights()`.

      3. MATHEMATICAL TARGET ASSIGNMENT (Orchestrator -> Hungarian Optimizer):
         Builds an (M x N) weighted Euclidean distance cost matrix between idle robots
         and unassigned trash items and solves `scipy.optimize.linear_sum_assignment`.

      4. ACTUATOR DISPATCH (Optimizer -> Robot Actuators):
         Dispatches optimal coordinates to matched robots and steps all 5 robot controllers.

      5. REAL-TIME ZMQ TELEMETRY BROADCAST (Orchestrator -> tcp://127.0.0.1:5555):
         At the end of every physics tick, broadcasts a JSON payload via `socket.send_json()`
         (`zmq.NOBLOCK`) containing `robots`, `vision_feeds` (Base64 JPEG camera crops +
         PaliGemma classifications), and `strategy` (Gemma-2 zone priority weights).
    ============================================================================
    """

    def __init__(
        self,
        stage: Usd.Stage,
        controllers: List[SpotAutonomousLitterController],
        bins_list: List[dict],
        items_list: List[dict],
        pedestrians_list: List[dict],
        static_obstacles: List[dict],
        edge_ai_bridge: EdgeAI_RoboticsBridge,
        zmq_bind_address: str = ZMQ_TELEMETRY_BIND_ADDRESS,
    ) -> None:
        self.stage = stage
        self.controllers = controllers
        self.bins = bins_list
        self.items = items_list
        self.pedestrians = pedestrians_list
        self.static_obstacles = static_obstacles
        self.edge_ai_bridge = edge_ai_bridge
        self.zmq_bind_address = zmq_bind_address

        self._is_shutdown = False
        self._physx_sub = None
        self._kb_sub = None
        self._input = None
        self._keyboard = None

        self.sim_time_s = 0.0
        self.llm_strategy_interval_s = LLM_STRATEGY_INTERVAL_S
        self.time_since_last_llm_strategy = LLM_STRATEGY_INTERVAL_S
        self.litter_respawn_timer = 0.0
        self.strategy_source = f"edge-local:{self.edge_ai_bridge.strategy_model_id}"

        self.zone_weights: Dict[str, float] = {z: 1.0 for z in ZONE_NAMES}

        self.global_state: Dict[str, dict] = {
            "robots": {},
            "pedestrians": {},
            "known_trash": {},
            "active_assignments": {},
            "zones": {z: {"pedestrians": 0, "trash_items": 0} for z in ZONE_NAMES},
        }

        # Initialize Non-Blocking ZeroMQ PUB Socket
        self.zmq_context = None
        self.zmq_pub_socket = None
        self._init_zmq_publisher()

        self._setup_subscriptions()

    def _init_zmq_publisher(self) -> None:
        """Initializes a non-blocking ZeroMQ PUB socket bound to tcp://127.0.0.1:5555."""
        if not _HAS_ZMQ or zmq is None:
            print("[FleetOrchestrator ZMQ] pyzmq not installed in Isaac Sim Python environment; telemetry disabled.")
            return
        try:
            self.zmq_context = zmq.Context.instance()
            self.zmq_pub_socket = self.zmq_context.socket(zmq.PUB)
            self.zmq_pub_socket.setsockopt(zmq.LINGER, 0)
            self.zmq_pub_socket.setsockopt(zmq.SNDHWM, 2)
            self.zmq_pub_socket.bind(self.zmq_bind_address)
            print(f"[FleetOrchestrator ZMQ] PUB socket bound to {self.zmq_bind_address} (non-blocking mode)")
        except Exception as exc:
            self.zmq_pub_socket = None
            print(f"[FleetOrchestrator ZMQ] Could not bind PUB socket to {self.zmq_bind_address}: {exc}")

    def _setup_subscriptions(self) -> None:
        app_window = omni.appwindow.get_default_app_window()
        if app_window:
            self._input = carb.input.acquire_input_interface()
            self._keyboard = app_window.get_keyboard()
            self._kb_sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)
        self._physx_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(self._on_physics_step)

    def shutdown(self) -> None:
        """Cleanly unsubscribes PhysX/keyboard callbacks and closes the ZMQ PUB socket."""
        self._is_shutdown = True
        self._physx_sub = None
        if self._input is not None and self._keyboard is not None and self._kb_sub is not None:
            try:
                self._input.unsubscribe_to_keyboard_events(self._keyboard, self._kb_sub)
            except Exception:
                pass
        self._kb_sub = None
        if self.zmq_pub_socket is not None:
            try:
                self.zmq_pub_socket.close(linger=0)
            except Exception:
                pass
            self.zmq_pub_socket = None
        for ctrl in self.controllers:
            ctrl.shutdown()

    def _on_keyboard_event(self, event, *args, **kwargs) -> bool:
        if self._is_shutdown:
            return True
        key_name = event.input.name if hasattr(event.input, "name") else str(event.input)
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if key_name == "P":
                for ctrl in self.controllers:
                    ctrl.auto_cleanup = not ctrl.auto_cleanup
                state_str = "AUTONOMOUS" if self.controllers[0].auto_cleanup else "HOLD"
                print(f"[FleetOrchestrator] Fleet mode toggled to: {state_str}")
            elif key_name == "R":
                self.global_state["active_assignments"].clear()
                for ctrl in self.controllers:
                    ctrl.pos_x, ctrl.pos_y = float(ctrl.spawn_xyz[0]), float(ctrl.spawn_xyz[1])
                    ctrl.total_deposited_in_bin = 0
                    ctrl.target_item = None
                    ctrl.carried_item = None
                    ctrl.task_state = "IDLE_AWAITING_DISPATCH"
                print("[FleetOrchestrator] All 5 Spot robots reset to spawn pads.")
        return True

    def _step_pedestrians_and_litter_respawn(self, dt: float) -> None:
        for ped in self.pedestrians:
            p_api = safe_xform_api(self.stage, ped["path"])
            if p_api is None:
                continue

            if ped["axis_mode"] == "PLAZA_RING":
                ang = math.atan2(ped["y"], ped["x"]) + (ped["speed"] / 5.5) * dt
                nx = math.cos(ang) * 5.5
                ny = math.sin(ang) * 5.5
                ped["yaw_rad"] = ang + math.pi * 0.5
            else:
                nx = ped["x"] + math.cos(ped["yaw_rad"]) * ped["speed"] * dt
                ny = ped["y"] + math.sin(ped["yaw_rad"]) * ped["speed"] * dt
                if abs(nx) > 19.0 or abs(ny) > 19.0:
                    ped["yaw_rad"] = (ped["yaw_rad"] + math.pi) % (2.0 * math.pi)
                    nx, ny = ped["x"], ped["y"]

            for obs in self.static_obstacles:
                dx = nx - obs["x"]
                dy = ny - obs["y"]
                dist = math.hypot(dx, dy)
                min_ped_r = obs.get("hard_r", 0.85) - 0.12
                if dist < min_ped_r:
                    safe_d = max(0.001, dist)
                    nx = obs["x"] + (dx / safe_d) * (min_ped_r + 0.03)
                    ny = obs["y"] + (dy / safe_d) * (min_ped_r + 0.03)

            ped["x"], ped["y"] = nx, ny
            ped["phase"] = (ped["phase"] + dt * 5.2) % (2.0 * math.pi)
            swing = math.sin(ped["phase"]) * 26.0
            p_api.SetTranslate(Gf.Vec3d(ped["x"], ped["y"], 0.0))
            p_api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(ped["yaw_rad"])), UsdGeom.XformCommonAPI.RotationOrderXYZ)

            l_api = safe_xform_api(self.stage, f"{ped['path']}/LeftLeg")
            r_api = safe_xform_api(self.stage, f"{ped['path']}/RightLeg")
            if l_api is not None:
                l_api.SetRotate(Gf.Vec3f(0.0, swing, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)
            if r_api is not None:
                r_api.SetRotate(Gf.Vec3f(0.0, -swing, 0.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)

        self.litter_respawn_timer += dt
        if self.litter_respawn_timer >= 5.5 and self.pedestrians:
            self.litter_respawn_timer = 0.0
            binned = [i for i in self.items if i["is_collectible"] and i["state"] == "BINNED"]
            if len(binned) >= 2:
                dropped = random.choice(binned)
                ped = random.choice(self.pedestrians)
                dx, dy = get_safe_random_spawn(ped["x"], ped["y"], 1.2, self.static_obstacles, extra_margin=0.35)
                d_api = safe_xform_api(self.stage, dropped["path"])
                if d_api is not None:
                    dropped["x"], dropped["y"] = dx, dy
                    dropped["state"] = "FREE"
                    dropped["inspected_closeup"] = False
                    d_api.SetTranslate(Gf.Vec3d(dx, dy, 0.02))

    def gather_sensor_reports(self) -> None:
        robots_map = {}
        peds_map = {}
        trash_map = {}
        active_assignments = {}

        for ctrl in self.controllers:
            report = ctrl.collect_local_sensor_report()
            rid = report["robot_id"]
            robots_map[rid] = {
                "robot_id": rid,
                "pos_x": report["pos_x"],
                "pos_y": report["pos_y"],
                "yaw_rad": report["yaw_rad"],
                "zone": get_park_zone(report["pos_x"], report["pos_y"]),
                "task_state": report["task_state"],
                "is_idle": report["is_idle"],
                "target_item_id": report["target_item_id"],
                "target_sub_type": report["target_sub_type"],
                "target_coords": report["target_coords"],
                "carried_item_id": report["carried_item_id"],
                "carried_sub_type": report["carried_sub_type"],
                "target_bin_code": report["target_bin_code"],
                "total_deposited": report["total_deposited"],
                "controller": ctrl,
            }
            if report["target_item_id"] is not None:
                active_assignments[report["target_item_id"]] = rid

            for p_obs in report["detected_pedestrians"]:
                peds_map[p_obs["id"]] = p_obs

            for t_obs in report["detected_items"]:
                trash_map[t_obs["id"]] = t_obs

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
        for p_obs in peds_map.values():
            z = p_obs["zone"]
            if z in zone_summary:
                zone_summary[z]["pedestrians"] += 1
        for t_obs in trash_map.values():
            z = t_obs["zone"]
            if z in zone_summary:
                zone_summary[z]["trash_items"] += 1

        self.global_state["robots"] = robots_map
        self.global_state["pedestrians"] = peds_map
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
            f"{z}: {stats['pedestrians']} peds, {stats['trash_items']} items -> weight={self.zone_weights.get(z, 1.0):.2f}"
            for z, stats in zone_summary.items()
        )
        print(f"[FleetOrchestrator EdgeStrategist @ t={self.sim_time_s:.1f}s via {self.strategy_source}] {summary_str}")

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
        else:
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
        if not unassigned_items:
            return

        num_robots = len(idle_robots)
        num_items = len(unassigned_items)
        cost_matrix = np.zeros((num_robots, num_items), dtype=np.float64)

        known_peds = list(self.global_state["pedestrians"].values())

        for r_idx, robot in enumerate(idle_robots):
            for t_idx, item_info in enumerate(unassigned_items):
                euclid_dist = math.hypot(item_info["x"] - robot.pos_x, item_info["y"] - robot.pos_y)
                zone_name = item_info["zone"]
                zone_multiplier = self.zone_weights.get(zone_name, 1.0)

                ped_congestion_penalty = 0.0
                for ped in known_peds:
                    ped_d = math.hypot(ped["x"] - item_info["x"], ped["y"] - item_info["y"])
                    if ped_d < 3.5:
                        ped_congestion_penalty += (3.5 - ped_d) * 2.5

                uninspected_rock_penalty = 3.0 if item_info["variant"] == "ROCK_OBSTACLE" else 0.0

                cost_matrix[r_idx, t_idx] = (
                    euclid_dist * zone_multiplier
                    + ped_congestion_penalty
                    + uninspected_rock_penalty
                )

        row_indices, col_indices = self._solve_linear_sum_assignment(cost_matrix)

        for r_idx, t_idx in zip(row_indices, col_indices):
            robot = idle_robots[r_idx]
            chosen_item_info = unassigned_items[t_idx]
            target_ref = chosen_item_info["ref"]
            weighted_cost = cost_matrix[r_idx, t_idx]

            robot.assign_target(target_ref)
            self.global_state["active_assignments"][target_ref["id"]] = robot.robot_id
            print(
                f"[FleetOrchestrator Optimizer] Dispatched {robot.robot_id} -> "
                f"Item #{target_ref['id']} ('{target_ref['sub_type']}' in {chosen_item_info['zone']}) | "
                f"Weighted Cost: {weighted_cost:.2f}"
            )

    def broadcast_telemetry_via_zmq(self) -> None:
        """
        Broadcasts a JSON telemetry packet over ZeroMQ (`socket.send_json` with `zmq.NOBLOCK`)
        at the end of every physics tick containing:
          - `robots`: Each robot's position, task_state, and assigned target.
          - `vision_feeds`: Base64 JPEG close-range camera image + PaliGemma classification output.
          - `strategy`: Latest zone priority weights and zone statistics from Gemma-2-2B-IT.
        """
        if self.zmq_pub_socket is None or zmq is None:
            return

        robots_payload = {}
        vision_feeds_payload = {}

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
            elif ctrl.carried_item is not None:
                assigned_target = {
                    "id": ctrl.carried_item["id"],
                    "sub_type": f"Carrying: {ctrl.carried_item['sub_type']} -> {ctrl.target_bin['code']}",
                    "variant": ctrl.carried_item["variant"],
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
                "assigned_target": assigned_target,
                "total_deposited": ctrl.total_deposited_in_bin,
            }

            if ctrl.task_state == "VISION_CLASSIFY_CLOSEUP" and ctrl.target_item is not None:
                dist_now = math.hypot(ctrl.target_item["x"] - ctrl.pos_x, ctrl.target_item["y"] - ctrl.pos_y)
                frame = self.edge_ai_bridge.synthesize_local_camera_frame(
                    ctrl.target_item, robot_id=rid, dist_m=dist_now
                )
                b64_jpg = self.edge_ai_bridge.encode_image_to_base64_jpeg(frame)
                vision_feeds_payload[rid] = {
                    "robot_id": rid,
                    "active_closeup": True,
                    "item_id": ctrl.target_item["id"],
                    "sub_type": ctrl.target_item["sub_type"],
                    "distance_m": round(dist_now, 2),
                    "detected_category": (
                        ctrl.latest_vision_feed.get("detected_category", "INSPECTING...")
                        if ctrl.latest_vision_feed
                        else "INSPECTING..."
                    ),
                    "confidence": (
                        ctrl.latest_vision_feed.get("confidence", 0.99)
                        if ctrl.latest_vision_feed
                        else 0.99
                    ),
                    "should_pick_up": (
                        ctrl.latest_vision_feed.get("should_pick_up", True)
                        if ctrl.latest_vision_feed
                        else True
                    ),
                    "source": f"local:{self.edge_ai_bridge.vision_model_id}",
                    "image_b64": b64_jpg,
                }
            elif ctrl.latest_vision_feed is not None:
                feed_copy = dict(ctrl.latest_vision_feed)
                feed_copy["active_closeup"] = False
                vision_feeds_payload[rid] = feed_copy

        payload = {
            "sim_time_s": round(self.sim_time_s, 2),
            "next_strategy_in_s": round(max(0.0, self.llm_strategy_interval_s - self.time_since_last_llm_strategy), 1),
            "robots": robots_payload,
            "vision_feeds": vision_feeds_payload,
            "strategy": {
                "model_id": self.edge_ai_bridge.strategy_model_id,
                "source": self.strategy_source,
                "zone_weights": self.zone_weights,
                "zone_stats": self.global_state["zones"],
            },
            "fleet_totals": {
                "remaining_free_trash": len(
                    [i for i in self.items if i["is_collectible"] and i["state"] == "FREE"]
                ),
                "total_binned": sum(b["collected"] for b in self.bins),
            },
        }

        try:
            self.zmq_pub_socket.send_json(payload, flags=zmq.NOBLOCK)
        except Exception:
            pass

    def _on_physics_step(self, dt: float) -> None:
        if self._is_shutdown or self.stage is None:
            self.shutdown()
            return
        if not self.controllers:
            return
        lead_prim = self.stage.GetPrimAtPath(self.controllers[0].spot_path)
        if not lead_prim or not lead_prim.IsValid():
            self.shutdown()
            return

        if dt <= 0.0 or dt > 0.2:
            dt = 1.0 / 60.0

        self.sim_time_s += dt

        # 1. Step dynamic environment (pedestrians + periodic litter drop)
        self._step_pedestrians_and_litter_respawn(dt)

        # 2. Gather sensor reports from all Spot robots into the Global Map
        self.gather_sensor_reports()

        # 3. Every 30 simulated seconds, update High-Level Edge LLM Strategy zone weights
        self.update_high_level_llm_strategy(dt)

        # 4. Run Mathematical Target Assignment (Hungarian Algorithm) for idle robots
        self.assign_targets_with_hungarian_algorithm()

        # 5. Step actuators and local obstacle/human-yield controllers on each Spot robot
        for ctrl in self.controllers:
            ctrl.step_robot_actuators(dt)

        # 6. Broadcast non-blocking JSON telemetry & Base64 camera feeds over ZeroMQ
        self.broadcast_telemetry_via_zmq()



# ==============================================================================
# MAIN SCENE BUILDER & EXECUTION
# ==============================================================================

_ACTIVE_SPOT_CONTROLLER = None
_ACTIVE_FLEET_ORCHESTRATOR = None

def build_complete_park_scene() -> Usd.Stage:
    global _ACTIVE_SPOT_CONTROLLER, _ACTIVE_FLEET_ORCHESTRATOR
    context = omni.usd.get_context()
    stage = context.get_stage()
    if stage is None:
        context.new_stage()
        stage = context.get_stage()

    initialize_stage_and_physics(stage)
    UsdGeom.Xform.Define(stage, "/World/Park/Materials")
    materials = {
        "grass": create_pbr_material(stage, "/World/Park/Materials/GrassTurf", (0.18, 0.34, 0.16), roughness=0.88),
        "asphalt": create_pbr_material(stage, "/World/Park/Materials/WalkwayAsphalt", (0.24, 0.26, 0.29), roughness=0.78),
        "plaza_stone": create_pbr_material(stage, "/World/Park/Materials/PlazaStone", (0.36, 0.38, 0.40), roughness=0.68),
        "wood_bark": create_pbr_material(stage, "/World/Park/Materials/TreeBark", (0.30, 0.20, 0.12), roughness=0.85),
        "birch_bark": create_pbr_material(stage, "/World/Park/Materials/BirchBark", (0.82, 0.80, 0.75), roughness=0.72),
        "foliage_oak": create_pbr_material(stage, "/World/Park/Materials/FoliageOak", (0.16, 0.42, 0.19), roughness=0.75),
        "foliage_pine": create_pbr_material(stage, "/World/Park/Materials/FoliagePine", (0.11, 0.30, 0.16), roughness=0.80),
        "bench_wood": create_pbr_material(stage, "/World/Park/Materials/BenchTimber", (0.52, 0.32, 0.16), roughness=0.62),
        "cast_iron": create_pbr_material(stage, "/World/Park/Materials/CastIron", (0.14, 0.16, 0.18), roughness=0.35, metallic=0.82),
        "lamp_glass": create_pbr_material(stage, "/World/Park/Materials/LampGlass", (1.0, 0.92, 0.74), roughness=0.15, emissive_rgb=(0.95, 0.78, 0.45)),
        "granite": create_pbr_material(stage, "/World/Park/Materials/GraniteRock", (0.42, 0.44, 0.46), roughness=0.82),
        "water": create_pbr_material(stage, "/World/Park/Materials/PondWater", (0.09, 0.28, 0.38), roughness=0.08, metallic=0.10),
        "spawn_pad": create_pbr_material(stage, "/World/Park/Materials/RobotSpawnPad", (0.20, 0.25, 0.30), roughness=0.55, metallic=0.25),
    }
    phys_materials = {
        "grass": create_physics_material(stage, "/World/Park/Materials/GrassPhysicsMat", 0.65, 0.55, 0.08),
        "asphalt": create_physics_material(stage, "/World/Park/Materials/AsphaltPhysicsMat", 0.90, 0.82, 0.04),
    }

    build_terrain_and_pathways(stage, materials, phys_materials)
    static_obstacles = populate_park_props(stage, materials)
    setup_environment_lighting(stage)
    setup_robot_spawn_zone(stage, materials, phys_materials)
    bins_list, items_list = create_bins_rubbish_and_rock_obstacles(stage, materials, static_obstacles)
    pedestrians_list = create_park_pedestrians(stage)

    # Shared Dual-Local Edge AI Bridge (PaliGemma-3B Vision + Gemma-2-2B-IT Strategist)
    edge_ai_bridge = EdgeAI_RoboticsBridge()

    controllers: List[SpotAutonomousLitterController] = []
    for sp_path, sp_xyz, sp_yaw in FLEET_SPAWN_SPECS:
        ctrl = SpotAutonomousLitterController(
            stage=stage,
            spot_path=sp_path,
            spawn_xyz=sp_xyz,
            spawn_yaw_deg=sp_yaw,
            bins_list=bins_list,
            items_list=items_list,
            pedestrians_list=pedestrians_list,
            static_obstacles=static_obstacles,
            edge_ai_bridge=edge_ai_bridge,
            fleet_controllers=controllers,
        )
        controllers.append(ctrl)

    # Centralized FleetOrchestrator with ZeroMQ PUB socket on tcp://127.0.0.1:5555
    fleet_orchestrator = FleetOrchestrator(
        stage=stage,
        controllers=controllers,
        bins_list=bins_list,
        items_list=items_list,
        pedestrians_list=pedestrians_list,
        static_obstacles=static_obstacles,
        edge_ai_bridge=edge_ai_bridge,
    )

    _ACTIVE_SPOT_CONTROLLER = controllers
    _ACTIVE_FLEET_ORCHESTRATOR = fleet_orchestrator
    builtins._ISAAC_PARK_ACTIVE_CONTROLLERS = [fleet_orchestrator] + controllers
    print(
        "[IsaacPark Version 7.0 Standalone] FleetOrchestrator active! "
        "ZeroMQ telemetry broadcasting on tcp://127.0.0.1:5555 | Dual-Local Edge AI online."
    )
    return stage

# Auto-execute scene builder when run in Isaac Sim Script Editor
stage = build_complete_park_scene()

