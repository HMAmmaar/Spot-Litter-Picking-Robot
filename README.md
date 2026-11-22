# Highams Park Autonomous Spot Litter-Picking Fleet

A full-scale 3D MuJoCo 4.0 simulation of **Highams Park** in East London (`630 m × 1004 m`), running a scalable autonomous fleet (`N ≥ 5`) of Boston Dynamics Spot robots that patrol real footpaths, optically discover litter under strict Fog-of-War, inspect items with cloud vision AI, and sort waste across sloped parkland.

## Why This Project?

Highams Park is my local park. Like most busy London green spaces, it sees heavy footfall on weekends and warm days, leaving behind clusters of bottles, cans, wrappers, and occasional hazardous waste scattered across rolling grass, footpaths, and slopes.

Standard wheeled cleaning robots struggle with uneven parkland, slopes, and soft ground. This project explores using a coordinated fleet of legged robots (Boston Dynamics Spot) on true 1:1 real-world topography, combining open geospatial data (OpenStreetMap and DEFRA 1 m LiDAR DTM) with strict vision-based Fog-of-War discovery, multi-robot Hungarian task allocation, cloud VLM/LLM inference on Modal, and a live tactical mission-control dashboard.

## Key Features

- **Full-Scale 1:1 3D Highams Park (`630 m × 1004 m`):** Generated directly from OpenStreetMap geometry and DEFRA 1 m LiDAR digital terrain model (DTM) data (`z` spanning `-0.85 m` to `+29.99 m`), including Highams Park Lake, River Ching, Humphry's Cafe, playgrounds, woodland, 35 OSM footpaths, and 5 color-coded sorting bin hubs (15 bins).
- **3D Terrain-Following Spot Fleet (`N ≥ 5`):** Dynamically attached Boston Dynamics Spot robots (`spot_arm.xml`) with continuous 3D elevation tracking, smoothed surface-normal torso pitch/roll alignment, 4-foot ground contact, diagonal-pair trot gait, 7-DOF articulated arm pickup/drop, and 5-item visual back baskets.
- **Strict Fog-of-War & Physical FOV Optical Discovery:**
  - The central fleet map (`discovered_trash`) starts **completely empty (`0` known targets)** at launch.
  - Robots launch into distributed **`PATROL_PARK`** routes Voronoi-partitioned across 35 real OSM footpaths, lakeside promenade, meadow, and woodland sectors so they spread out without bunching up.
  - Targets are only discovered when they fall within a robot's physical camera frustum: **≤ 15 m range**, **±45° horizontal FOV**, and **unobstructed optical line-of-sight** (occluded by buildings, fences, bin hubs, and tree trunks).
- **Two-Stage Perception Pipeline (`DETECTED_UNVERIFIED` → `INSPECT_TRASH`):**
  - **Stage 1 (≤ 15 m):** Registers a rough coordinate anomaly (`DETECTED_UNVERIFIED`) with zero ground-truth class/label leakage so the Hungarian optimizer can dispatch a Spot.
  - **Stage 2 (`INSPECT_TRASH`, ≤ 1.8 m):** Spot tilts its arm camera down, renders a real `224 × 224` MuJoCo ground crop, computes a pixel-derived bounding box, and runs **Modal Cloud GPU inference** (`google/paligemma-3b-mix-224` + `google/gemma-2-2b-it`) asynchronously via `ThreadPoolExecutor` (keeping the viewer at 60 FPS with automatic local fallback).
- **Dynamic Park Visitors & Litter Hotspots:** 21 roaming visitors organized into **families**, **couples**, **loners/joggers**, and **rowdy gangs** walk the 3D terrain and dynamically drop real textured Google Scanned Objects litter from a 32-item pool.
- **Humphry's Cafe Rest Bay & Gemma-2 Backup Calls:**
  - When a patrol circuit finishes clear with an empty backpack, Spots return behind Humphry's Cafe (`RETURN_TO_CAFE` → `RESTING_AT_CAFE`) and crouch onto glowing charging pads before waking up for periodic patrol sweeps.
  - Whenever a Spot struggles or gets overwhelmed by a litter cluster/gang hotspot, **Gemma-2-2B-IT** triggers a live backup alert, boosts that zone's priority weight, and mobilizes resting/patrolling Spots from behind the cafe to reinforce at `1.15×` sprint speed.
- **Live 2D Tactical Fleet Minimap & Telemetry Dashboard:** FastAPI + ZeroMQ SSE web dashboard (`http://127.0.0.1:8000`) featuring a top-of-page HiDPI 2D radar map with park perimeter, lake, 35 OSM footpaths, dynamic `N`-robot headings, unique colors, toggleable `±45° / 15 m` FOV cones, real-time Stage-1 (`?`) / Stage-2 verified target pins, live assignment vector lines, first-person MuJoCo POV streams, and Stage-2 gated PaliGemma bounding-box readouts.

## Project Preview

| Highams Park Procedural Map Texture | MuJoCo Spot Close-Up Litter Crop (`224×224`) |
|---|---|
| ![Highams Park procedural OSM map](park_ground_tex.png) | ![MuJoCo Spot litter detection crop](debug_crops/crop_00_spot_4_litter_20.png) |

## Requirements

- Python 3.10 or newer
- MuJoCo 4.0+
- NumPy, Pillow, SciPy
- FastAPI, Uvicorn, PyZMQ, Jinja2 (for the live telemetry dashboard)
- Modal (optional, for real cloud GPU PaliGemma-3B + Gemma-2-2B-IT inference; falls back locally if unavailable)
- `rasterio` or `tifffile` (optional, only needed to regenerate terrain from raw LiDAR GeoTIFFs)

Install dependencies:

```bash
python -m pip install mujoco numpy pillow scipy fastapi uvicorn pyzmq jinja2 modal
```

## Quick Start: MuJoCo Fleet Simulation

The main simulation lives in `spot_fleet_v7.1/`. By default, it launches 5 Spot robots in `PATROL_PARK` inside the interactive MuJoCo viewer:

```bash
python spot_fleet_v7.1/main.py
```

### Scaling Fleet Size & CLI Options

Scale seamlessly to any number of robots (`N ≥ 5`) via `--robots` (or edit `NUM_ROBOTS` in `spot_fleet_v7.1/spot_config.py`):

```bash
python spot_fleet_v7.1/main.py --robots 8
python spot_fleet_v7.1/main.py --robots 10 --speed 2.0
python spot_fleet_v7.1/main.py --headless --steps 3600
python spot_fleet_v7.1/main.py --robots 5 --headless --steps 7200 --no-zmq
```

### Viewer Controls

| Key | Action |
| --- | --- |
| `[` / `]` | Cycle cameras (`overview`, `top_down`, `lakeside_bins`, `cafe_plaza`, `meadow_ridge`, `cafe_rest_bay`, and each `spot_N_front_cam`) |
| `P` | Pause or resume autonomous fleet |
| `R` | Reset robots, visitors, Fog-of-War discovery map, and litter |

## Live Telemetry Dashboard & Tactical Minimap

1. Start the MuJoCo simulation in one terminal:

```bash
python spot_fleet_v7.1/main.py
```

2. Start the FastAPI dashboard in a second terminal:

```bash
python spot_fleet_v7.1/dashboard.py
```

3. Open `http://127.0.0.1:8000` in your browser.

The dashboard fetches static park geometry (zero litter) from `/map_geometry` and streams live ZeroMQ telemetry (`tcp://127.0.0.1:5555`) over SSE (`/events`), rendering the live 2D Fog-of-War tactical radar, assignment vectors, Gemma-2 zone weights & backup alerts, live first-person robot POV feeds, and Stage-2 PaliGemma inspection results.

## Optional: Modal Cloud GPU Inference (PaliGemma-3B + Gemma-2-2B-IT)

To run real pixel-based PaliGemma-3B waste classification and Gemma-2-2B-IT fleet strategy/backup calls on Modal cloud GPUs (`A10G` / `L4` / `L40S` with persistent Hugging Face weight caching):

1. Ensure you have a Modal secret named `huggingface-secret` containing your `HF_TOKEN` (with access granted to `google/paligemma-3b-mix-224` and `google/gemma-2-2b-it`).
2. Deploy the Modal inference app:

```bash
python -m modal deploy spot_fleet_v7.1/modal_ai.py
```

3. *(Optional)* Pre-warm the container and run a quick smoke test before launching `main.py`:

```bash
python -m modal run spot_fleet_v7.1/modal_ai.py
```

If Modal is not deployed or unreachable, `edge_ai.py` automatically falls back to local heuristics without blocking the simulation.

## Building or Regenerating the Park

Pre-generated full-scale park assets are already included in the repository, so you do not need to run the builder for normal runs. To regenerate the scene from the raw mapping data in `mapping data/`:

```bash
python build_park.py --litter 56 --tex-size 2048 --hfield-res 257
```

This outputs `park.xml`, `park_heightfield.npy`, `park_heightfield.json`, `park_ground_tex.png`, `park_litter.json`, `park_bins.json`, and `park_obstacles.json`.

To re-download Google Scanned Objects litter meshes into `assets/litter/`:

```bash
python download_gso_litter.py
```

Categories covered:
- **HAZARDOUS:** Medicine bottle, e-waste computer mouse
- **RECYCLABLE:** Glass bottle, metal coffee tin, glass coffee jar, cardboard box
- **NON_RECYCLABLE:** Disposable takeaway cup, candy bar wrapper

## Repository Layout

| Path | Purpose |
| --- | --- |
| `build_park.py` | Full-scale 1:1 3D Highams Park MuJoCo builder (OSM + DEFRA 1 m LiDAR DTM) |
| `download_gso_litter.py` | Downloads and extracts Google Scanned Objects litter meshes & textures |
| `park.xml` | Generated MuJoCo 4.0 scene with 3D `<hfield>` |
| `park_heightfield.npy` / `.json` | Full-scale `630 m × 1004 m` elevation grid and projection metadata |
| `park_ground_tex.png` | `2048 × 2048` procedural OSM top-down ground texture |
| `park_litter.json` / `park_bins.json` / `park_obstacles.json` | Ground-truth litter spawns, 15 sorting bins, park perimeter, lake, and obstacles |
| `mapping data/` | Raw OpenStreetMap (`highams_park.osm`) and DEFRA LiDAR DTM inputs |
| `assets/litter/` | Photorealistic GSO litter `.obj` meshes and textures |
| `mujoco_menagerie/` | MuJoCo Menagerie Boston Dynamics Spot (`spot_arm.xml`) assets |
| `spot_fleet_v7.1/` | MuJoCo fleet controller, cloud AI bridge, pedestrian crowd, and live dashboard |

### Key Fleet Components (`spot_fleet_v7.1/`)

- `main.py`: Interactive and headless simulation entry point (`--robots`, `--speed`, `--headless`, `--steps`, `--no-zmq`).
- `environment.py`: Dynamic `MjSpec` assembly (Spot fleet + back baskets + Cafe Rest Bay + dynamic litter pool), O(1) bilinear 3D terrain height/normal lookup, OSM footpath parser, optical LOS occlusion raycaster, and Voronoi patrol route generator.
- `robot.py`: 3D terrain-following Spot controller, cached grid A*, `PATROL_PARK` sweeping, physical `±45° / 15 m` FOV scanner, two-stage `INSPECT_TRASH` with pixel-derived bounding boxes, 7-DOF arm pickup/sorting, and Humphry's Cafe rest crouch animation.
- `orchestrator.py`: Strict Fog-of-War `discovered_trash` manager, Hungarian optimizer, periodic cafe patrol dispatch, Gemma-2 backup call coordinator, live POV renderer, and 15 Hz ZeroMQ telemetry publisher.
- `pedestrians.py`: 21 roaming park visitors (families, couples, loners/joggers, and litter-dropping gangs) following 3D terrain.
- `modal_ai.py`: Modal cloud GPU app hosting warm `PaliGemma-3B` + `Gemma-2-2B-IT` endpoints for 2-stage vision classification and zone strategy / backup calls.
- `edge_ai.py`: Non-blocking `ThreadPoolExecutor` bridge to Modal GPU with seamless local heuristic fallback.
- `dashboard.py` & `templates/index.html`: FastAPI + SSE live web dashboard featuring the top-of-page 2D Tactical Fleet Minimap, FOV cones, live assignment vectors, and per-robot PaliGemma cards.
- `spot_config.py`: Central configuration for fleet size (`NUM_ROBOTS`), backpack capacity, FOV parameters, Cafe Rest Bay, dynamic colors, and model IDs.
- `spot_fleet_standalone.py`: Optional NVIDIA Isaac Sim / Omniverse standalone variant.

## Troubleshooting

- **MuJoCo viewer does not open:** Upgrade MuJoCo (`python -m pip install --upgrade mujoco`) and verify with `python spot_fleet_v7.1/main.py --headless --steps 60 --no-zmq`.
- **Missing Boston Dynamics Spot model:** Ensure `mujoco_menagerie/boston_dynamics_spot/spot_arm.xml` is present.
- **Dashboard is not updating:** Confirm `main.py` is running without `--no-zmq`, port `5555` is free for ZeroMQ, and port `8000` is free for FastAPI.
- **Modal GPU cold starts or fallback:** Run `python -m modal deploy spot_fleet_v7.1/modal_ai.py` first; while a container warms up (or if offline), the simulation continues smoothly at 60 FPS using local fallbacks.
