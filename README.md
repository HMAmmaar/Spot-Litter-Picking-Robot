# Highams Park Spot Litter-Picking Robot

A full-scale MuJoCo simulation of **Highams Park** in East London, running an autonomous fleet of Boston Dynamics Spot robots that locate, collect, classify, and deposit litter across real park terrain.

## Why This Project?

Highams Park is my local park. Like most busy London green spaces, it sees heavy footfall on weekends and warm days, leaving behind clusters of bottles, cans, wrappers, and occasional hazardous waste scattered across grass, footpaths, and slopes.

Standard wheeled cleaning robots struggle with uneven parkland, kerbs, and soft ground. This project explores using a coordinated fleet of legged robots (Boston Dynamics Spot) on real-world topography, combining open geospatial data (OpenStreetMap and DEFRA 1 m LiDAR) with multi-robot task allocation, pathfinding, and live telemetry.

## Features

- **Real-world 150 m x 150 m park scene:** Generated directly from OpenStreetMap geometry and DEFRA 1 m LiDAR digital terrain model (DTM) data.
- **Autonomous Spot fleet:** Five or more dynamic Spot robots with four-legged gait control, arm grasping, onboard backpacks, and A* navigation around park obstacles.
- **Multi-robot task allocation:** Central orchestrator using the Hungarian algorithm to assign litter targets efficiently across the fleet.
- **Categorised waste and sorting:** Photorealistic litter meshes (Google Scanned Objects) grouped into hazardous, recyclable, and non-recyclable categories with dedicated sorting bins.
- **Live telemetry dashboard:** Real-time fleet monitoring over ZeroMQ and FastAPI, showing robot positions, task states, backpack loads, deposited counts, and camera feeds.
- **Optional Isaac Sim support:** Includes a standalone NVIDIA Isaac Sim / Omniverse variant.

## Project Preview

| Highams Park satellite view | MuJoCo litter detection crop |
|---|---|
| ![Highams Park satellite view](park_satellite.png) | ![MuJoCo Spot litter detection crop](debug_crops/crop_04_spot_2_litter_11.png) |

The satellite image shows the real park area used as the source map. The crop demonstrates a Spot robot's close-up view of litter in the MuJoCo environment.

## Requirements

- Python 3.10 or newer
- MuJoCo 4.0
- NumPy, Pillow
- SciPy (optional, for terrain smoothing)
- `rasterio` or `tifffile` (optional, for generating terrain from GeoTIFF)
- FastAPI, Uvicorn, PyZMQ, and Jinja2 (for the live dashboard)

Install the primary dependencies:

```bash
python -m pip install mujoco numpy pillow scipy fastapi uvicorn pyzmq jinja2
```

## Quick Start: MuJoCo Fleet Simulation

The main supported simulation lives in `spot_fleet_v7.1/`. By default, it launches five Spot robots in the interactive MuJoCo viewer:

```bash
python spot_fleet_v7.1\main.py
```

### CLI Options

Run in headless mode for benchmarking or batch runs:

```bash
python spot_fleet_v7.1\main.py --headless --steps 3600
```

Adjust fleet size, simulation speed, or disable ZeroMQ telemetry:

```bash
python spot_fleet_v7.1\main.py --robots 10 --speed 2.0
python spot_fleet_v7.1\main.py --robots 5 --headless --steps 7200 --no-zmq
```

### Viewer Controls

| Key | Action |
| --- | --- |
| `[` / `]` | Cycle between overview and predefined park cameras |
| `P` | Pause or resume the fleet |
| `R` | Reset robots and litter |

## Live Telemetry Dashboard

1. Start the simulation in one terminal:

```bash
python spot_fleet_v7.1\main.py
```

2. Start the dashboard in a second terminal:

```bash
python -m pip install fastapi uvicorn pyzmq jinja2
python spot_fleet_v7.1\dashboard.py
```

3. Open `http://127.0.0.1:8000` in your browser.

The dashboard subscribes to live JSON telemetry over ZeroMQ at `tcp://127.0.0.1:5555` and displays robot positions, task states, active targets, backpack contents, deposited litter counts, and camera feeds.

## Building or Regenerating the Park

Pre-generated park assets are already included in the repository, so you do not need to run the builder for normal simulation runs.

To regenerate the scene from the raw mapping data:

```bash
python -m pip install numpy pillow scipy
python build_park.py
```

For optional LiDAR raster support:

```bash
python -m pip install rasterio
```

### Generation Options

```bash
python build_park.py --litter 56 --tex-size 2048 --hfield-res 257
python build_park.py --mapping-dir "mapping data" --osm "mapping data\highams_park.osm"
```

The generator automatically discovers OSM and DEFRA DTM files under `mapping data/` and outputs:

- `park.xml`
- `park_heightfield.npy` and `park_heightfield.json`
- `park_litter.json`
- `park_bins.json`
- `park_obstacles.json`
- `park_satellite.png`
- `park_ground_tex.png` (when enabled)

## Litter Assets

Download and extract the Google Scanned Objects litter meshes into `assets/litter/`:

```bash
python download_gso_litter.py
```

The downloaded assets cover three waste categories:

- **HAZARDOUS:** Medicine bottle, electronic waste
- **RECYCLABLE:** Glass bottle, metal can, glass jar, cardboard box
- **NON_RECYCLABLE:** Disposable cup, candy wrapper

## Repository Layout

| Path | Purpose |
| --- | --- |
| `build_park.py` | Generates the MuJoCo park scene and JSON asset metadata |
| `download_gso_litter.py` | Downloads and extracts Google Scanned Objects litter meshes |
| `park.xml` | Generated MuJoCo scene |
| `park_heightfield.npy` | 150 m terrain heightfield |
| `park_litter.json` | Generated litter positions and categories |
| `park_bins.json` | Sorting-bin locations |
| `park_obstacles.json` | Park boundaries and obstacle geometry |
| `mapping data/` | OpenStreetMap and DEFRA LiDAR inputs |
| `assets/litter/` | Photorealistic litter meshes and textures |
| `mujoco_menagerie/` | Third-party MuJoCo robot assets, including Spot |
| `spot_fleet_v7.1/` | MuJoCo fleet controller and live dashboard |

### Key Fleet Components (`spot_fleet_v7.1/`)

- `main.py`: Interactive and headless simulation entry point.
- `environment.py`: Scene assembly, terrain sampling, and obstacle map.
- `robot.py`: Spot gait, A* navigation, arm motion, and litter-picking state machine.
- `orchestrator.py`: Hungarian task assignment and ZeroMQ telemetry publishing.
- `dashboard.py`: Live FastAPI / Server-Sent Events (SSE) dashboard.
- `spot_config.py`: Robot count, backpack capacity, camera presets, workspace paths, and model settings.
- `spot_fleet_standalone.py`: NVIDIA Isaac Sim / Omniverse standalone variant.

## Optional Isaac Sim Version

`spot_fleet_v7.1/spot_fleet_standalone.py` is built for NVIDIA Isaac Sim's Script Editor. Open the file inside Isaac Sim, execute it, and press **PLAY**.

This variant runs inside the Isaac Sim / Omniverse Python environment and requires Isaac Sim modules (`omni.usd`, `pxr`, `carb`). It is completely separate from the standard MuJoCo entry point.

## Troubleshooting

**MuJoCo viewer does not open**
Upgrade MuJoCo and test a short headless run to verify the physics backend:

```bash
python -m pip install --upgrade mujoco
python spot_fleet_v7.1\main.py --headless --steps 60
```

**Missing generated park files**
Run `python build_park.py` from the repository root. The builder automatically discovers the OSM and LiDAR files inside `mapping data/`.

**Missing Boston Dynamics Spot model**
Ensure the MuJoCo Menagerie Spot asset is present at:
`mujoco_menagerie\boston_dynamics_spot\spot_arm.xml`

**Dashboard is not updating**
- Confirm the MuJoCo simulation is actively running.
- Check that the dashboard is listening on port `8000` and port `5555` is free for ZeroMQ.
- Only pass `--no-zmq` to `main.py` if you intentionally want to disable telemetry.