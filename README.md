# Highams Park Spot Litter-Picking Robot

This project builds a full-scale MuJoCo simulation of Highams Park in London and runs a fleet of Boston Dynamics Spot robots that autonomously find, collect, classify, and deposit litter.

The repository includes:

- A generated 150 m x 150 m MuJoCo park scene based on OpenStreetMap geometry and DEFRA 1 m LiDAR terrain data.
- Five or more dynamic Spot robots with four-legged control, arm grasping, backpacks, and A* navigation.
- Clustered litter assets in hazardous, recyclable, and non-recyclable categories.
- Sorting bins for each waste category.
- ZeroMQ telemetry and a FastAPI dashboard for live fleet monitoring.
- An optional NVIDIA Isaac Sim/Omniverse standalone implementation.

## MuJoCo Fleet Simulation

The main supported simulation is the MuJoCo version in `spot_fleet_v7.1/`.

```powershell
python spot_fleet_v7.1\main.py
```

Default settings launch five robots in the interactive MuJoCo viewer.

### Headless mode

```powershell
python spot_fleet_v7.1\main.py --headless --steps 3600
```

Change the fleet size or simulation speed:

```powershell
python spot_fleet_v7.1\main.py --robots 10 --speed 2.0
python spot_fleet_v7.1\main.py --robots 5 --headless --steps 7200 --no-zmq
```

Viewer controls:

| Key | Action |
|---|---|
| `[` / `]` | Cycle between overview and predefined park cameras |
| `P` | Pause or resume the fleet |
| `R` | Reset robots and litter |

## Live Telemetry Dashboard

Start the simulation in one terminal:

```powershell
python spot_fleet_v7.1\main.py
```

Start the dashboard in a second terminal:

```powershell
python -m pip install fastapi uvicorn pyzmq jinja2
python spot_fleet_v7.1\dashboard.py
```

Open <http://127.0.0.1:8000>.

The dashboard receives live JSON telemetry over ZeroMQ at `tcp://127.0.0.1:5555` and shows robot positions, task states, targets, backpacks, deposited litter, and camera feeds.

## Building or Regenerating the Park

The repository already contains generated park assets, so park generation is not required for normal simulation runs.

To regenerate the scene:

```powershell
python -m pip install numpy pillow scipy
python build_park.py
```

Optional LiDAR raster support:

```powershell
python -m pip install rasterio
```

Generation options:

```powershell
python build_park.py --litter 56 --tex-size 2048 --hfield-res 257
python build_park.py --mapping-dir "mapping data" --osm "mapping data\highams_park.osm"
```

The generator discovers OSM and DEFRA DTM files under `mapping data/`. It produces:

- `park.xml`
- `park_heightfield.npy`
- `park_heightfield.json`
- `park_litter.json`
- `park_bins.json`
- `park_obstacles.json`
- `park_satellite.png`
- `park_ground_tex.png`, when enabled by the generator

## Litter Assets

The Google Scanned Objects litter meshes can be downloaded with:

```powershell
python download_gso_litter.py
```

Downloaded assets are stored in `assets/litter/`. They cover:

- **HAZARDOUS**: medicine bottle and electronic waste
- **RECYCLABLE**: glass bottle, metal can, glass jar, and cardboard box
- **NON_RECYCLABLE**: disposable cup and candy wrapper

## Requirements

- Python 3.10 or newer
- MuJoCo 4.0
- NumPy
- Pillow
- SciPy, optional for terrain smoothing
- rasterio or tifffile, optional for generating terrain from a GeoTIFF
- FastAPI, Uvicorn, PyZMQ, and Jinja2 for the dashboard

Install the primary MuJoCo dependencies:

```powershell
python -m pip install mujoco numpy pillow scipy fastapi uvicorn pyzmq jinja2
```

## Repository Layout

| Path | Purpose |
|---|---|
| `build_park.py` | Generates the MuJoCo park scene and JSON asset metadata |
| `download_gso_litter.py` | Downloads and extracts Google Scanned Objects litter meshes |
| `park.xml` | Generated MuJoCo scene |
| `park_heightfield.npy` | 150 m terrain heightfield |
| `park_litter.json` | Generated litter positions and categories |
| `park_bins.json` | Sorting-bin locations |
| `park_obstacles.json` | Park boundaries and obstacle geometry |
| `mapping data/` | OSM and DEFRA LiDAR inputs |
| `assets/litter/` | Photorealistic litter meshes and textures |
| `mujoco_menagerie/` | Third-party MuJoCo robot assets, including Spot |
| `spot_fleet_v7.1/` | MuJoCo fleet controller and dashboard |

## Key Fleet Components

- `spot_fleet_v7.1/main.py` - interactive and headless simulation entry point
- `spot_fleet_v7.1/environment.py` - scene assembly, terrain sampling, and obstacle map
- `spot_fleet_v7.1/robot.py` - Spot gait, navigation, arm motion, and litter state machine
- `spot_fleet_v7.1/orchestrator.py` - Hungarian task assignment and ZeroMQ publishing
- `spot_fleet_v7.1/dashboard.py` - live FastAPI/SSE dashboard
- `spot_fleet_v7.1/spot_config.py` - robot count, capacity, workspace paths, and model settings
- `spot_fleet_v7.1/spot_fleet_standalone.py` - NVIDIA Isaac Sim/Omniverse standalone variant

Robot, camera, and simulation settings can be changed in `spot_fleet_v7.1/spot_config.py`.

## Optional Isaac Sim Version

`spot_fleet_v7.1/spot_fleet_standalone.py` is written for NVIDIA Isaac Sim's Script Editor. Open that file in Isaac Sim, run it, and then press the Isaac Sim `PLAY` button.

This variant uses the Isaac Sim/Omniverse Python environment and requires Isaac Sim modules such as `omni.usd`, `pxr`, and `carb`; it is separate from the standard MuJoCo entry point.

## Troubleshooting

**MuJoCo viewer does not open**

```powershell
python -m pip install --upgrade mujoco
python spot_fleet_v7.1\main.py --headless --steps 60
```

**Missing generated park files**

Run `python build_park.py` from the repository root. The builder is designed to discover the OSM and LiDAR assets inside `mapping data/`.

**Missing Boston Dynamics Spot model**

The MuJoCo runner expects:

```text
mujoco_menagerie\boston_dynamics_spot\spot_arm.xml
```

**Dashboard is not updating**

- Keep the MuJoCo simulation running.
- Verify the dashboard is listening on port `8000`.
- Verify port `5555` is available.
- Start with `python spot_fleet_v7.1\main.py --no-zmq` only if telemetry is deliberately not required.
