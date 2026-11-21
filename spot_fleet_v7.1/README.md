# NVIDIA Isaac Sim — Autonomous Litter-Collection Robot ("Spot") Version 7.0
## Centralized Fleet Orchestrator + ZeroMQ Telemetry + Dual-Local Edge AI + Live Dashboard

---

### 🚀 Quick Start (Easiest & Most Reliable Method)

Inside **NVIDIA Isaac Sim**:
1. Open **Window -> Script Editor** in Isaac Sim.
2. Open or copy-paste **`spot_fleet_standalone.py`** into the Script Editor.
3. Click **Run (Ctrl+Enter)**.
4. Click the **PLAY** button (Spacebar) on Isaac Sim's left toolbar.
   * All 5 Spot robots will spawn, scan for trash, request Hungarian Algorithm assignments from the Centralized Fleet Orchestrator, inspect trash closeup with PaliGemma, and deposit trash into bins!

---

### 🌐 Live Web Telemetry Dashboard (Outside Isaac Sim)

In any standard terminal or command prompt (CMD / PowerShell / Bash):
```bash
cd spot_fleet_v7
pip install fastapi uvicorn pyzmq jinja2
python dashboard.py
```
Open **http://127.0.0.1:8000** in your browser to view:
- **Fleet Camera Grid (5 Feeds)**: Base64 JPEG crops with PaliGemma inspection HUDs.
- **Global Strategy Radar**: Gemma-2-2B-IT zone congestion weights.
- **Live Fleet Table**: Real-time X/Y/Z positions, yaw, task states, targets, and binned trash counts.

> **Note on ZeroMQ inside Isaac Sim**: If you want Isaac Sim to stream telemetry out to the dashboard, ensure `pyzmq` is installed in Isaac Sim's Python environment. On Windows:
> `C:\Users\<username>\isaacsim\_build\windows-x86_64\release\kit\kit.exe -m pip install pyzmq`
> If `pyzmq` is not installed inside Isaac Sim, Isaac Sim will continue running normally without crashing, but dashboard telemetry will be paused.

---

### 📁 Modular File Structure
- `spot_fleet_standalone.py`: All-in-one drop-in script for Isaac Sim Script Editor (recommended).
- `main.py`: Modular entry point for Isaac Sim.
- `spot_config.py`: Hardcoded coordinates, park dimensions, zones, and cluster configs (renamed from `config.py` to prevent conflicts with OpenCV `cv2/config.py`).
- `environment.py`: USD procedural terrain, lighting, obstacles, and Gaussian rejection spawning.
- `edge_ai.py`: Local PaliGemma-3B Vision + Gemma-2-2B-IT Strategist inference bridge.
- `robot.py`: Spot kinematics, 2-link leg IK gait, A* navigation, and state machine.
- `orchestrator.py`: FleetOrchestrator, Hungarian algorithm optimizer, and ZeroMQ PUB socket.
- `dashboard.py`: External FastAPI server with ZeroMQ SUB and Server-Sent Events (SSE).
- `templates/index.html`: Dark-mode real-time telemetry frontend.
