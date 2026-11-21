#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7 / dashboard.py
Standalone FastAPI Live Telemetry & Edge AI Dashboard Server (Outside Isaac Sim)
================================================================================
HOW TO RUN (Outside Isaac Sim in any Python 3.9+ terminal):
  pip install fastapi uvicorn pyzmq jinja2
  python dashboard.py
Then open http://127.0.0.1:8000 in your browser.
================================================================================
"""

import asyncio
from contextlib import asynccontextmanager
import json
import os
import threading
import time
from typing import Any, Dict

import uvicorn
import zmq
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from spot_config import BACKPACK_CAPACITY, NUM_ROBOTS, ZMQ_TELEMETRY_CONNECT_ADDRESS, ZONE_NAMES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    worker = threading.Thread(target=_zmq_subscriber_worker, name="ZMQSubWorker", daemon=True)
    worker.start()
    try:
        yield
    finally:
        _STOP_EVENT.set()


app = FastAPI(
    title="Spot Fleet Edge AI Telemetry Dashboard",
    description="Real-time ZeroMQ SUB + FastAPI SSE Dashboard for MuJoCo 4.0 Highams Park Spot Fleet",
    version="7.1.0",
    lifespan=lifespan,
)

# Shared thread-safe telemetry snapshot updated by the background ZeroMQ SUB thread
_TELEMETRY_LOCK = threading.Lock()
_LATEST_TELEMETRY: Dict[str, Any] = {
    "connected": False,
    "last_update_ts": 0.0,
    "sim_time_s": 0.0,
    "next_strategy_in_s": 30.0,
    "num_robots": NUM_ROBOTS,
    "backpack_capacity": BACKPACK_CAPACITY,
    "robots": {
        f"spot_{i}": {
            "robot_id": f"spot_{i}",
            "position": [0.0, 0.0],
            "yaw_deg": 0.0,
            "zone": "ZONE_CENTER",
            "task_state": "WAITING_FOR_MUJOCO_ZMQ",
            "backpack_count": 0,
            "backpack_capacity": BACKPACK_CAPACITY,
            "assigned_target": None,
            "total_deposited": 0,
        }
        for i in range(NUM_ROBOTS)
    },
    "vision_feeds": {},
    "strategy": {
        "model_id": "google/gemma-2-2b-it",
        "source": "awaiting-zmq-stream",
        "zone_weights": {z: 1.0 for z in ZONE_NAMES},
        "zone_stats": {z: {"pedestrians": 0, "trash_items": 0} for z in ZONE_NAMES},
    },
    "fleet_totals": {
        "remaining_free_trash": 0,
        "total_carried": 0,
        "total_binned": 0,
    },
}

_STOP_EVENT = threading.Event()


def _zmq_subscriber_worker() -> None:
    """
    Background daemon thread with a ZeroMQ SUB socket listening to `tcp://127.0.0.1:5555`.
    Receives JSON telemetry packets from Isaac Sim's `FleetOrchestrator` without blocking
    either the physics loop or the FastAPI event loop.
    """
    ctx = zmq.Context()
    sub_socket = ctx.socket(zmq.SUB)
    sub_socket.setsockopt(zmq.CONFLATE, 1)  # Always keep only the most recent frame
    sub_socket.setsockopt(zmq.RCVTIMEO, 500)
    sub_socket.connect(ZMQ_TELEMETRY_CONNECT_ADDRESS)
    sub_socket.setsockopt_string(zmq.SUBSCRIBE, "")

    print(f"[Dashboard ZMQ SUB] Listening for MuJoCo telemetry on {ZMQ_TELEMETRY_CONNECT_ADDRESS}...")
    while not _STOP_EVENT.is_set():
        try:
            msg = sub_socket.recv_json()
            if isinstance(msg, dict):
                with _TELEMETRY_LOCK:
                    _LATEST_TELEMETRY.update(msg)
                    _LATEST_TELEMETRY["connected"] = True
                    _LATEST_TELEMETRY["last_update_ts"] = time.time()
        except zmq.Again:
            with _TELEMETRY_LOCK:
                if time.time() - _LATEST_TELEMETRY.get("last_update_ts", 0.0) > 3.0:
                    _LATEST_TELEMETRY["connected"] = False
        except Exception:
            time.sleep(0.1)

    sub_socket.close(linger=0)
    ctx.term()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/state", response_class=JSONResponse)
async def get_current_state():
    with _TELEMETRY_LOCK:
        snapshot = dict(_LATEST_TELEMETRY)
    return snapshot


@app.get("/events")
async def sse_telemetry_stream(request: Request):
    """
    Server-Sent Events (SSE) endpoint that pushes real-time ZMQ telemetry to connected
    browsers at ~15 Hz with automatic browser reconnection support.
    """
    async def event_generator():
        while True:
            if await request.is_disconnected():
                break
            with _TELEMETRY_LOCK:
                payload_str = json.dumps(_LATEST_TELEMETRY)
            yield f"data: {payload_str}\n\n"
            await asyncio.sleep(0.066)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
