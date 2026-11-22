#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7.1 / edge_ai.py
Async Modal Cloud GPU Bridge (PaliGemma-3B Vision + Gemma-2-2B-IT Strategist)
with Non-Blocking ThreadPoolExecutor & Automatic Local Heuristic Fallback
================================================================================
Connects to the deployed Modal app `spot-fleet-edge-ai` (`SpotFleetInference`)
defined in `modal_ai.py` via `modal.Cls.from_name(...)`.

All remote GPU inference runs asynchronously in a background ThreadPoolExecutor
so the MuJoCo 4.0 simulation and 3D viewer remain locked at 60 FPS. If Modal is
not deployed, unreachable, or returns an error, every call seamlessly degrades
to the fast local fallback.
================================================================================
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import threading
from typing import Any, Dict, Optional, Tuple

from spot_config import STRATEGY_MODEL_ID, VISION_MODEL_ID

MODAL_APP_NAME: str = "spot-fleet-edge-ai"
MODAL_CLS_NAME: str = "SpotFleetInference"

try:
    from PIL import Image, ImageDraw
    _HAS_PIL = True
except Exception:
    Image = None
    ImageDraw = None
    _HAS_PIL = False

try:
    import modal
    _HAS_MODAL = True
except Exception as _modal_import_err:
    modal = None
    _HAS_MODAL = False


class EdgeAI_RoboticsBridge:
    """
    Async Modal GPU + Local Fallback AI Bridge for the MuJoCo Spot Fleet:
      - Vision Inspector (`google/paligemma-3b-mix-224`):
        `submit_classify_image(image_bytes, ...)` returns a `Future` immediately
        without blocking the 60 FPS simulation loop.
      - Fleet Strategist (`google/gemma-2-2b-it`):
        `compute_zone_priority_weights(zone_summary, sim_time_s)` triggers a
        non-blocking background Modal RPC and returns cached Modal weights (or
        local heuristic weights while warming up) in < 0.1 ms.
    """

    def __init__(
        self,
        vision_model_id: str = VISION_MODEL_ID,
        strategy_model_id: str = STRATEGY_MODEL_ID,
        modal_app_name: str = MODAL_APP_NAME,
        modal_cls_name: str = MODAL_CLS_NAME,
        max_workers: int = 6,
    ) -> None:
        self.vision_model_id = vision_model_id
        self.strategy_model_id = strategy_model_id
        self.modal_app_name = modal_app_name
        self.modal_cls_name = modal_cls_name

        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="ModalAI",
        )
        self._lock = threading.Lock()
        self._is_shutting_down: bool = False
        self._modal_service: Any = None
        self._modal_connected: bool = False
        self._modal_warm: bool = False
        self._modal_error_logged: bool = False

        # Non-blocking strategy future + cached latest Modal Gemma-2 weights & backup calls
        self._strategy_future: Optional[concurrent.futures.Future] = None
        self._cached_zone_weights: Optional[Dict[str, float]] = None
        self._cached_backup_call: Optional[Dict[str, Any]] = None
        self._cached_strategy_source: str = f"fallback-local:{self.strategy_model_id}"

        self._connect_modal()

    def _warmup_worker(self) -> None:
        if self._modal_service is None:
            return
        try:
            res = self._modal_service.warmup.remote()
            self._modal_warm = True
            print(f"[EdgeAI_RoboticsBridge] Modal L4 GPU warm and ready! ({res})")
        except Exception as exc:
            if not self._is_shutting_down:
                print(
                    f"[EdgeAI_RoboticsBridge] Modal warmup warning "
                    f"({type(exc).__name__}: {exc!r})"
                )

    def _connect_modal(self) -> None:
        """Bind a remote handle to the deployed Modal GPU class via `modal.Cls.from_name`."""
        if not _HAS_MODAL or modal is None:
            print(
                "[EdgeAI_RoboticsBridge] Modal SDK unavailable in this environment; "
                "using fast local heuristic fallback."
            )
            return
        try:
            cls_ref = modal.Cls.from_name(self.modal_app_name, self.modal_cls_name)
            self._modal_service = cls_ref()
            self._modal_connected = True
            print(
                f"[EdgeAI_RoboticsBridge] Connected to Modal GPU class "
                f"'{self.modal_app_name}/{self.modal_cls_name}' "
                f"(async ThreadPoolExecutor enabled; warming up L4 container in background...)."
            )
            self._executor.submit(self._warmup_worker)
        except Exception as exc:
            self._modal_service = None
            self._modal_connected = False
            print(
                f"[EdgeAI_RoboticsBridge] Modal class '{self.modal_app_name}/{self.modal_cls_name}' "
                f"unavailable ({type(exc).__name__}: {exc!r}); using fast local fallback."
            )

    def shutdown(self) -> None:
        self._is_shutting_down = True
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    # --------------------------------------------------------------------------
    # Image Encoding & Synthetic Fallback Frame Helpers
    # --------------------------------------------------------------------------

    @staticmethod
    def encode_image_to_base64_jpeg(img: Any) -> Optional[str]:
        """Encodes a PIL Image as a Base64 JPEG string for ZeroMQ JSON broadcast."""
        if img is None:
            return None
        try:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=80)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return None

    @staticmethod
    def encode_bytes_to_base64_jpeg(image_bytes: bytes) -> Optional[str]:
        """Converts raw PNG/JPEG bytes to a compact Base64 JPEG for dashboard streaming."""
        if not image_bytes:
            return None
        if _HAS_PIL and Image is not None:
            try:
                img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80)
                return base64.b64encode(buf.getvalue()).decode("ascii")
            except Exception:
                pass
        return base64.b64encode(image_bytes).decode("ascii")

    def synthesize_local_camera_frame(
        self, candidate: dict, robot_id: str = "Spot", dist_m: float = 1.5
    ):
        """Fallback synthetic 224x224 preview frame if offscreen MuJoCo rendering is unavailable."""
        if not _HAS_PIL or Image is None:
            return None

        variant = candidate.get("variant", "RECYCLABLE")
        sub_type = candidate.get("sub_type", "Unknown Object")

        img = Image.new("RGB", (224, 224), color=(34, 62, 32))
        if ImageDraw is not None:
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, 224, 58], fill=(24, 34, 48))
            draw.line([0, 58, 224, 58], fill=(70, 110, 80), width=1)
            for gx in range(24, 224, 40):
                draw.line([112, 58, gx, 224], fill=(44, 78, 40), width=1)

            if variant == "RECYCLABLE":
                draw.rounded_rectangle([84, 74, 140, 178], radius=10, fill=(175, 222, 248), outline=(25, 65, 95), width=2)
                draw.rectangle([85, 112, 139, 142], fill=(242, 246, 250))
                draw.rectangle([98, 58, 126, 74], fill=(30, 95, 210))
            elif variant == "NON_RECYCLABLE":
                draw.polygon([(78, 82), (146, 82), (134, 178), (90, 178)], fill=(182, 132, 84), outline=(70, 45, 22))
                draw.rectangle([82, 114, 142, 144], fill=(138, 92, 50))
                draw.rounded_rectangle([72, 70, 152, 84], radius=4, fill=(242, 242, 242))
            elif variant in ("HAZARDOUS", "BATTERY_CIG_LEAF"):
                draw.rounded_rectangle([82, 84, 142, 176], radius=6, fill=(190, 38, 34), outline=(245, 200, 20), width=2)
                draw.rectangle([82, 84, 142, 114], fill=(242, 198, 22))
                draw.rectangle([100, 72, 124, 84], fill=(210, 218, 225))
            else:
                draw.ellipse([58, 92, 168, 178], fill=(116, 114, 108), outline=(62, 60, 56), width=2)

            draw.rectangle([42, 48, 182, 190], outline=(16, 235, 160), width=1)
            draw.text((8, 8), f"CAM: {robot_id}", fill=(180, 245, 220))
            draw.text((8, 24), f"RNG: {dist_m:.2f}m | 224x224", fill=(140, 200, 255))
            draw.text((8, 204), sub_type[:28], fill=(245, 245, 245))
        return img

    # --------------------------------------------------------------------------
    # Local Heuristic Fallbacks (Used automatically if Modal is unreachable)
    # --------------------------------------------------------------------------

    def _local_fallback_zone_weights(
        self, global_fleet_summary: Dict[str, Dict[str, int]]
    ) -> Tuple[Dict[str, float], str]:
        computed_weights: Dict[str, float] = {}
        for zone_name, stats in global_fleet_summary.items():
            p_cnt = stats.get("pedestrians", 0)
            g_cnt = stats.get("gang_members", 0)
            t_cnt = stats.get("trash_items", 0)
            s_cnt = stats.get("struggling_robots", 0)
            # Prioritize heavy litter, gang hotspots, and struggling robots!
            modifier = (
                1.0
                + (p_cnt * 0.08)
                - min(0.50, t_cnt * 0.07)
                - (0.22 if s_cnt > 0 else 0.0)
                - (0.10 if g_cnt > 0 and t_cnt > 0 else 0.0)
            )
            computed_weights[zone_name] = round(max(0.45, min(2.50, modifier)), 2)
        return computed_weights, f"fallback-local:{self.strategy_model_id}"

    def _local_fallback_classify(
        self,
        candidate: Optional[dict],
        image_b64: Optional[str],
        blocked_ahead: bool = False,
    ) -> Dict[str, Any]:
        cand = candidate or {}
        sub_type = cand.get("sub_type", "Unknown Park Object")
        true_variant = cand.get("variant", cand.get("category", "RECYCLABLE"))
        sub_l = sub_type.lower()

        if "rock" in sub_l or "stone" in sub_l or true_variant == "ROCK_OBSTACLE":
            det_cat = "ROCK_OBSTACLE"
        elif true_variant in ("HAZARDOUS", "RECYCLABLE", "NON_RECYCLABLE"):
            det_cat = true_variant
        elif any(k in sub_l for k in ("battery", "medicine", "ewaste", "mouse", "chemical", "hazard")):
            det_cat = "HAZARDOUS"
        elif any(k in sub_l for k in ("bottle", "can", "jar", "cardboard", "box", "carton")):
            det_cat = "RECYCLABLE"
        else:
            det_cat = "NON_RECYCLABLE"

        is_rock = det_cat == "ROCK_OBSTACLE"
        return {
            "source": f"fallback-local:{self.vision_model_id}",
            "detected_category": det_cat,
            "visual_caption": sub_type,
            "sub_type": sub_type,
            "should_pick_up": not is_rock,
            "confidence": 0.95,
            "reverse_required": is_rock or blocked_ahead,
            "image_b64": image_b64,
        }

    # --------------------------------------------------------------------------
    # Async Modal GPU Vision Classification (PaliGemma-3B-mix-224)
    # --------------------------------------------------------------------------

    def _classify_image_worker(
        self,
        image_bytes: bytes,
        candidate: Optional[dict],
        dist_m: float,
        robot_id: str,
    ) -> Dict[str, Any]:
        image_b64 = self.encode_bytes_to_base64_jpeg(image_bytes)
        sub_type = (candidate or {}).get("sub_type", "Observed Object")

        if self._modal_connected and self._modal_service is not None and image_bytes:
            try:
                # Strictly pixel-only remote call: NO ground-truth item name or sub_type sent!
                res = self._modal_service.classify_image.remote(image_bytes)
                if isinstance(res, dict) and "detected_category" in res:
                    det_cat = str(res["detected_category"]).upper()
                    if det_cat not in ("HAZARDOUS", "RECYCLABLE", "NON_RECYCLABLE", "ROCK_OBSTACLE"):
                        det_cat = "NON_RECYCLABLE"
                    is_rock = det_cat == "ROCK_OBSTACLE"
                    caption = str(res.get("visual_caption", "")).strip()
                    print(
                        f"[{robot_id} MODAL PaliGemma] pixels -> {det_cat} "
                        f"(caption='{caption}', conf={float(res.get('confidence', 0.9)):.2f})"
                    )
                    return {
                        "source": str(res.get("source", f"modal:{self.vision_model_id}")),
                        "detected_category": det_cat,
                        "visual_caption": caption,
                        "raw_response": res.get("raw_response", ""),
                        "sub_type": caption or sub_type,
                        "should_pick_up": bool(res.get("should_pick_up", not is_rock)),
                        "confidence": float(res.get("confidence", 0.92)),
                        "reverse_required": is_rock,
                        "image_b64": image_b64,
                    }
            except Exception as exc:
                with self._lock:
                    if not self._modal_error_logged and not self._is_shutting_down:
                        self._modal_error_logged = True
                        print(
                            f"[EdgeAI_RoboticsBridge] Modal classify_image error "
                            f"({type(exc).__name__}: {exc!r}); falling back to local heuristic."
                        )

        return self._local_fallback_classify(candidate, image_b64)

    def submit_classify_image(
        self,
        image_bytes: bytes,
        candidate: Optional[dict] = None,
        dist_m: float = 1.5,
        robot_id: str = "spot",
    ) -> concurrent.futures.Future:
        """
        Submits a 224x224 PNG/JPEG robot camera frame to Modal PaliGemma-3B
        asynchronously in the background ThreadPoolExecutor.
        Returns a `concurrent.futures.Future` immediately (zero main-loop blocking).
        """
        return self._executor.submit(
            self._classify_image_worker,
            image_bytes,
            candidate,
            dist_m,
            robot_id,
        )

    def classify_closeup_with_vision_model(
        self,
        candidate: dict,
        spot_pose: Tuple[float, float, float],
        dist_m: float,
        blocked_ahead: bool,
        robot_id: str = "Spot",
        image_bytes: Optional[bytes] = None,
    ) -> dict:
        """Synchronous convenience wrapper (falls back cleanly if called directly)."""
        if image_bytes:
            return self._classify_image_worker(image_bytes, candidate, dist_m, robot_id)
        frame = self.synthesize_local_camera_frame(candidate, robot_id=robot_id, dist_m=dist_m)
        b64 = self.encode_image_to_base64_jpeg(frame)
        return self._local_fallback_classify(candidate, b64, blocked_ahead=blocked_ahead)

    # --------------------------------------------------------------------------
    # Async Modal GPU Fleet Strategy (Gemma-2-2B-IT)
    # --------------------------------------------------------------------------

    def _compute_zone_weights_worker(
        self, zone_summary: Dict[str, Dict[str, int]]
    ) -> Tuple[Dict[str, float], str]:
        if self._modal_connected and self._modal_service is not None:
            try:
                res = self._modal_service.compute_zone_weights.remote(zone_summary)
                if isinstance(res, dict) and isinstance(res.get("zone_weights"), dict):
                    weights = {
                        z: round(max(0.4, min(3.5, float(res["zone_weights"].get(z, 1.0)))), 2)
                        for z in zone_summary.keys()
                    }
                    src = str(res.get("source", f"modal:{self.strategy_model_id}"))
                    backup_call = res.get("backup_call") if isinstance(res.get("backup_call"), dict) else None
                    with self._lock:
                        self._cached_zone_weights = weights
                        self._cached_strategy_source = src
                        if backup_call and backup_call.get("needed"):
                            self._cached_backup_call = dict(backup_call)
                    print(f"[EdgeAI_RoboticsBridge MODAL Gemma-2] Updated zone weights ({src}): {weights}")
                    return weights, src
            except Exception as exc:
                with self._lock:
                    if not self._modal_error_logged and not self._is_shutting_down:
                        self._modal_error_logged = True
                        print(
                            f"[EdgeAI_RoboticsBridge] Modal compute_zone_weights error "
                            f"({type(exc).__name__}: {exc!r}); falling back to local heuristic."
                        )

        weights, src = self._local_fallback_zone_weights(zone_summary)
        with self._lock:
            self._cached_zone_weights = weights
            self._cached_strategy_source = src
        return weights, src

    def submit_zone_weights(
        self, global_fleet_summary: Dict[str, Dict[str, int]]
    ) -> concurrent.futures.Future:
        """Submits zone summary to Modal Gemma-2-2B-IT asynchronously."""
        summary_copy = {z: dict(st) for z, st in global_fleet_summary.items()}
        return self._executor.submit(self._compute_zone_weights_worker, summary_copy)

    def compute_zone_priority_weights(
        self,
        global_fleet_summary: Dict[str, Dict[str, int]],
        sim_time_s: float,
    ) -> Tuple[Dict[str, float], str]:
        """
        Non-blocking strategy entrypoint called by FleetOrchestrator every 30s:
          - Harvests any completed async Modal Gemma-2 result immediately.
          - Dispatches a fresh background Modal Gemma-2 request if none is running.
          - Returns latest cached Modal weights (or fast local heuristic weights
            while the initial Modal request is in flight) without freezing 60 FPS.
        """
        # Harvest completed background future if ready
        if self._strategy_future is not None and self._strategy_future.done():
            try:
                self._strategy_future.result()
            except Exception:
                pass
            self._strategy_future = None

        # Kick off an async Modal Gemma-2 update in the ThreadPoolExecutor
        if self._modal_connected and self._strategy_future is None:
            self._strategy_future = self.submit_zone_weights(global_fleet_summary)

        with self._lock:
            if self._cached_zone_weights is not None:
                return dict(self._cached_zone_weights), self._cached_strategy_source

        return self._local_fallback_zone_weights(global_fleet_summary)

    def request_backup_dispatch(
        self,
        zone_summary: Dict[str, Dict[str, int]],
        struggling_robot_id: str,
        target_zone: str,
        local_backlog: int,
        available_backup_count: int,
    ) -> Dict[str, Any]:
        """
        Called immediately when a Spot is struggling / overwhelmed by a litter surge
        (e.g., gang dumping trash). Kicks off an immediate async Modal Gemma-2
        re-plan with the struggling-robot context and returns a non-blocking
        backup dispatch decision (using Gemma-2's cached directive if fresh, or
        deterministic reinforcement sizing immediately so backup launches at 60 FPS).
        """
        if self._modal_connected and (self._strategy_future is None or self._strategy_future.done()):
            self._strategy_future = self.submit_zone_weights(zone_summary)

        with self._lock:
            cached_bc = self._cached_backup_call
            self._cached_backup_call = None
            src = self._cached_strategy_source

        if cached_bc and cached_bc.get("needed") and cached_bc.get("target_zone") == target_zone:
            extra = max(1, min(available_backup_count, int(cached_bc.get("extra_robots", 2))))
            return {
                "needed": True,
                "target_zone": target_zone,
                "extra_robots": extra,
                "reason": cached_bc.get("reason") or f"Gemma-2 reinforcing {struggling_robot_id} in {target_zone}",
                "source": src,
            }

        # Immediate responsive reinforcement sizing (1-3 robots based on backlog & gang presence)
        z_stats = zone_summary.get(target_zone, {})
        gang_cnt = int(z_stats.get("gang_members", 0))
        extra = 1 if local_backlog <= 4 and gang_cnt == 0 else (2 if local_backlog <= 7 else 3)
        extra = max(1, min(available_backup_count, extra))
        cause = f"{local_backlog} items" + (f" + gang({gang_cnt})" if gang_cnt > 0 else "")
        return {
            "needed": True,
            "target_zone": target_zone,
            "extra_robots": extra,
            "reason": f"{struggling_robot_id} overwhelmed ({cause}) in {target_zone}",
            "source": src,
        }
