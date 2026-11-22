#!/usr/bin/env python3
"""
================================================================================
spot_fleet_v7.1 / modal_ai.py
Modal Cloud GPU Inference Service (A10G / L4 / L40S fallback) for Spot Fleet AI:
  - Stage 1 Vision    : google/paligemma-3b-mix-224 (strictly pixel-based VQA)
  - Stage 2 Reasoning : google/gemma-2-2b-it (waste sorting + zone strategy)
================================================================================
Deploy once before running `main.py`:
    python -m modal deploy spot_fleet_v7.1/modal_ai.py

Warm the *deployed* container & run a quick smoke test (stays warm 5 min):
    python -m modal run spot_fleet_v7.1/modal_ai.py
================================================================================
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict

import modal

APP_NAME = "spot-fleet-edge-ai"
VISION_MODEL_ID = "google/paligemma-3b-mix-224"
STRATEGY_MODEL_ID = "google/gemma-2-2b-it"
HF_CACHE_DIR = "/root/.cache/huggingface"

app = modal.App(APP_NAME)

# Persistent volume keeps the ~11 GB HF weights cached across container restarts
hf_cache_volume = modal.Volume.from_name("spot-fleet-hf-cache", create_if_missing=True)

inference_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0",
        "transformers>=4.45.0",
        "accelerate>=0.34.0",
        "bitsandbytes>=0.43.0",
        "pillow>=10.0.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
    )
    .env({"HF_HOME": HF_CACHE_DIR})
)


@app.cls(
    gpu=["A10G", "L4", "L40S"],
    image=inference_image,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={HF_CACHE_DIR: hf_cache_volume},
    scaledown_window=300,
    max_containers=2,
)
@modal.concurrent(max_inputs=12)
class SpotFleetInference:
    """
    Warm 24GB+ GPU container (A10G / L4 / L40S) holding both PaliGemma-3B (vision)
    and Gemma-2-2B-IT (reasoning & fleet strategy) in VRAM for fast remote calls.
    """

    @modal.enter()
    def load_models(self) -> None:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
            PaliGemmaForConditionalGeneration,
        )

        self._gpu_lock = threading.Lock()
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"

        print(f"[Modal SpotFleetInference] Loading {VISION_MODEL_ID} ({self.dtype}) on {gpu_name}...")
        self.vision_processor = AutoProcessor.from_pretrained(
            VISION_MODEL_ID,
            token=hf_token,
        )
        self.vision_model = PaliGemmaForConditionalGeneration.from_pretrained(
            VISION_MODEL_ID,
            dtype=self.dtype,
            token=hf_token,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.vision_model.eval()

        print(f"[Modal SpotFleetInference] Loading {STRATEGY_MODEL_ID} ({self.dtype}) on {gpu_name}...")
        self.strategy_tokenizer = AutoTokenizer.from_pretrained(
            STRATEGY_MODEL_ID,
            token=hf_token,
        )
        self.strategy_model = AutoModelForCausalLM.from_pretrained(
            STRATEGY_MODEL_ID,
            dtype=self.dtype,
            token=hf_token,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.strategy_model.eval()

        try:
            hf_cache_volume.commit()
        except Exception:
            pass

        self.gpu_name = gpu_name
        print(f"[Modal SpotFleetInference] Both models warm on {gpu_name} VRAM and ready.")

    @modal.method()
    def warmup(self) -> Dict[str, str]:
        """Lightweight readiness ping to wake the GPU container."""
        return {
            "status": "ready",
            "gpu": getattr(self, "gpu_name", self.device),
            "vision_model": VISION_MODEL_ID,
            "strategy_model": STRATEGY_MODEL_ID,
        }

    def _run_paligemma(self, image: Any, prompt: str, max_new_tokens: int = 20) -> str:
        import torch

        inputs = self.vision_processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        ).to(self.device)
        if "pixel_values" in inputs and self.device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)

        with torch.inference_mode():
            output_ids = self.vision_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        input_len = inputs["input_ids"].shape[-1]
        return self.vision_processor.decode(
            output_ids[0][input_len:], skip_special_tokens=True
        ).strip()

    def _run_gemma(self, user_prompt: str, max_new_tokens: int = 96) -> str:
        import torch

        formatted = (
            f"<start_of_turn>user\n{user_prompt}\n<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        inputs = self.strategy_tokenizer(formatted, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output_ids = self.strategy_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
        return self.strategy_tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    @modal.method()
    def classify_image(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        2-Stage strictly pixel-based classification (ZERO ground-truth text passed):
          1. PaliGemma-3B perceives the object & material directly from the 224x224 pixels.
          2. Gemma-2-2B-IT classifies PaliGemma's visual observation into:
             HAZARDOUS, RECYCLABLE, NON_RECYCLABLE, or ROCK_OBSTACLE.
        """
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if image.size != (224, 224):
            image = image.resize((224, 224), Image.Resampling.BILINEAR)

        with self._gpu_lock:
            # Stage 1: Pure pixel perception with PaliGemma-3B
            obj_name = self._run_paligemma(
                image,
                "<image>answer en what object is on the ground in the center?",
                max_new_tokens=18,
            )
            obj_material = self._run_paligemma(
                image,
                "<image>answer en what material and color is the object on the ground?",
                max_new_tokens=18,
            )

            # Stage 2: Waste-sorting reasoning with Gemma-2-2B-IT using ONLY PaliGemma's output
            visual_obs = f"object='{obj_name}', material_and_color='{obj_material}'"
            sort_prompt = (
                f"A park robot camera sees an item on the ground: {visual_obs}.\n"
                "Classify this item into EXACTLY ONE category:\n"
                "- HAZARDOUS: electronics, computer mouse, cables, batteries, medicine/chemical bottles\n"
                "- RECYCLABLE: cardboard box, package, glass bottle, glass jar, metal tin/can, plastic bottle\n"
                "- NON_RECYCLABLE: disposable cup, bowl, candy wrapper, snack bag, crumpled paper, food waste\n"
                "- ROCK_OBSTACLE: natural rock, stone, boulder\n"
                "Reply with ONLY the single category label."
            )
            gemma_reply = self._run_gemma(sort_prompt, max_new_tokens=12)

        upper = gemma_reply.upper()
        det_cat = None
        for label in ("ROCK_OBSTACLE", "NON_RECYCLABLE", "HAZARDOUS", "RECYCLABLE"):
            if label in upper:
                det_cat = label
                break

        if det_cat is None:
            low = f"{obj_name} {obj_material}".lower()
            if any(k in low for k in ("rock", "stone", "boulder")):
                det_cat = "ROCK_OBSTACLE"
            elif any(k in low for k in ("mouse", "battery", "electronic", "medicine", "purple", "cable")):
                det_cat = "HAZARDOUS"
            elif any(k in low for k in ("box", "cardboard", "bottle", "jar", "can", "tin", "metal", "glass")):
                det_cat = "RECYCLABLE"
            else:
                det_cat = "NON_RECYCLABLE"
            confidence = 0.88
        else:
            confidence = 0.96

        is_rock = det_cat == "ROCK_OBSTACLE"
        return {
            "detected_category": det_cat,
            "visual_caption": f"{obj_name} ({obj_material})".strip(),
            "raw_response": f"gemma={gemma_reply} | paligemma={visual_obs}",
            "should_pick_up": not is_rock,
            "confidence": confidence,
            "source": f"modal:{VISION_MODEL_ID}+gemma2",
        }

    @modal.method()
    def compute_zone_weights(self, zone_summary: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Prompts Gemma-2-2B-IT for intuitive 1-10 zone priority scores (10 = clean urgently,
        1 = low priority) AND backup dispatch recommendations when a robot is struggling
        or a gang creates a litter hotspot. Converts priorities cleanly into Hungarian
        cost multipliers (0.45x for urgent backup zones up to 1.45x for empty zones).
        """
        zone_names = list(zone_summary.keys())
        sentences = []
        any_struggling = False
        for z_name, stats in zone_summary.items():
            p_cnt = int(stats.get("pedestrians", 0))
            g_cnt = int(stats.get("gang_members", 0))
            t_cnt = int(stats.get("trash_items", 0))
            s_cnt = int(stats.get("struggling_robots", 0))
            if s_cnt > 0:
                any_struggling = True
            extra = ""
            if g_cnt > 0:
                extra += f", {g_cnt} gang members dropping litter"
            if s_cnt > 0:
                extra += f", {s_cnt} STRUGGLING robot needing backup"
            sentences.append(f"{z_name}: {t_cnt} litter items, {p_cnt} pedestrians{extra}")
        summary_text = "; ".join(sentences)

        prompt = (
            f"Current park zone status: {summary_text}.\n"
            "You are the fleet strategist for autonomous park litter-collection robots. "
            "If a robot is STRUGGLING or a gang is dropping lots of litter in a zone, "
            "give that zone priority 10 and request backup robots.\n"
            "Output ONLY a valid JSON object with:\n"
            f"- \"priorities\": object mapping each zone ({', '.join(zone_names)}) to an integer 1..10\n"
            "- \"backup_zone\": zone name needing urgent reinforcement (or null if none)\n"
            "- \"extra_robots\": integer 0..3 of extra robots to send from the cafe rest bay\n"
            "- \"reason\": brief 6-word explanation"
        )

        with self._gpu_lock:
            decoded = self._run_gemma(prompt, max_new_tokens=160)

        validated: Dict[str, float] = {}
        backup_call: Dict[str, Any] = {"needed": False, "target_zone": None, "extra_robots": 0, "reason": ""}
        parsed_ok = False
        json_match = re.search(r"\{.*\}", decoded, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                raw_prios = parsed.get("priorities", parsed.get("zone_weights", parsed))
                if isinstance(raw_prios, dict):
                    for z in zone_names:
                        prio = max(1.0, min(10.0, float(raw_prios.get(z, 5.0))))
                        weight = 1.55 - 0.105 * prio
                        validated[z] = round(max(0.45, min(2.50, weight)), 2)
                    parsed_ok = True
                bz = parsed.get("backup_zone")
                er = int(parsed.get("extra_robots", 0) or 0)
                if isinstance(bz, str) and bz in zone_names and er > 0:
                    backup_call = {
                        "needed": True,
                        "target_zone": bz,
                        "extra_robots": max(1, min(3, er)),
                        "reason": str(parsed.get("reason", "Gemma-2 hotspot reinforcement"))[:90],
                    }
            except Exception:
                parsed_ok = False

        if not parsed_ok:
            for z, stats in zone_summary.items():
                p_cnt = int(stats.get("pedestrians", 0))
                g_cnt = int(stats.get("gang_members", 0))
                t_cnt = int(stats.get("trash_items", 0))
                s_cnt = int(stats.get("struggling_robots", 0))
                mod = 1.0 + (p_cnt * 0.08) - min(0.50, t_cnt * 0.07) - (0.20 if s_cnt > 0 else 0.0) - (0.10 if g_cnt > 0 else 0.0)
                validated[z] = round(max(0.45, min(2.50, mod)), 2)

        if any_struggling and not backup_call["needed"]:
            worst_z = max(
                zone_names,
                key=lambda z: (
                    int(zone_summary[z].get("struggling_robots", 0)) * 10
                    + int(zone_summary[z].get("trash_items", 0))
                    + int(zone_summary[z].get("gang_members", 0)) * 2
                ),
            )
            backup_call = {
                "needed": True,
                "target_zone": worst_z,
                "extra_robots": 2,
                "reason": f"Reinforcing struggling robot in {worst_z}",
            }

        return {
            "zone_weights": validated,
            "backup_call": backup_call,
            "raw_response": decoded,
            "parsed_json": parsed_ok,
            "source": f"modal:{STRATEGY_MODEL_ID}" if parsed_ok else f"modal-fallback:{STRATEGY_MODEL_ID}",
        }


@app.local_entrypoint()
def smoke_test() -> None:
    """Warms the *deployed* app container (stays warm 5 min for main.py) & verifies both endpoints."""
    cls_ref = modal.Cls.from_name(APP_NAME, "SpotFleetInference")
    svc = cls_ref()
    print("Warming up deployed GPU container...", svc.warmup.remote())
    crops = sorted(Path("debug_crops").glob("*.png"))
    for sample in crops[:4]:
        print(f"PaliGemma+Gemma2 on {sample.name}:")
        print(" ", svc.classify_image.remote(sample.read_bytes()))
    print("Testing Gemma-2 zone weights:")
    print(
        " ",
        svc.compute_zone_weights.remote(
            {
                "ZONE_CENTER": {"pedestrians": 0, "trash_items": 5},
                "ZONE_NW": {"pedestrians": 0, "trash_items": 2},
                "ZONE_NE": {"pedestrians": 0, "trash_items": 15},
                "ZONE_SW": {"pedestrians": 0, "trash_items": 7},
                "ZONE_SE": {"pedestrians": 0, "trash_items": 11},
            }
        ),
    )
