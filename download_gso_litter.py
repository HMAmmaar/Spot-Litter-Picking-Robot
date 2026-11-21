#!/usr/bin/env python3
"""
download_gso_litter.py — Download photorealistic 3D-scanned park litter meshes
from Google Scanned Objects (Gazebo Fuel) and extract MuJoCo-ready .obj + .png
assets into assets/litter/.
"""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

OUT_DIR = Path("assets/litter")

# Selected Google Scanned Objects across HAZARDOUS, RECYCLABLE, and NON_RECYCLABLE
GSO_MODELS: List[Dict[str, str]] = [
    # HAZARDOUS (chemical/medicine bottle + discarded e-waste electronic)
    {
        "gso_name": "Phillips_Milk_of_Magnesia_Saline_Laxative_Liquid_Original",
        "stem": "gso_medicine_bottle",
        "category": "HAZARDOUS",
    },
    {
        "gso_name": "Razer_Abyssus_Ambidextrous_Gaming_Mouse",
        "stem": "gso_ewaste_mouse",
        "category": "HAZARDOUS",
    },
    # RECYCLABLE (glass bottle, metal coffee tin, glass coffee jar, cardboard box)
    {
        "gso_name": "Weston_No_33_Signature_Sausage_Tonic_12_fl_oz",
        "stem": "gso_glass_bottle",
        "category": "RECYCLABLE",
    },
    {
        "gso_name": "Don_Franciscos_Gourmet_Coffee_Medium_Decaf_100_Colombian_12_oz_340_g",
        "stem": "gso_metal_coffee_can",
        "category": "RECYCLABLE",
    },
    {
        "gso_name": "Nescafe_Tasters_Choice_Instant_Coffee_Decaf_House_Blend_Light_7_oz",
        "stem": "gso_glass_coffee_jar",
        "category": "RECYCLABLE",
    },
    {
        "gso_name": "Google_Cardboard_Original_package",
        "stem": "gso_cardboard_box",
        "category": "RECYCLABLE",
    },
    # NON_RECYCLABLE (disposable cup + candy wrapper)
    {
        "gso_name": "Ecoforms_Cup_B4_SAN",
        "stem": "gso_disposable_cup",
        "category": "NON_RECYCLABLE",
    },
    {
        "gso_name": "Nestle_Candy_19_oz_Butterfinger_Singles_116567",
        "stem": "gso_candy_wrapper",
        "category": "NON_RECYCLABLE",
    },
]


def download_zip_bytes(gso_name: str) -> bytes:
    enc = urllib.parse.quote(gso_name, safe="")
    candidate_urls = [
        f"https://fuel.gazebosim.org/1.0/GoogleResearch/models/{enc}/tip/{enc}.zip",
        f"https://fuel.gazebosim.org/1.0/GoogleResearch/models/{enc}/1/{enc}.zip",
        f"https://fuel.gazebosim.org/1.0/GoogleResearch/models/{enc}/tip/zip",
    ]
    last_err = None
    for url in candidate_urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/zip, */*"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                if data[:2] == b"PK":
                    return data
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {gso_name}: {last_err}")


def extract_model(zip_bytes: bytes, stem: str, out_dir: Path) -> Tuple[Path, Path]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        obj_member = next((n for n in names if n.lower().endswith("model.obj")), None)
        if obj_member is None:
            obj_member = next((n for n in names if n.lower().endswith(".obj")), None)
        tex_member = next((n for n in names if n.lower().endswith("texture.png")), None)
        if tex_member is None:
            tex_member = next((n for n in names if n.lower().endswith(".png") and "thumbnail" not in n.lower()), None)
        if not obj_member or not tex_member:
            raise RuntimeError(f"Missing .obj or .png in archive for {stem}: {names}")

        obj_path = out_dir / f"{stem}.obj"
        tex_path = out_dir / f"{stem}_tex.png"
        obj_path.write_bytes(zf.read(obj_member))
        tex_path.write_bytes(zf.read(tex_member))
        return obj_path, tex_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for entry in GSO_MODELS:
        gso_name = entry["gso_name"]
        stem = entry["stem"]
        print(f"Downloading {gso_name} -> {stem} ...", flush=True)
        zbytes = download_zip_bytes(gso_name)
        obj_p, tex_p = extract_model(zbytes, stem, OUT_DIR)
        print(f"  OK: {obj_p.name} ({obj_p.stat().st_size // 1024} KB), {tex_p.name} ({tex_p.stat().st_size // 1024} KB)")
        manifest.append(
            {
                "stem": stem,
                "gso_name": gso_name,
                "category": entry["category"],
                "obj": obj_p.as_posix(),
                "tex": tex_p.as_posix(),
            }
        )
    (OUT_DIR / "gso_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nDownloaded {len(manifest)} Google Scanned Objects into {OUT_DIR}")


if __name__ == "__main__":
    main()
