"""Local HTTP server for the Pet Urn Blank Generator (Python standard library only).

Run:   python server.py      then open http://localhost:8001
"""
from __future__ import annotations

import importlib
import json
import re
import threading
import types
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import adaptive_filler
import cavity_vault
import generator
import hollowing

HOST, PORT = "127.0.0.1", 8001
INDEX = Path(__file__).with_name("index.html")
GEN_FILE = Path(__file__).with_name("generator.py")
HOL_FILE = Path(__file__).with_name("hollowing.py")
ADP_FILE = Path(__file__).with_name("adaptive_filler.py")
CAV_FILE = Path(__file__).with_name("cavity_vault.py")
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
_gen_mtime = GEN_FILE.stat().st_mtime
_hol_mtime = HOL_FILE.stat().st_mtime
_adp_mtime = ADP_FILE.stat().st_mtime if ADP_FILE.exists() else 0.0
_cav_mtime = CAV_FILE.stat().st_mtime if CAV_FILE.exists() else 0.0
_RELOAD_LOCK = threading.Lock()


def _current_generator() -> types.ModuleType:
    """Hot-reload `adaptive_filler.py`, `cavity_vault.py`, `hollowing.py`, and `generator.py`, preserving `_ENGINE`."""
    global _gen_mtime, _hol_mtime, _adp_mtime, _cav_mtime
    with _RELOAD_LOCK:
        g_mtime = GEN_FILE.stat().st_mtime
        h_mtime = HOL_FILE.stat().st_mtime
        a_mtime = ADP_FILE.stat().st_mtime if ADP_FILE.exists() else 0.0
        c_mtime = CAV_FILE.stat().st_mtime if CAV_FILE.exists() else 0.0
        if g_mtime != _gen_mtime or h_mtime != _hol_mtime or a_mtime != _adp_mtime or c_mtime != _cav_mtime:
            cached_engine = generator._ENGINE
            importlib.reload(adaptive_filler)
            if CAV_FILE.exists():
                importlib.reload(cavity_vault)
            importlib.reload(hollowing)
            importlib.reload(generator)
            if cached_engine is not None:
                cached_engine.__class__ = generator.BlankEngine
                if hasattr(cached_engine, "_ensure_state"):
                    cached_engine._ensure_state()
            generator._ENGINE = cached_engine
            _gen_mtime = g_mtime
            _hol_mtime = h_mtime
            _adp_mtime = a_mtime
            _cav_mtime = c_mtime
            print("[server] reloaded adaptive_filler.py + cavity_vault.py + hollowing.py + generator.py")
        return generator


def _resolve_allowed_catalog_path(gen: types.ModuleType, raw_path: Any) -> Path | None:
    if not raw_path:
        return None
    if not isinstance(raw_path, str) or "\x00" in raw_path:
        raise gen.GeneratorError("Invalid catalog path.")
    try:
        p = Path(raw_path).resolve()
    except (OSError, ValueError) as exc:
        raise gen.GeneratorError("Invalid catalog path.") from exc
    allowed_roots = [
        (gen.WORKSPACE_DIR / "models").resolve(),
        *(r.resolve() for r in getattr(gen, "CATALOG_ROOTS", (gen.CATALOG_ROOT,))),
    ]
    if not any(root == p or root in p.parents for root in allowed_roots):
        raise gen.GeneratorError("Catalog path is outside allowed model directories.")
    if p.suffix.lower() != ".stl" or not p.is_file():
        raise gen.GeneratorError(f"Catalog STL not found: {p.name}")
    return p


def _extract_params(gen: types.ModuleType, payload: dict[str, Any]) -> dict[str, Any]:
    eng = gen.get_engine()
    source = payload.get("source", "uploaded")
    catalog_path = payload.get("catalogPath")
    resolved_cat = _resolve_allowed_catalog_path(gen, catalog_path) if source == "catalog" else None
    default_breed, sculp_rec = eng.get_sculpture(
        source, str(resolved_cat) if resolved_cat else None
    )

    breed_name = str(payload.get("breedName") or default_breed or "Custom_Urn")
    target_weight = payload.get("targetWeightKg")
    if target_weight is not None:
        target_weight = float(target_weight)
        if target_weight <= 0:
            target_weight = None

    return {
        "sculpture_records": sculp_rec,
        "breed_name": breed_name,
        "target_width_mm": float(payload.get("targetWidthMm", gen.DEFAULT_TARGET_WIDTH_MM)),
        "footprint_mode": str(payload.get("footprintMode", gen.DEFAULT_FOOTPRINT_MODE)),
        "yaw_deg": float(payload.get("yawDeg", 0.0)),
        "offset_x_mm": float(payload.get("offsetXMm", 0.0)),
        "offset_y_mm": float(payload.get("offsetYMm", 0.0)),
        "z_sink_mm": float(payload.get("zSinkMm", gen.DEFAULT_Z_SINK_MM)),
        "wall_thickness_mm": float(payload.get("wallThicknessMm", gen.DEFAULT_WALL_THICKNESS_MM)),
        "include_filler": bool(payload.get("includeFiller", True)),
        "filler_mode": str(payload.get("fillerMode", gen.DEFAULT_FILLER_MODE)),
        "filler_bottom_diam_mm": float(payload.get("fillerBottomDiamMm", gen.DEFAULT_FILLER_BOT_DIAM_MM)),
        "filler_top_diam_mm": float(payload.get("fillerTopDiamMm", gen.DEFAULT_FILLER_TOP_DIAM_MM)),
        "filler_height_mm": float(payload.get("fillerHeightMm", gen.DEFAULT_FILLER_HEIGHT_MM)),
        "throat_diam_mm": float(payload.get("throatDiamMm", gen.DEFAULT_THROAT_DIAM_MM)),
        "skip_hollowing": bool(payload.get("skipHollowing", False)),
        "blank_scale": float(payload.get("blankScale", 1.0)),
        "target_weight_kg": target_weight,
        "lid_clearance_mm": float(payload.get("lidClearanceMm", 0.0)),
        "voxel_pitch_mm": float(payload.get("voxelPitchMm", gen.DEFAULT_VOXEL_PITCH_MM)),
    }


def _metadata_headers(res: dict[str, Any]) -> dict[str, str]:
    m = res["metadata"]
    dims = m["dimensions_mm"]
    ldims = m["lid_dimensions_mm"]
    return {
        "Content-Disposition": "attachment; filename*=UTF-8''" + urllib.parse.quote(res["filename"]),
        "X-Breed-Name": urllib.parse.quote(res["breed_name"]),
        "X-Capacity-Ml": str(m["capacity_ml"]),
        "X-Capacity-Oz": str(m["capacity_oz"]),
        "X-Recommended-Weight-Kg": str(m["recommended_weight_kg"]),
        "X-Recommended-Weight-Lbs": str(m["recommended_weight_lbs"]),
        "X-Solid-Volume-Ml": str(m["solid_volume_ml"]),
        "X-Wall-Volume-Ml": str(m["wall_volume_ml"]),
        "X-Face-Azimuth-Deg": str(m["face_azimuth_deg"]),
        "X-Scale": str(m["blank_scale"]),
        "X-Dimensions": f"{dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f}",
        "X-Lid-Dimensions": f"{ldims[0]:.1f}x{ldims[1]:.1f}x{ldims[2]:.1f}",
        "X-Lid-Diameter-Mm": f"{max(ldims[0], ldims[1]):.2f}",
        "X-Body-Tris": str(m["body_tris"]),
        "X-Base-Tris": str(m["base_tris"]),
        "X-Isolated-Removed": str(m["isolated_pockets_removed"]),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: dict[str, Any]) -> None:
        self._send(code, json.dumps(data).encode("utf-8"), "application/json")

    def _error(self, code: int, msg: str) -> None:
        self._json(code, {"error": msg})

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        gen = _current_generator()
        if parsed.path in ("/", "/index.html"):
            if not INDEX.exists():
                return self._error(404, "index.html not built yet")
            return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")

        if parsed.path == "/api/status":
            eng = gen._ENGINE
            ready = eng is not None
            return self._json(200, {
                "ready": ready,
                "hasRealBase": bool(ready and eng.has_real_base),
                "hasRealLid": bool(ready and eng.has_real_lid),
                "baseTris": len(eng.base_records) if ready else 0,
                "lidTris": len(eng.lid_records) if ready else 0,
                "uploadedSculpture": eng.uploaded_sculpture[0] if (ready and eng.uploaded_sculpture) else None,
                "uploadedBase": eng.uploaded_base[0] if (ready and eng.uploaded_base) else None,
                "uploadedLid": eng.uploaded_lid[0] if (ready and eng.uploaded_lid) else None,
                "customizerDir": str(gen.PET_URN_CUSTOMIZER_DIR),
                "engraverDir": str(gen.PET_URN_CUSTOMIZER_DIR),
                "bambu3mfDir": str(gen.BAMBU_3MF_GEN_DIR),
                "defaults": {
                    "targetWidthMm": gen.DEFAULT_TARGET_WIDTH_MM,
                    "footprintMode": gen.DEFAULT_FOOTPRINT_MODE,
                    "zSinkMm": gen.DEFAULT_Z_SINK_MM,
                    "wallThicknessMm": gen.DEFAULT_WALL_THICKNESS_MM,
                    "fillerMode": gen.DEFAULT_FILLER_MODE,
                    "fillerBottomDiamMm": gen.DEFAULT_FILLER_BOT_DIAM_MM,
                    "fillerTopDiamMm": gen.DEFAULT_FILLER_TOP_DIAM_MM,
                    "fillerHeightMm": gen.DEFAULT_FILLER_HEIGHT_MM,
                    "throatDiamMm": gen.DEFAULT_THROAT_DIAM_MM,
                    "voxelPitchMm": gen.DEFAULT_VOXEL_PITCH_MM,
                },
            })

        if parsed.path == "/api/catalog":
            return self._json(200, {"items": gen.scan_catalog()})

        return self._error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        gen = _current_generator()

        if parsed.path == "/api/upload":
            return self._handle_upload(gen, parsed)

        if parsed.path not in (
            "/api/preview",
            "/api/generate",
            "/api/deploy-to-customizer",
            "/api/deploy-to-engraver",
            "/api/deploy-to-3mf-generator",
        ):
            rem = int(self.headers.get("Content-Length", 0) or 0)
            if 0 < rem <= 65536:
                self.rfile.read(rem)
            return self._error(404, "Not found")

        try:
            length = int(self.headers.get("Content-Length", 0))
            if length < 0 or length > 2 * 1024 * 1024:
                return self._error(400, "Invalid JSON request body size.")
            payload = json.loads(self.rfile.read(length) or b"{}")
            params = _extract_params(gen, payload)

            if parsed.path == "/api/preview":
                res = gen.generate_blank(**params, export_mode="blank", preview=True)
                return self._send(200, res["stl_bytes"], "model/stl", _metadata_headers(res))

            if parsed.path == "/api/generate":
                export_mode = str(payload.get("exportMode", "blank"))
                res = gen.generate_blank(**params, export_mode=export_mode, preview=False)
                return self._send(200, res["stl_bytes"], "model/stl", _metadata_headers(res))

            if parsed.path in ("/api/deploy-to-customizer", "/api/deploy-to-engraver"):
                res = gen.generate_blank(**params, export_mode="blank", preview=False)
                lid_params = {
                    **params,
                    "skip_hollowing": True,
                    "blank_scale": float(res["metadata"]["blank_scale"]),
                    "target_weight_kg": None,
                }
                res_lid = gen.generate_blank(**lid_params, export_mode="lid", preview=False)
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(res["filename"]).name)
                safe_lid = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(res_lid["filename"]).name)
                customizer_root = gen.PET_URN_CUSTOMIZER_DIR.resolve()
                if not customizer_root.exists():
                    return self._error(404, f"Pet Urn Customizer workspace not found at {customizer_root}")
                dest = (customizer_root / safe_name).resolve()
                dest_lid = (customizer_root / safe_lid).resolve()
                if dest.parent != customizer_root or dest_lid.parent != customizer_root:
                    return self._error(400, "Invalid destination path.")
                tmp_blank = dest.with_suffix(".stl.tmp")
                tmp_lid = dest_lid.with_suffix(".stl.tmp")
                try:
                    tmp_lid.write_bytes(res_lid["stl_bytes"])
                    tmp_blank.write_bytes(res["stl_bytes"])
                    # Publish Lid first so Customizer hot-scan sees the matching Lid the instant Blank lands
                    tmp_lid.replace(dest_lid)
                    tmp_blank.replace(dest)
                finally:
                    tmp_lid.unlink(missing_ok=True)
                    tmp_blank.unlink(missing_ok=True)
                raw_slug = re.sub(r"[^a-z0-9]+", "_", res["breed_name"].lower()).strip("_") or "custom_urn"
                breed_id = "cat" if raw_slug in ("domestic_shorthair", "domestic_shorthair_cat") else raw_slug
                return self._json(200, {
                    "savedPath": str(dest),
                    "savedLidPath": str(dest_lid),
                    "filename": safe_name,
                    "lidFilename": safe_lid,
                    "breedId": breed_id,
                    "customizerUrl": f"http://localhost:8000/?model={urllib.parse.quote(breed_id)}",
                    "sizeMb": round((len(res["stl_bytes"]) + len(res_lid["stl_bytes"])) / 1e6, 2),
                    "metadata": res["metadata"],
                })

            # /api/deploy-to-3mf-generator
            res_blank = gen.generate_blank(**params, export_mode="blank", preview=False)
            lid_params = {
                **params,
                "skip_hollowing": True,
                "blank_scale": float(res_blank["metadata"]["blank_scale"]),
                "target_weight_kg": None,
            }
            res_lid = gen.generate_blank(**lid_params, export_mode="lid", preview=False)
            safe_blank = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(res_blank["filename"]).name)
            safe_lid = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(res_lid["filename"]).name)
            bambu_root = gen.BAMBU_3MF_GEN_DIR.resolve()
            if not bambu_root.exists():
                return self._error(404, f"bambu-3mf-generator workspace not found at {bambu_root}")
            models_dir = (bambu_root / "models").resolve()
            models_dir.mkdir(parents=True, exist_ok=True)
            dest_blank = (models_dir / safe_blank).resolve()
            dest_lid = (models_dir / safe_lid).resolve()
            if dest_blank.parent != models_dir or dest_lid.parent != models_dir:
                return self._error(400, "Invalid destination path.")
            dest_blank.write_bytes(res_blank["stl_bytes"])
            dest_lid.write_bytes(res_lid["stl_bytes"])
            breed_slug = re.sub(r"[^a-z0-9]+", "_", res_blank["breed_name"].lower()).strip("_") or "custom_urn"
            return self._json(200, {
                "savedBlankPath": str(dest_blank),
                "savedLidPath": str(dest_lid),
                "blankFilename": safe_blank,
                "lidFilename": safe_lid,
                "breedId": breed_slug,
                "sizeMb": round((len(res_blank["stl_bytes"]) + len(res_lid["stl_bytes"])) / 1e6, 2),
                "bambu3mfUrl": f"http://localhost:8002/?breed={urllib.parse.quote(breed_slug)}",
                "metadata": res_blank["metadata"],
            })
        except gen.GeneratorError as exc:
            return self._error(400, str(exc))
        except Exception as exc:
            print("[error]", repr(exc))
            return self._error(500, f"Generation failed: {exc}")

    def _handle_upload(self, gen, parsed) -> None:
        try:
            qs = urllib.parse.parse_qs(parsed.query)
            role = (qs.get("role") or ["sculpture"])[0]
            if role not in ("sculpture", "base", "lid"):
                return self._error(400, "Upload role must be sculpture, base, or lid.")

            length = int(self.headers.get("Content-Length", 0))
            if length <= 84 or length > MAX_UPLOAD_BYTES:
                return self._error(400, "STL file size out of allowed bounds.")

            raw_name = urllib.parse.unquote(self.headers.get("X-Filename", f"{role}.stl"))
            clean_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(raw_name).name) or f"{role}.stl"
            data = self.rfile.read(length)
            rec = gen.load_stl_records(data)

            eng = gen.get_engine()
            eng.set_uploaded(role, clean_name, rec)

            v = rec["v"].reshape(-1, 3)
            span = (v.max(axis=0) - v.min(axis=0)).tolist()
            return self._json(200, {
                "role": role,
                "filename": clean_name,
                "breedName": Path(clean_name).stem.replace(" ", "_"),
                "tris": len(rec),
                "rawSpan": [round(float(x), 3) for x in span],
            })
        except gen.GeneratorError as exc:
            return self._error(400, str(exc))
        except Exception as exc:
            return self._error(400, f"Invalid STL upload: {exc}")

    def log_message(self, fmt: str, *args: Any) -> None:
        pass


if __name__ == "__main__":
    threading.Thread(target=generator.get_engine, daemon=True).start()
    print(f"Blank Generator running at http://localhost:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
