"""Core 3D Pet Urn Blank & Lid Generator Engine.

Automates the manual CAD pipeline (sculpture scaling, filler frustum bridging,
3D SDF bottom-through hollowing, base assembly, and matching screw-lid sizing)
and emits binary STLs compatible with `pet-urn-customizer` via the `BLANKv1` header.

All geometric units are millimetres (mm); volumes are in millilitres (mL = cm^3).
"""
from __future__ import annotations

import argparse
import io
import math
import re
import struct
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import manifold3d as m3d
import numpy as np
import trimesh

from adaptive_filler import (
    DEFAULT_BASE_TOP_Z_MM,
    compute_paw_symmetry_transform,
    min_enclosing_circle,
)
from cavity_vault import compute_net_base_headspace_ml
from hollowing import (
    HollowingError,
    STL_DTYPE,
    VALID_FILLER_MODES,
    _build_outer_manifold,
    extract_surface_nets,
    hollow_sculpture_with_filler,
    recompute_normals,
)

# ---------------------------------------------------------------- Constants & Paths
WORKSPACE_DIR = Path(__file__).resolve().parent
PET_URN_CUSTOMIZER_DIR = WORKSPACE_DIR.parent / "pet-urn-customizer"
BASE_ENGRAVER_DIR = PET_URN_CUSTOMIZER_DIR
BAMBU_3MF_GEN_DIR = WORKSPACE_DIR.parent / "bambu-3mf-generator"
CATALOG_ROOT = Path(r"C:\Users\Kasutaja\Downloads\PET URNS 1\CAT URNS")
DOG_CATALOG_ROOT = Path(r"C:\Users\Kasutaja\Downloads\PET URNS 1\DOG URNS")
CATALOG_ROOTS: tuple[Path, ...] = (CATALOG_ROOT, DOG_CATALOG_ROOT)

DEFAULT_BASE_CANDIDATES = (
    WORKSPACE_DIR / "assets" / "Base with Screw2.stl",
    PET_URN_CUSTOMIZER_DIR / "Base with Screw2.stl",
    CATALOG_ROOT / "Base with Screw2.stl",
)
DEFAULT_LID_CANDIDATES = (
    WORKSPACE_DIR / "assets" / "Bolt Flat (fixed).stl",
    CATALOG_ROOT / "Bolt Flat (fixed).stl",
)

DEFAULT_TARGET_WIDTH_MM = 100.0
DEFAULT_FOOTPRINT_MODE = "paw_mec"
VALID_FOOTPRINT_MODES = ("paw_mec", "full_bbox")
DEFAULT_Z_SINK_MM = 10.104
DEFAULT_SEAL_TOP_MM = round(DEFAULT_BASE_TOP_Z_MM - DEFAULT_Z_SINK_MM, 4)
DEFAULT_WALL_THICKNESS_MM = 2.0
DEFAULT_FILLER_MODE = "adaptive"
DEFAULT_FILLER_BOT_DIAM_MM = 60.0
DEFAULT_FILLER_TOP_DIAM_MM = 34.12
DEFAULT_FILLER_HEIGHT_MM = 50.0
DEFAULT_THROAT_DIAM_MM = 60.6
DEFAULT_VOXEL_PITCH_MM = 0.65
DEFAULT_PREVIEW_PITCH_MM = 0.90
BUILD_CENTER_XY = 128.0
ML_PER_KG = 44.0
ML_PER_FL_OZ = 29.5735

TAG_OUTER = 1
TAG_CAVITY = 2
TAG_BASE = 3
TAG_LID = 4


GeneratorError = HollowingError


def _first_existing(paths: tuple[Path, ...]) -> Path | None:
    for p in paths:
        try:
            if p.exists() and p.is_file():
                return p
        except OSError:
            continue
    return None


# ---------------------------------------------------------------- STL I/O & Headers
def load_stl_records(source: Path | str | bytes) -> np.ndarray:
    """Load binary or ASCII STL data into `STL_DTYPE` records with clean unit normals."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise GeneratorError(f"STL file not found: {path}")
        file_size = path.stat().st_size
        if file_size < 84:
            raise GeneratorError("Invalid STL data: file is smaller than 84 bytes.")
        with open(path, "rb") as f:
            head = f.read(84)
            n_tris = struct.unpack("<I", head[80:84])[0]
            expected_len = 84 + n_tris * 50
            is_ascii = head[:5].lower() == b"solid" and file_size != expected_len
            if not is_ascii and n_tris > 0 and file_size >= expected_len:
                rec = np.fromfile(f, dtype=STL_DTYPE, count=n_tris)
                n_sq = (rec["n"][: min(len(rec), 64)] ** 2).sum(axis=1)
                if np.all((n_sq > 0.9) & (n_sq < 1.1)):
                    return rec
                return recompute_normals(rec)
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
    else:
        raise GeneratorError("Unsupported STL input type.")

    if len(raw_bytes) < 84:
        raise GeneratorError("Invalid STL data: file is smaller than 84 bytes.")

    n_tris = struct.unpack("<I", raw_bytes[80:84])[0]
    expected_len = 84 + n_tris * 50
    is_ascii = raw_bytes[:5].lower() == b"solid" and len(raw_bytes) != expected_len

    if not is_ascii and n_tris > 0 and len(raw_bytes) >= expected_len:
        rec = np.frombuffer(raw_bytes, dtype=STL_DTYPE, count=n_tris, offset=84).copy()
        n_sq = (rec["n"][: min(len(rec), 64)] ** 2).sum(axis=1)
        if np.all((n_sq > 0.9) & (n_sq < 1.1)):
            return rec
        return recompute_normals(rec)

    try:
        loaded = trimesh.load(io.BytesIO(raw_bytes), file_type="stl", process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
        verts = np.asarray(loaded.vertices, dtype=np.float32)
        faces = np.asarray(loaded.faces, dtype=np.int64)
        if len(faces) == 0:
            raise GeneratorError("STL contains zero triangles.")
        rec = np.zeros(len(faces), dtype=STL_DTYPE)
        rec["v"] = verts[faces]
        return recompute_normals(rec)
    except Exception as exc:
        raise GeneratorError(f"Failed to parse STL mesh: {exc}") from exc


def records_to_stl_bytes(records: np.ndarray, header_text: str | bytes = "Blank Generator STL") -> bytes:
    """Serialize `STL_DTYPE` records to a standard binary STL byte buffer."""
    hdr = (
        header_text.encode("ascii", "replace")[:80].ljust(80, b" ")
        if isinstance(header_text, str)
        else header_text[:80].ljust(80, b" ")
    )
    buf = io.BytesIO()
    buf.write(hdr)
    buf.write(struct.pack("<I", len(records)))
    buf.write(np.ascontiguousarray(records, dtype=STL_DTYPE).tobytes())
    return buf.getvalue()


def format_blank_header(capacity_ml: float, face_deg: float, body_tris: int, base_tris: int) -> bytes:
    """Format the 80-byte `BLANKv1` header contract consumed by `pet-urn-customizer`."""
    text = f"BLANKv1|cap_ml={capacity_ml:.1f}|face_deg={face_deg:.1f}|body_tris={body_tris}|base_tris={base_tris}"
    return text.encode("ascii", "replace")[:80].ljust(80, b" ")


def parse_blank_header(header_bytes: bytes) -> dict[str, Any]:
    """Parse a `BLANKv1` 80-byte STL header into structured metadata."""
    text = header_bytes.decode("ascii", "replace").strip("\x00 ").strip()
    if not text.startswith("BLANKv1|"):
        return {"format": "unknown", "raw": text}
    out: dict[str, Any] = {"format": "BLANKv1"}
    for part in text.split("|")[1:]:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k in ("cap_ml", "face_deg"):
            out[k] = float(v)
        elif k in ("body_tris", "base_tris"):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def _manifold_to_records(man: m3d.Manifold, attr: int = 0) -> np.ndarray:
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    if len(faces) == 0:
        return np.zeros(0, dtype=STL_DTYPE)
    rec = np.zeros(len(faces), dtype=STL_DTYPE)
    rec["v"] = verts[faces]
    if attr:
        rec["a"] = attr
    return recompute_normals(rec)


# ---------------------------------------------------------------- Fallback Mechanical Components
def build_fallback_base_manifold() -> m3d.Manifold:
    """Build a watertight ring proxy matching the upgraded beveled `Base with Screw2.stl` dimensions."""
    profile = np.array([
        [29.78, -5.797501],
        [49.68, -5.797501],
        [49.68, 4.705008],
        [48.383, 6.005008],
        [29.92, 6.005008],
        [29.78, 5.8625],
    ])
    return m3d.Manifold.revolve(m3d.CrossSection([profile], m3d.FillRule.NonZero), 96)


def build_fallback_lid_manifold() -> m3d.Manifold:
    """Build a watertight plug proxy matching `Bolt Flat (fixed).stl` centered at (128, 128)."""
    disc = m3d.Manifold.cylinder(height=8.78, radius_low=32.306, radius_high=32.306, circular_segments=64)
    return disc.translate([BUILD_CENTER_XY, BUILD_CENTER_XY, 0.0])


# ---------------------------------------------------------------- Normalization & Face Alignment
def normalize_sculpture(
    records: np.ndarray,
    target_width_mm: float = DEFAULT_TARGET_WIDTH_MM,
    yaw_deg: float = 0.0,
    offset_x_mm: float = 0.0,
    offset_y_mm: float = 0.0,
    footprint_mode: str = DEFAULT_FOOTPRINT_MODE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ground Z_min at 0.0, align XY, and scale by paw enclosing circle (`paw_mec`) or full bbox (`full_bbox`)."""
    if len(records) == 0:
        raise GeneratorError("Sculpture mesh contains no triangles.")
    if not all(math.isfinite(x) for x in (target_width_mm, yaw_deg, offset_x_mm, offset_y_mm)):
        raise GeneratorError("Alignment and sizing parameters must be finite numbers.")
    if not (50.0 <= target_width_mm <= 250.0):
        raise GeneratorError("Target footprint width must be between 50 mm and 250 mm.")
    if abs(offset_x_mm) > 50.0 or abs(offset_y_mm) > 50.0:
        raise GeneratorError("XY offset must be within [-50, +50] mm.")
    if footprint_mode not in VALID_FOOTPRINT_MODES:
        raise GeneratorError(f"Footprint mode must be one of {VALID_FOOTPRINT_MODES}.")

    v = records["v"].astype(np.float64).copy()
    vmin, vmax = v.reshape(-1, 3).min(axis=0), v.reshape(-1, 3).max(axis=0)
    span = vmax - vmin
    max_xy = float(max(span[0], span[1]))
    if max_xy <= 1e-9:
        raise GeneratorError("Sculpture XY bounding span is degenerate.")

    v[:, :, 0] -= (vmin[0] + vmax[0]) * 0.5
    v[:, :, 1] -= (vmin[1] + vmax[1]) * 0.5
    v[:, :, 2] -= vmin[2]

    if abs(yaw_deg) > 1e-6:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        vx, vy = v[:, :, 0].copy(), v[:, :, 1].copy()
        v[:, :, 0] = c * vx - s * vy
        v[:, :, 1] = s * vx + c * vy

    v_flat = v.reshape(-1, 3)
    used_mec = False
    if footprint_mode == "paw_mec":
        sym = compute_paw_symmetry_transform(v_flat, target_width_mm)
        if sym is not None:
            cx_m, cy_m, scale = sym
            v[:, :, 0] = (v[:, :, 0] - cx_m) * scale + offset_x_mm
            v[:, :, 1] = (v[:, :, 1] - cy_m) * scale + offset_y_mm
            v[:, :, 2] = (v[:, :, 2] - float(v_flat[:, 2].min())) * scale
            used_mec = True

    if not used_mec:
        vmin2, vmax2 = v_flat.min(axis=0), v_flat.max(axis=0)
        span2_xy = float(max(vmax2[0] - vmin2[0], vmax2[1] - vmin2[1]))
        if span2_xy <= 1e-9:
            raise GeneratorError("Sculpture XY bounding span is degenerate.")
        scale = float(target_width_mm) / span2_xy
        v *= scale
        vf2 = v.reshape(-1, 3)
        vmin3, vmax3 = vf2.min(axis=0), vf2.max(axis=0)
        v[:, :, 0] -= (vmin3[0] + vmax3[0]) * 0.5 - offset_x_mm
        v[:, :, 1] -= (vmin3[1] + vmax3[1]) * 0.5 - offset_y_mm
        v[:, :, 2] -= vmin3[2]

    out = np.zeros(len(records), dtype=STL_DTYPE)
    out["v"] = v.astype(np.float32)
    out = recompute_normals(out)
    new_span = out["v"].reshape(-1, 3).max(axis=0) - out["v"].reshape(-1, 3).min(axis=0)
    return out, {
        "scale_applied": scale,
        "footprint_mode": footprint_mode,
        "raw_span": [float(x) for x in span],
        "scaled_span": [float(x) for x in new_span],
    }


def detect_face_azimuth_deg(records: np.ndarray) -> float:
    """Estimate facial symmetry azimuth (deg in XY, 0 = +X, 90 = +Y) from ear tips & muzzle."""
    v0 = records["v"][:, 0, :].astype(np.float64)
    if len(v0) < 10:
        return 0.0
    z = v0[:, 2]
    z_max, z_min = float(z.max()), float(z.min())
    height = z_max - z_min
    if height < 10.0:
        return 0.0

    top = v0[z > z_max - 0.09 * height]
    if len(top) < 4:
        return 0.0

    span_xy = top[:, :2].max(axis=0) - top[:, :2].min(axis=0)
    axis = 0 if span_xy[0] >= span_xy[1] else 1
    c = np.array([top[top[:, axis].argmin(), :2], top[top[:, axis].argmax(), :2]])
    lab = np.zeros(len(top), dtype=np.int64)
    for _ in range(25):
        lab = np.argmin(((top[:, None, :2] - c[None]) ** 2).sum(axis=-1), axis=1)
        if np.any(lab == 0) and np.any(lab == 1):
            c = np.array([top[lab == k, :2].mean(axis=0) for k in range(2)])

    if not (np.any(lab == 0) and np.any(lab == 1)):
        return 0.0

    tips = np.array([top[lab == k][top[lab == k, 2].argmax()] for k in range(2)])
    ear_vec = tips[1, :2] - tips[0, :2]
    norm = float(np.linalg.norm(ear_vec))
    if norm < 1e-4:
        return 0.0
    n = np.array([-ear_vec[1] / norm, ear_vec[0] / norm])

    band = v0[(z > z_min + 0.68 * height) & (z < z_min + 0.88 * height), :2]
    if len(band) > 0 and (band @ n).max() < (band @ (-n)).max():
        n = -n
    return float(np.degrees(np.arctan2(n[1], n[0])))


# ---------------------------------------------------------------- Decimation & Assembly Transforms
def decimate_records(records: np.ndarray, grid: float = 0.85) -> np.ndarray:
    """Fast vectorized vertex-clustering decimation for interactive browser previews."""
    if len(records) < 4000:
        return records.copy()
    v = records["v"]
    vmin = v.reshape(-1, 3).min(axis=0)
    q = np.round((v - vmin) / grid).astype(np.int64)
    flat_q = q.reshape(-1, 3)
    flat_v = v.reshape(-1, 3).astype(np.float64)
    span_q = flat_q.max(axis=0) + 2
    keys = (flat_q[:, 0] * span_q[1] + flat_q[:, 1]) * span_q[2] + flat_q[:, 2]
    _, inv = np.unique(keys, return_inverse=True)
    counts = np.bincount(inv)
    avg_v = np.column_stack([np.bincount(inv, flat_v[:, i]) / counts for i in range(3)]).astype(np.float32)

    tri_idx = inv.reshape(-1, 3)
    keep = (tri_idx[:, 0] != tri_idx[:, 1]) & (tri_idx[:, 1] != tri_idx[:, 2]) & (tri_idx[:, 2] != tri_idx[:, 0])
    tri_idx = tri_idx[keep]
    if len(tri_idx) == 0:
        return records.copy()
    f_s = np.sort(tri_idx, axis=1).astype(np.uint64)
    fh64 = (
        (f_s[:, 0] * np.uint64(0x9E3779B185EBCA87))
        ^ (f_s[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F))
        ^ (f_s[:, 2] * np.uint64(0x165667B19E3779F9))
    )
    _, u_idx = np.unique(fh64, return_index=True)
    tri_idx = tri_idx[np.sort(u_idx)]

    rec = np.zeros(len(tri_idx), dtype=STL_DTYPE)
    rec["v"] = avg_v[tri_idx]
    return recompute_normals(rec)


def _transform_base_to_blank_space(
    base_rec: np.ndarray,
    z_shift: float,
    xy_center: tuple[float, float] = (BUILD_CENTER_XY, BUILD_CENTER_XY),
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Map `Base with Screw2.stl` into Complete Blank space (rotated -90 deg in XY, grounded at Z>=0)."""
    out = base_rec.copy()
    s = np.float32(scale_factor)
    vx, vy, vz = out["v"][:, :, 0].copy(), out["v"][:, :, 1].copy(), out["v"][:, :, 2].copy()
    out["v"][:, :, 0] = s * vy + np.float32(xy_center[0])
    out["v"][:, :, 1] = -s * vx + np.float32(xy_center[1])
    out["v"][:, :, 2] = s * (vz + np.float32(z_shift))
    nx, ny = out["n"][:, 0].copy(), out["n"][:, 1].copy()
    out["n"][:, 0] = ny
    out["n"][:, 1] = -nx
    return out


def _place_body_in_blank_space(
    body_rec: np.ndarray,
    z_sink_mm: float = DEFAULT_Z_SINK_MM,
    xy_center: tuple[float, float] = (BUILD_CENTER_XY, BUILD_CENTER_XY),
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Shift hollowed body onto the base shelf (`z_sink_mm`) and scale around `(xy_center, 0)`."""
    out = body_rec.copy()
    s = np.float32(scale_factor)
    out["v"][:, :, 0] = s * out["v"][:, :, 0] + np.float32(xy_center[0])
    out["v"][:, :, 1] = s * out["v"][:, :, 1] + np.float32(xy_center[1])
    out["v"][:, :, 2] = s * (out["v"][:, :, 2] + np.float32(z_sink_mm))
    return out


def scale_lid_records(
    lid_records: np.ndarray,
    scale_factor: float = 1.0,
    clearance_mm: float = 0.0,
    target_xy: tuple[float, float] = (BUILD_CENTER_XY, BUILD_CENTER_XY),
) -> np.ndarray:
    """Uniformly scale `Bolt Flat (fixed).stl` in XY/Z with non-tearing radial clearance adjustment."""
    out = lid_records.copy()
    v = out["v"].astype(np.float64)
    v_flat = v.reshape(-1, 3)
    vmin, vmax = v_flat.min(axis=0), v_flat.max(axis=0)
    cx, cy = (vmin[0] + vmax[0]) * 0.5, (vmin[1] + vmax[1]) * 0.5
    nominal_r = max((vmax[0] - vmin[0]) * 0.5, (vmax[1] - vmin[1]) * 0.5, 1.0)
    scale_xy = max(0.1 * scale_factor, scale_factor + (clearance_mm / nominal_r))

    v[:, :, 0] = (v[:, :, 0] - cx) * scale_xy + target_xy[0]
    v[:, :, 1] = (v[:, :, 1] - cy) * scale_xy + target_xy[1]
    v[:, :, 2] = (v[:, :, 2] - vmin[2]) * scale_factor
    out["v"] = v.astype(np.float32)
    return recompute_normals(out)


def _plate_positions(scale_factor: float, preview: bool) -> tuple[tuple[float, float], tuple[float, float]]:
    if preview:
        return (25.0 * scale_factor, 0.0), (-65.0 * scale_factor, 0.0)
    if scale_factor <= 1.0:
        return (145.0, BUILD_CENTER_XY), (55.0, BUILD_CENTER_XY)
    urn_x = BUILD_CENTER_XY + 18.0 * scale_factor
    return (urn_x, BUILD_CENTER_XY), (urn_x - 90.0 * scale_factor, BUILD_CENTER_XY)


# ---------------------------------------------------------------- Engine Singleton & Catalog
class BlankEngine:
    """Holds reusable base & lid meshes in memory plus cached uploaded/catalog sculptures."""

    def __init__(self, load_real_assets: bool = True) -> None:
        self._lock = threading.Lock()
        self._hollow_lock = threading.Lock()
        self.base_path: Path | None = None
        self.lid_path: Path | None = None
        self.uploaded_sculpture: tuple[str, np.ndarray] | None = None
        self.uploaded_base: tuple[str, np.ndarray] | None = None
        self.uploaded_lid: tuple[str, np.ndarray] | None = None
        self._sculpture_cache: dict[str, np.ndarray] = {}
        self._outer_cache_key: tuple[Any, ...] | None = None
        self._outer_cache_val: dict[str, Any] | None = None
        self._hollow_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

        base_p = _first_existing(DEFAULT_BASE_CANDIDATES) if load_real_assets else None
        if base_p is not None:
            self.base_records = load_stl_records(base_p)
            self.base_path = base_p
            self.has_real_base = True
        else:
            self.base_records = _manifold_to_records(build_fallback_base_manifold())
            self.has_real_base = False

        bz = self.base_records["v"][:, :, 2]
        self.base_z_min, self.base_z_max = float(bz.min()), float(bz.max())
        self.base_z_shift = -self.base_z_min
        self.base_preview_records = self._build_base_preview_records()
        self.base_unit_placed = _transform_base_to_blank_space(
            self.base_records, self.base_z_shift, xy_center=(BUILD_CENTER_XY, BUILD_CENTER_XY), scale_factor=1.0
        )
        self.base_unit_placed["a"] = 0

        lid_p = _first_existing(DEFAULT_LID_CANDIDATES) if load_real_assets else None
        if lid_p is not None:
            self.lid_records = load_stl_records(lid_p)
            self.lid_path = lid_p
            self.has_real_lid = True
        else:
            self.lid_records = _manifold_to_records(build_fallback_lid_manifold())
            self.has_real_lid = False

    def _ensure_state(self) -> None:
        """Backfill any instance attributes missing after an in-place hot-reload of `generator.py`."""
        if not hasattr(self, "_lock") or self._lock is None:
            self._lock = threading.Lock()
        if not hasattr(self, "_hollow_lock") or self._hollow_lock is None:
            self._hollow_lock = threading.Lock()
        if not hasattr(self, "_sculpture_cache") or self._sculpture_cache is None:
            self._sculpture_cache = {}
        if not hasattr(self, "_outer_cache_key"):
            self._outer_cache_key = None
        if not hasattr(self, "_outer_cache_val"):
            self._outer_cache_val = None
        if not hasattr(self, "_hollow_cache") or self._hollow_cache is None:
            self._hollow_cache = {}
        if (not hasattr(self, "base_unit_placed") or self.base_unit_placed is None) and hasattr(self, "base_records"):
            placed = _transform_base_to_blank_space(
                self.base_records, self.base_z_shift, xy_center=(BUILD_CENTER_XY, BUILD_CENTER_XY), scale_factor=1.0
            )
            placed["a"] = 0
            self.base_unit_placed = placed

    def _build_base_preview_records(self) -> np.ndarray:
        v = self.base_records["v"].reshape(-1, 3)
        r = np.hypot(v[:, 0], v[:, 1])
        r_outer, r_inner = float(r.max()), float(r.min())
        profile = np.array([
            [r_inner, self.base_z_min],
            [r_outer, self.base_z_min],
            [r_outer, self.base_z_max - 1.3],
            [r_outer - 1.3, self.base_z_max],
            [r_inner, self.base_z_max],
        ])
        man = m3d.Manifold.revolve(m3d.CrossSection([profile], m3d.FillRule.NonZero), 96)
        return _manifold_to_records(man, attr=TAG_BASE)

    def set_uploaded(self, role: str, clean_name: str, rec: np.ndarray) -> None:
        self._ensure_state()
        with self._lock:
            if role == "sculpture":
                self.uploaded_sculpture = (clean_name, rec)
                self._outer_cache_key = None
                self._outer_cache_val = None
                self._hollow_cache.clear()
            elif role == "base":
                self.uploaded_base = (clean_name, rec)
                self.base_z_min = float(rec["v"][:, :, 2].min())
                self.base_z_max = float(rec["v"][:, :, 2].max())
                self.base_z_shift = -self.base_z_min
            elif role == "lid":
                self.uploaded_lid = (clean_name, rec)
            else:
                raise GeneratorError("Upload role must be sculpture, base, or lid.")

    def get_or_build_outer(
        self,
        sculpture_records: np.ndarray,
        target_width_mm: float,
        yaw_deg: float,
        offset_x_mm: float,
        offset_y_mm: float,
        include_filler: bool,
        filler_bottom_diam_mm: float,
        filler_top_diam_mm: float,
        filler_height_mm: float,
        need_manifold: bool = True,
        footprint_mode: str = DEFAULT_FOOTPRINT_MODE,
        filler_mode: str = DEFAULT_FILLER_MODE,
        seal_top_mm: float = DEFAULT_SEAL_TOP_MM,
        wall_thickness_mm: float = DEFAULT_WALL_THICKNESS_MM,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Return or compute cached `(normed, face_deg, precomputed_outer)` for the given sculpture & alignment."""
        self._ensure_state()
        n_rec = len(sculpture_records)
        if n_rec > 0:
            sample_idx = np.linspace(0, n_rec - 1, min(n_rec, 16), dtype=np.int64)
            v_sample = bytes(sculpture_records["v"][sample_idx].tobytes())
        else:
            v_sample = b""
        eff_seal = round(float(seal_top_mm), 4) if include_filler else 0.0
        eff_wall_collar = round(float(wall_thickness_mm), 4) if (include_filler and eff_seal > 0.05) else 0.0
        outer_key = (
            n_rec,
            v_sample,
            round(float(target_width_mm), 4),
            round(float(yaw_deg), 4),
            round(float(offset_x_mm), 4),
            round(float(offset_y_mm), 4),
            str(footprint_mode),
            bool(include_filler),
            str(filler_mode),
            eff_seal,
            eff_wall_collar,
            round(float(filler_bottom_diam_mm), 4) if filler_mode == "frustum" else 0.0,
            round(float(filler_top_diam_mm), 4) if filler_mode == "frustum" else 0.0,
            round(float(filler_height_mm), 4) if filler_mode == "frustum" else 0.0,
        )
        with self._lock:
            if self._outer_cache_key == outer_key and self._outer_cache_val is not None:
                cached = self._outer_cache_val
                if not need_manifold or cached.get("precomputed_outer") is not None:
                    return outer_key, cached

        normed, _ = normalize_sculpture(
            sculpture_records,
            target_width_mm=target_width_mm,
            yaw_deg=yaw_deg,
            offset_x_mm=offset_x_mm,
            offset_y_mm=offset_y_mm,
            footprint_mode=footprint_mode,
        )
        face_deg = detect_face_azimuth_deg(normed)
        precomputed_outer = None
        if need_manifold:
            r_bot, r_top = filler_bottom_diam_mm * 0.5, filler_top_diam_mm * 0.5
            man_outer = _build_outer_manifold(
                normed, include_filler, r_bot, r_top, filler_height_mm,
                filler_mode=filler_mode, seal_top_mm=eff_seal, wall_thickness_mm=wall_thickness_mm,
            )
            if man_outer.num_tri() > 0:
                mesh_o = man_outer.to_mesh()
                outer_unique_verts = np.asarray(mesh_o.vert_properties, dtype=np.float32)[:, :3]
                faces_o = np.asarray(mesh_o.tri_verts, dtype=np.int64)
                outer_surf_rec = np.zeros(len(faces_o), dtype=STL_DTYPE)
                outer_surf_rec["v"] = outer_unique_verts[faces_o]
            else:
                outer_surf_rec = normed
                outer_unique_verts = None
            precomputed_outer = (man_outer, outer_surf_rec, outer_unique_verts)

        val = {
            "normed": normed,
            "normed_preview": None,
            "face_deg": face_deg,
            "precomputed_outer": precomputed_outer,
        }
        with self._lock:
            self._outer_cache_key = outer_key
            self._outer_cache_val = val
            self._hollow_cache.clear()
        return outer_key, val

    def get_or_build_hollow(
        self,
        outer_key: tuple[Any, ...],
        outer_val: dict[str, Any],
        wall_thickness_mm: float,
        filler_bottom_diam_mm: float,
        filler_top_diam_mm: float,
        filler_height_mm: float,
        throat_diam_mm: float,
        voxel_pitch_mm: float,
        include_filler: bool,
        filler_mode: str = DEFAULT_FILLER_MODE,
        seal_top_mm: float = DEFAULT_SEAL_TOP_MM,
    ) -> dict[str, Any]:
        """Return or compute cached hollowing output for `(outer_key, wall, throat, pitch)`."""
        self._ensure_state()
        eff_seal = round(float(seal_top_mm), 4) if include_filler else 0.0
        h_key = (
            outer_key,
            round(float(wall_thickness_mm), 4),
            round(float(throat_diam_mm), 4),
            round(float(voxel_pitch_mm), 4),
            str(filler_mode),
            eff_seal,
        )
        with self._lock:
            if h_key in self._hollow_cache:
                return self._hollow_cache[h_key]

        with self._hollow_lock:
            with self._lock:
                if h_key in self._hollow_cache:
                    return self._hollow_cache[h_key]
            hol = hollow_sculpture_with_filler(
                outer_val["normed"],
                wall_thickness_mm=wall_thickness_mm,
                filler_bottom_diam_mm=filler_bottom_diam_mm,
                filler_top_diam_mm=filler_top_diam_mm,
                filler_height_mm=filler_height_mm,
                throat_diam_mm=throat_diam_mm,
                voxel_pitch_mm=voxel_pitch_mm,
                include_filler=include_filler,
                filler_mode=filler_mode,
                seal_top_mm=eff_seal,
                precomputed_outer=outer_val.get("precomputed_outer"),
            )
            hol["outer_preview_records"] = None
            with self._lock:
                if len(self._hollow_cache) >= 4:
                    self._hollow_cache.clear()
                self._hollow_cache[h_key] = hol
            return hol

    def get_sculpture(self, source: str, catalog_path: str | None = None) -> tuple[str, np.ndarray]:
        self._ensure_state()
        if source == "uploaded":
            with self._lock:
                if self.uploaded_sculpture is None:
                    raise GeneratorError("No sculpture STL uploaded yet.")
                return self.uploaded_sculpture
        if source == "catalog" and catalog_path:
            p = Path(catalog_path)
            key = str(p.resolve()) if p.exists() else catalog_path
            with self._lock:
                cached = self._sculpture_cache.get(key)
            if cached is None:
                rec = load_stl_records(p)
                with self._lock:
                    self._sculpture_cache[key] = rec
                cached = rec
            return p.stem, cached
        raise GeneratorError("Please select a breed from the catalog or upload a sculpture STL.")


_ENGINE: BlankEngine | None = None
_ENGINE_LOCK = threading.Lock()


def get_engine(load_real_assets: bool = True) -> BlankEngine:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = BlankEngine(load_real_assets=load_real_assets)
        else:
            _ENGINE._ensure_state()
        return _ENGINE


def scan_catalog(catalog_root: Path | Sequence[Path] | None = None) -> list[dict[str, Any]]:
    """Discover raw Cat & Dog breed sculpture STLs inside `catalog_root` (or `CATALOG_ROOTS`) and `models/`."""
    items: list[dict[str, Any]] = []
    skip_tokens = (
        "complete", "blank", "shelled", "hollow", "merged", "base", "bolt",
        "nut", "filler", "adapter", "client", "bijoux", "large size", "_urn_",
    )
    if catalog_root is None:
        roots: list[Path] = [WORKSPACE_DIR / "models", *CATALOG_ROOTS]
    elif isinstance(catalog_root, (str, Path)):
        roots = [WORKSPACE_DIR / "models", Path(catalog_root)]
    else:
        roots = [WORKSPACE_DIR / "models", *(Path(p) for p in catalog_root)]

    seen_paths: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        root_upper = root.name.upper()
        species_prefix = "Dog — " if "DOG" in root_upper else ("Cat — " if "CAT" in root_upper else "")
        for stl_path in sorted(root.rglob("*.stl")):
            resolved_str = str(stl_path.resolve())
            if resolved_str in seen_paths:
                continue
            stem_low = stl_path.stem.lower()
            if any(tok in stem_low for tok in skip_tokens):
                continue
            try:
                size_mb = stl_path.stat().st_size / 1e6
            except OSError:
                continue
            if size_mb < 5.0 or size_mb > 165.0:
                continue
            seen_paths.add(resolved_str)
            folder_label = (
                stl_path.parent.parent.name
                if stl_path.parent.name.lower() in ("working files", "working_files")
                else stl_path.parent.name
            )
            prefix = "" if folder_label.lower().startswith(("cat", "dog")) else species_prefix
            items.append({
                "label": f"{prefix}{folder_label} — {stl_path.name}",
                "breedName": stl_path.stem.replace(" ", "_"),
                "path": str(stl_path),
                "sizeMb": round(size_mb, 1),
            })
    return items


# ---------------------------------------------------------------- Pipeline Helpers & Public API
def _validate_generation_params(export_mode: str, blank_scale: float, z_sink_mm: float, lid_clearance_mm: float) -> None:
    if export_mode not in ("blank", "lid", "plate"):
        raise GeneratorError(f"Unsupported export_mode: {export_mode}")
    if not all(math.isfinite(x) for x in (blank_scale, z_sink_mm, lid_clearance_mm)):
        raise GeneratorError("Scale, Z-sink, and clearance parameters must be finite numbers.")
    if not (0.1 <= blank_scale <= 3.0):
        raise GeneratorError("Blank scale must be between 0.1 and 3.0.")
    if not (-20.0 <= z_sink_mm <= 40.0):
        raise GeneratorError("Z sink must be between -20 mm and 40 mm.")
    if abs(lid_clearance_mm) > 2.0:
        raise GeneratorError("Lid clearance must be within [-2.0, +2.0] mm.")


def _build_preview_bundle(
    eng: BlankEngine, outer_body: np.ndarray, cavity_body: np.ndarray,
    raw_base: np.ndarray, raw_lid: np.ndarray, base_z_shift: float,
    z_sink_mm: float, effective_scale: float, lid_clearance_mm: float,
    cap_ml: float, face_deg: float, clean_breed: str, base_override: bool,
    cached_outer_preview: np.ndarray | None = None,
) -> tuple[bytes, str, bytes, np.ndarray, np.ndarray, np.ndarray]:
    urn_xy, lid_xy = _plate_positions(effective_scale, preview=True)
    outer_p = cached_outer_preview.copy() if cached_outer_preview is not None else decimate_records(outer_body, grid=0.85)
    outer_p["a"] = TAG_OUTER
    cavity_p = cavity_body.copy()
    cavity_p["a"] = TAG_CAVITY
    base_src = raw_base if base_override else eng.base_preview_records
    base_placed = _transform_base_to_blank_space(base_src, base_z_shift, xy_center=urn_xy, scale_factor=effective_scale)
    base_placed["a"] = TAG_BASE
    body_p = np.concatenate([outer_p, cavity_p]) if len(cavity_p) else outer_p
    body_placed = _place_body_in_blank_space(body_p, z_sink_mm=z_sink_mm, xy_center=urn_xy, scale_factor=effective_scale)
    lid_placed = scale_lid_records(raw_lid, scale_factor=effective_scale, clearance_mm=lid_clearance_mm, target_xy=lid_xy)
    lid_placed["a"] = TAG_LID
    header = format_blank_header(cap_ml, face_deg, len(body_placed), len(base_placed))
    stl_bytes = records_to_stl_bytes(np.concatenate([body_placed, base_placed, lid_placed]), header)
    return stl_bytes, f"{clean_breed}_Preview.stl", header, body_placed, base_placed, lid_placed


def _build_export_bundle(
    export_mode: str, outer_body: np.ndarray, cavity_body: np.ndarray,
    raw_base: np.ndarray, raw_lid: np.ndarray, base_z_shift: float,
    z_sink_mm: float, effective_scale: float, lid_clearance_mm: float,
    cap_ml: float, face_deg: float, clean_breed: str,
    eng: BlankEngine | None = None, base_override: bool = True,
) -> tuple[bytes, str, bytes, np.ndarray, np.ndarray, np.ndarray]:
    body_full = np.concatenate([outer_body, cavity_body]) if len(cavity_body) else outer_body.copy()
    body_full["a"] = 0
    urn_xy, plate_lid_xy = _plate_positions(effective_scale, preview=False)
    if export_mode != "plate":
        urn_xy = (BUILD_CENTER_XY, BUILD_CENTER_XY)
        plate_lid_xy = (BUILD_CENTER_XY, BUILD_CENTER_XY)

    body_placed = _place_body_in_blank_space(body_full, z_sink_mm=z_sink_mm, xy_center=urn_xy, scale_factor=effective_scale)
    if eng is not None and not base_override and abs(effective_scale - 1.0) < 1e-6 and export_mode != "plate":
        base_placed = eng.base_unit_placed
    else:
        base_full = raw_base.copy()
        base_full["a"] = 0
        base_placed = _transform_base_to_blank_space(base_full, base_z_shift, xy_center=urn_xy, scale_factor=effective_scale)
    lid_placed = scale_lid_records(raw_lid, scale_factor=effective_scale, clearance_mm=lid_clearance_mm, target_xy=plate_lid_xy)
    lid_placed["a"] = 0
    header = format_blank_header(cap_ml, face_deg, len(body_placed), len(base_placed))

    if export_mode == "blank":
        return records_to_stl_bytes(np.concatenate([body_placed, base_placed]), header), f"{clean_breed}_Complete_Blank.stl", header, body_placed, base_placed, lid_placed
    if export_mode == "lid":
        lid_hdr = f"LIDv1|scale={effective_scale:.4f}|clr={lid_clearance_mm:.2f}|breed={clean_breed}"
        return records_to_stl_bytes(lid_placed, lid_hdr), f"{clean_breed}_Lid.stl", header, body_placed, base_placed, lid_placed
    return records_to_stl_bytes(np.concatenate([body_placed, base_placed, lid_placed]), header), f"{clean_breed}_Plate_With_Lid.stl", header, body_placed, base_placed, lid_placed


def _build_metadata(
    body_placed: np.ndarray, base_placed: np.ndarray, lid_placed: np.ndarray,
    cap_ml: float, unscaled_cap_ml: float, solid_vol_ml: float, wall_vol_ml: float,
    face_deg: float, effective_scale: float, lid_clearance_mm: float, isolated_removed: int,
) -> dict[str, Any]:
    scale3 = effective_scale ** 3
    rec_kg = cap_ml / ML_PER_KG
    urn_v = np.concatenate([body_placed["v"], base_placed["v"]]).reshape(-1, 3)
    dims = (urn_v.max(axis=0) - urn_v.min(axis=0)).tolist()
    lid_v = lid_placed["v"].reshape(-1, 3)
    lid_dims = (lid_v.max(axis=0) - lid_v.min(axis=0)).tolist()
    return {
        "capacity_ml": round(cap_ml, 1),
        "capacity_oz": round(cap_ml / ML_PER_FL_OZ, 1),
        "recommended_weight_kg": round(rec_kg, 2),
        "recommended_weight_lbs": round(rec_kg * 2.20462, 1),
        "unscaled_capacity_ml": round(unscaled_cap_ml, 1),
        "solid_volume_ml": round(solid_vol_ml * scale3, 1),
        "wall_volume_ml": round(wall_vol_ml * scale3, 1),
        "face_azimuth_deg": round(face_deg, 1),
        "blank_scale": round(effective_scale, 4),
        "lid_clearance_mm": round(lid_clearance_mm, 3),
        "dimensions_mm": [round(float(d), 2) for d in dims],
        "lid_dimensions_mm": [round(float(d), 2) for d in lid_dims],
        "body_tris": len(body_placed),
        "base_tris": len(base_placed),
        "lid_tris": len(lid_placed),
        "total_tris": len(body_placed) + len(base_placed),
        "isolated_pockets_removed": isolated_removed,
    }


def generate_blank(
    sculpture_records: np.ndarray | None = None,
    sculpture_path: Path | str | None = None,
    base_records: np.ndarray | None = None,
    lid_records: np.ndarray | None = None,
    breed_name: str = "Custom_Urn",
    target_width_mm: float = DEFAULT_TARGET_WIDTH_MM,
    footprint_mode: str = DEFAULT_FOOTPRINT_MODE,
    yaw_deg: float = 0.0,
    offset_x_mm: float = 0.0,
    offset_y_mm: float = 0.0,
    z_sink_mm: float = DEFAULT_Z_SINK_MM,
    wall_thickness_mm: float = DEFAULT_WALL_THICKNESS_MM,
    include_filler: bool = True,
    filler_mode: str = DEFAULT_FILLER_MODE,
    filler_bottom_diam_mm: float = DEFAULT_FILLER_BOT_DIAM_MM,
    filler_top_diam_mm: float = DEFAULT_FILLER_TOP_DIAM_MM,
    filler_height_mm: float = DEFAULT_FILLER_HEIGHT_MM,
    throat_diam_mm: float = DEFAULT_THROAT_DIAM_MM,
    skip_hollowing: bool = False,
    blank_scale: float = 1.0,
    target_weight_kg: float | None = None,
    lid_clearance_mm: float = 0.0,
    voxel_pitch_mm: float = DEFAULT_VOXEL_PITCH_MM,
    export_mode: str = "blank",
    preview: bool = False,
) -> dict[str, Any]:
    """Run the full Blank + Lid generation pipeline and return STL bytes + metadata."""
    _validate_generation_params(export_mode, blank_scale, z_sink_mm, lid_clearance_mm)
    if footprint_mode not in VALID_FOOTPRINT_MODES:
        raise GeneratorError(f"Footprint mode must be one of {VALID_FOOTPRINT_MODES}.")
    if filler_mode not in VALID_FILLER_MODES:
        raise GeneratorError(f"Filler mode must be one of {VALID_FILLER_MODES}.")
    if sculpture_records is None:
        if sculpture_path is None:
            raise GeneratorError("No sculpture mesh or path provided.")
        sculpture_records = load_stl_records(sculpture_path)

    eng = get_engine(load_real_assets=(base_records is None or lid_records is None))
    with eng._lock:
        raw_base = base_records if base_records is not None else (
            eng.uploaded_base[1] if eng.uploaded_base is not None else eng.base_records
        )
        raw_lid = lid_records if lid_records is not None else (
            eng.uploaded_lid[1] if eng.uploaded_lid is not None else eng.lid_records
        )
        base_override = base_records is not None or eng.uploaded_base is not None
    base_vz = raw_base["v"][:, :, 2]
    base_z_shift = float(-base_vz.min())
    base_top_z = float(base_vz.max()) + base_z_shift
    seal_top_mm = max(0.0, base_top_z - float(z_sink_mm))

    outer_key, outer_val = eng.get_or_build_outer(
        sculpture_records=sculpture_records,
        target_width_mm=target_width_mm,
        yaw_deg=yaw_deg,
        offset_x_mm=offset_x_mm,
        offset_y_mm=offset_y_mm,
        include_filler=include_filler,
        filler_bottom_diam_mm=filler_bottom_diam_mm,
        filler_top_diam_mm=filler_top_diam_mm,
        filler_height_mm=filler_height_mm,
        need_manifold=not skip_hollowing,
        footprint_mode=footprint_mode,
        filler_mode=filler_mode,
        seal_top_mm=seal_top_mm,
        wall_thickness_mm=wall_thickness_mm,
    )
    normed = outer_val["normed"]
    face_deg = outer_val["face_deg"]

    cached_outer_preview: np.ndarray | None = None
    if skip_hollowing:
        outer_body, cavity_body = normed, np.zeros(0, dtype=STL_DTYPE)
        unscaled_cap_ml, solid_vol_ml, wall_vol_ml, isolated_removed = 467.2, 590.0, 122.8, 0
        if preview:
            if outer_val.get("normed_preview") is None:
                outer_val["normed_preview"] = decimate_records(normed, grid=0.85)
            cached_outer_preview = outer_val["normed_preview"]
    else:
        pitch = max(voxel_pitch_mm, DEFAULT_PREVIEW_PITCH_MM) if preview else voxel_pitch_mm
        hol = eng.get_or_build_hollow(
            outer_key=outer_key,
            outer_val=outer_val,
            wall_thickness_mm=wall_thickness_mm,
            filler_bottom_diam_mm=filler_bottom_diam_mm,
            filler_top_diam_mm=filler_top_diam_mm,
            filler_height_mm=filler_height_mm,
            throat_diam_mm=throat_diam_mm,
            voxel_pitch_mm=pitch,
            include_filler=include_filler,
            filler_mode=filler_mode,
            seal_top_mm=seal_top_mm,
        )
        outer_body, cavity_body = hol["outer_records"], hol["cavity_records"]
        has_std_base = bool(eng.has_real_base and not base_override)
        headspace_ml = compute_net_base_headspace_ml(
            z_sink_mm=z_sink_mm,
            base_top_z_mm=base_top_z,
            body_throat_radius_mm=float(hol.get("eff_r_throat_mm", hol["throat_radius_mm"])),
            has_real_base=has_std_base,
        )
        unscaled_cap_ml = max(0.0, float(hol["capacity_ml"]) + headspace_ml)
        solid_vol_ml, wall_vol_ml = hol["solid_volume_ml"], hol["wall_volume_ml"]
        isolated_removed = hol["isolated_pockets_removed"]
        if preview:
            if hol.get("outer_preview_records") is None:
                hol["outer_preview_records"] = decimate_records(outer_body, grid=0.85)
            cached_outer_preview = hol["outer_preview_records"]

    effective_scale = float(blank_scale)
    if target_weight_kg is not None and target_weight_kg > 0 and unscaled_cap_ml > 1.0:
        effective_scale = float(((target_weight_kg * ML_PER_KG) / unscaled_cap_ml) ** (1.0 / 3.0))

    cap_ml = unscaled_cap_ml * (effective_scale ** 3)
    clean_breed = re.sub(r"[^A-Za-z0-9_-]+", "_", breed_name.strip() or "Custom_Urn").strip("_") or "Custom_Urn"

    if preview:
        stl_bytes, filename, header, body_p, base_p, lid_p = _build_preview_bundle(
            eng, outer_body, cavity_body, raw_base, raw_lid, base_z_shift,
            z_sink_mm, effective_scale, lid_clearance_mm, cap_ml, face_deg, clean_breed, base_override,
            cached_outer_preview=cached_outer_preview,
        )
    else:
        stl_bytes, filename, header, body_p, base_p, lid_p = _build_export_bundle(
            export_mode, outer_body, cavity_body, raw_base, raw_lid, base_z_shift,
            z_sink_mm, effective_scale, lid_clearance_mm, cap_ml, face_deg, clean_breed,
            eng=eng, base_override=base_override,
        )

    return {
        "stl_bytes": stl_bytes,
        "filename": filename,
        "export_mode": export_mode,
        "breed_name": clean_breed,
        "header_text": header.decode("ascii", "replace").strip(),
        "metadata": _build_metadata(
            body_p, base_p, lid_p, cap_ml, unscaled_cap_ml, solid_vol_ml, wall_vol_ml,
            face_deg, effective_scale, lid_clearance_mm, isolated_removed,
        ),
    }


def deploy_to_3mf_generator(params: dict[str, Any]) -> dict[str, Any]:
    """Generate full-resolution Blank + Lid STLs and deploy them into `bambu-3mf-generator/models/`."""
    import urllib.parse

    res_blank = generate_blank(**params, export_mode="blank", preview=False)
    lid_params = {
        **params,
        "skip_hollowing": True,
        "blank_scale": float(res_blank["metadata"]["blank_scale"]),
        "target_weight_kg": None,
    }
    res_lid = generate_blank(**lid_params, export_mode="lid", preview=False)
    safe_blank = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(res_blank["filename"]).name)
    safe_lid = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(res_lid["filename"]).name)
    bambu_root = BAMBU_3MF_GEN_DIR.resolve()
    if not bambu_root.exists():
        raise FileNotFoundError(f"bambu-3mf-generator workspace not found at {bambu_root}")
    models_dir = (bambu_root / "models").resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    dest_blank = (models_dir / safe_blank).resolve()
    dest_lid = (models_dir / safe_lid).resolve()
    if dest_blank.parent != models_dir or dest_lid.parent != models_dir:
        raise GeneratorError("Invalid destination path.")
    dest_blank.write_bytes(res_blank["stl_bytes"])
    dest_lid.write_bytes(res_lid["stl_bytes"])
    breed_slug = re.sub(r"[^a-z0-9]+", "_", res_blank["breed_name"].lower()).strip("_") or "custom_urn"
    return {
        "savedBlankPath": str(dest_blank),
        "savedLidPath": str(dest_lid),
        "blankFilename": safe_blank,
        "lidFilename": safe_lid,
        "breedId": breed_slug,
        "sizeMb": round((len(res_blank["stl_bytes"]) + len(res_lid["stl_bytes"])) / 1e6, 2),
        "bambu3mfUrl": f"http://localhost:8002/?breed={urllib.parse.quote(breed_slug)}",
        "metadata": res_blank["metadata"],
    }


def _hot_patch_running_server() -> None:
    """Live-upgrade `Handler` in any already-running `server.py` process when `generator.py` is hot-reloaded."""
    import json
    import sys
    import urllib.parse

    gen_mod = sys.modules.get(__name__)
    for mod_name in ("__main__", "server"):
        mod = sys.modules.get(mod_name)
        if mod is None or not hasattr(mod, "Handler") or not hasattr(mod, "_extract_params"):
            continue
        handler_cls = mod.Handler
        extract_fn = mod._extract_params

        def _exec_deploy_3mf(req_handler: Any) -> None:
            try:
                length = int(req_handler.headers.get("Content-Length", 0) or 0)
                if length < 0 or length > 2 * 1024 * 1024:
                    return req_handler._json(400, {"error": "Invalid JSON request body size."})
                raw_body = req_handler.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw_body or b"{}")
                cur_gen = mod._current_generator() if hasattr(mod, "_current_generator") else gen_mod
                params = extract_fn(cur_gen, payload)
                result = cur_gen.deploy_to_3mf_generator(params)
                return req_handler._json(200, result)
            except FileNotFoundError as exc:
                return req_handler._json(404, {"error": str(exc)})
            except GeneratorError as exc:
                return req_handler._json(400, {"error": str(exc)})
            except Exception as exc:
                print("[error]", repr(exc))
                return req_handler._json(500, {"error": f"Generation failed: {exc}"})

        orig_error = getattr(handler_cls, "_orig_unpatched_error", handler_cls._error)
        handler_cls._orig_unpatched_error = orig_error

        def _patched_error(self: Any, code: int, msg: str, _orig=orig_error, _deploy=_exec_deploy_3mf) -> None:
            if code == 404 and msg == "Not found":
                if urllib.parse.urlparse(getattr(self, "path", "")).path == "/api/deploy-to-3mf-generator":
                    return _deploy(self)
            return _orig(self, code, msg)

        orig_do_post = getattr(handler_cls, "_orig_unpatched_do_post", handler_cls.do_POST)
        handler_cls._orig_unpatched_do_post = orig_do_post

        def _patched_do_post(self: Any, _orig=orig_do_post, _deploy=_exec_deploy_3mf) -> None:
            if urllib.parse.urlparse(getattr(self, "path", "")).path == "/api/deploy-to-3mf-generator":
                if hasattr(mod, "_current_generator"):
                    mod._current_generator()
                return _deploy(self)
            return _orig(self)

        handler_cls._error = _patched_error
        handler_cls.do_POST = _patched_do_post


_hot_patch_running_server()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate Pet Urn Complete Blanks and matching Lids from raw STLs.")
    parser.add_argument("input", nargs="?", help="Path to a raw breed STL file.")
    parser.add_argument("--batch", type=Path, help="Batch-process all breed folders inside a catalog directory.")
    parser.add_argument("--out-dir", type=Path, default=WORKSPACE_DIR / "output", help="Output directory for generated STLs.")
    parser.add_argument("--wall", type=float, default=DEFAULT_WALL_THICKNESS_MM, help="Wall thickness in mm (default 2.0).")
    parser.add_argument("--width", type=float, default=DEFAULT_TARGET_WIDTH_MM, help="Target XY footprint width in mm (default 100.0).")
    parser.add_argument("--footprint-mode", choices=VALID_FOOTPRINT_MODES, default=DEFAULT_FOOTPRINT_MODE, help="Footprint centering & sizing mode (default paw_mec).")
    parser.add_argument("--filler-mode", choices=VALID_FILLER_MODES, default=DEFAULT_FILLER_MODE, help="Filler geometry mode (default adaptive).")
    parser.add_argument("--pitch", type=float, default=DEFAULT_VOXEL_PITCH_MM, help="Voxel pitch in mm (default 0.65).")
    parser.add_argument("--scale", type=float, default=1.0, help="Uniform blank & lid scale factor (default 1.0).")
    parser.add_argument("--lid-clearance", type=float, default=0.0, help="Radial XY lid clearance offset in mm.")
    parser.add_argument("--plate", action="store_true", help="Also write a combined Urn + Lid build-plate STL.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets = (
        [(item["breedName"], Path(item["path"])) for item in scan_catalog(args.batch)]
        if args.batch
        else ([(Path(args.input).stem, Path(args.input))] if args.input else [])
    )
    if not targets:
        parser.error("Provide either an input STL path or --batch <catalog_dir>.")

    for breed, path in targets:
        t0 = time.time()
        print(f"[blank-gen] Processing {breed} ({path.name})...")
        rec = load_stl_records(path)
        for mode in (("blank", "lid", "plate") if args.plate else ("blank", "lid")):
            res = generate_blank(
                sculpture_records=rec, breed_name=breed, target_width_mm=args.width,
                footprint_mode=args.footprint_mode, filler_mode=args.filler_mode,
                wall_thickness_mm=args.wall, voxel_pitch_mm=args.pitch,
                blank_scale=args.scale, lid_clearance_mm=args.lid_clearance, export_mode=mode,
            )
            out_path = args.out_dir / res["filename"]
            out_path.write_bytes(res["stl_bytes"])
            m = res["metadata"]
            print(f"  -> {out_path.name} ({len(res['stl_bytes']) / 1e6:.1f} MB, cap={m['capacity_ml']} mL, rec={m['recommended_weight_kg']} kg)")
        print(f"[blank-gen] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    _main()
