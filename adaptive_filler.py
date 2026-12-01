"""Model-adaptive underbelly filler, flush base-hole seal, and paw-footprint Minimum Enclosing Circle.

The legacy filler was a fixed circular frustum (`Ø 60 -> 34.12 x 50 mm`) at XY `(0, 0)`, calibrated for
wide sitting cats. On slim or sloped sculptures (most dogs, Sphynx, Siamese, ...) it bulged out of the
flanks and pierced sloped backs. The adaptive filler is derived from each sculpture's own geometry:

* It is the downward "shadow" of the torso band (`z <= FILLER_BAND_FRAC * H`), recessed
  `FILLER_RECESS_MM` inside the 3D solid (including sloped backs and flanks), so every filler voxel has
  solid sculpture directly above it and stays strictly inside the body silhouette.
* It shrinks with a `FILLER_DRAFT_DEG` inward draft as it drops below the body, keeping legs, paws, and
  musculature in crisp 3D relief.
* It is clipped horizontally to the recessed 2D convex hull of the ground contact (`z <= 15 mm`) and to
  the flat base shelf (`R <= 48 mm`), preventing pillars under overhanging snouts or floppy ears.

All units are millimetres.
"""
from __future__ import annotations

import math
from typing import Callable

import manifold3d as m3d
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import ConvexHull, Delaunay, QhullError

FILLER_PITCH_MM = 0.8          # voxel pitch used to derive the filler shape (export-pitch independent)
FILLER_BAND_FRAC = 0.58        # torso band (fraction of sculpture height) allowed to cast underbelly filler
FILLER_RECESS_MM = 1.8         # filler stays at least this far inside the 3D body surface & paw hull
FILLER_DRAFT_DEG = 5.0         # inward draft angle as the pedestal drops below the belly
GROUND_BAND_MM = 15.0          # height band defining the ground-contact (paw/rump) support hull
PAW_MEC_HEIGHT_FRAC = 0.12     # lower-body fraction used for paw-footprint MEC centering & sizing
PAW_SHELF_RATIO = 0.92         # maps target_width_mm=100 -> Ø 92 mm paw MEC (inside Ø 96.7 mm flat base shelf)
SHELF_SAFE_RADIUS_MM = 48.0    # flat top shelf of `Base with Screw2.stl` ends at R = 48.37 mm
SEAL_RADIUS_MM = 28.0          # flush collar covering the base's Ø 53 mm threaded opening (R = 26.5 mm)
BASE_HOLE_RADIUS_MM = 26.5     # inner radius of `Base with Screw2.stl` top collar opening
DEFAULT_BASE_TOP_Z_MM = 11.803 # flat top shelf height of grounded `Base with Screw2.stl`
MIN_THROAT_AREA_MM2 = math.pi * 8.0 ** 2
MIN_FILLER_VOXELS = 64
MAX_ADAPTIVE_VOXELS = 20_000_000
_SLAB_SAMPLING_Z = 1.0e6       # huge Z spacing turns a 3D EDT into independent per-slice 2D EDTs


# ---------------------------------------------------------------- Minimum Enclosing Circle
def _circle_from_two(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    cx, cy = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
    return cx, cy, math.hypot(a[0] - cx, a[1] - cy)


def _circle_from_three(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[float, float, float] | None:
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-12:
        return None
    aa, bb, cc = float(a @ a), float(b @ b), float(c @ c)
    ux = (aa * (b[1] - c[1]) + bb * (c[1] - a[1]) + cc * (a[1] - b[1])) / d
    uy = (aa * (c[0] - b[0]) + bb * (a[0] - c[0]) + cc * (b[0] - a[0])) / d
    return ux, uy, math.hypot(a[0] - ux, a[1] - uy)


def min_enclosing_circle(points: np.ndarray) -> tuple[float, float, float]:
    """Return `(cx, cy, r)` of the exact minimum enclosing circle of 2D points (Welzl on the convex hull)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("Cannot compute an enclosing circle of zero points.")
    if len(pts) >= 3:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except (QhullError, ValueError):
            pts = np.unique(pts, axis=0)
    pts = pts[np.random.default_rng(0).permutation(len(pts))]
    eps = 1e-9 * max(1.0, float(np.abs(pts).max()))

    def inside(c: tuple[float, float, float], p: np.ndarray) -> bool:
        return math.hypot(p[0] - c[0], p[1] - c[1]) <= c[2] + eps

    circ = (float(pts[0, 0]), float(pts[0, 1]), 0.0)
    for i in range(1, len(pts)):
        if inside(circ, pts[i]):
            continue
        circ = (float(pts[i, 0]), float(pts[i, 1]), 0.0)
        for j in range(i):
            if inside(circ, pts[j]):
                continue
            circ = _circle_from_two(pts[i], pts[j])
            for k in range(j):
                if not inside(circ, pts[k]):
                    circ = _circle_from_three(pts[i], pts[j], pts[k]) or circ
    return float(circ[0]), float(circ[1]), float(circ[2])


# ---------------------------------------------------------------- Adaptive Underbelly Filler
def _slab_edt(mask: np.ndarray, pitch: float) -> np.ndarray:
    """Per-Z-slice 2D Euclidean distance (mm) from each foreground voxel to the slice background."""
    return ndi.distance_transform_edt(mask, sampling=(pitch, pitch, _SLAB_SAMPLING_Z))


def _torso_shadow_with_draft(seed: np.ndarray, pitch: float) -> np.ndarray:
    """Project `seed` slices downward; shrink each column inward by `FILLER_DRAFT_DEG` per mm of drop."""
    nx, ny, nz = seed.shape
    shadow = np.zeros_like(seed)
    drop = np.zeros(seed.shape, dtype=np.float32)
    nearest_above = np.full((nx, ny), -1, dtype=np.int32)
    for k in range(nz - 1, -1, -1):
        nearest_above = np.where(seed[:, :, k], k, nearest_above)
        has = nearest_above >= 0
        shadow[:, :, k] = has
        drop[:, :, k] = np.where(has, (nearest_above - k) * pitch, 0.0)
    if not shadow.any():
        return shadow
    return shadow & (_slab_edt(shadow, pitch) >= math.tan(math.radians(FILLER_DRAFT_DEG)) * drop)


def _ground_hull_mask(ground: np.ndarray, xs: np.ndarray, ys: np.ndarray, pitch: float) -> np.ndarray:
    """Recessed 2D convex hull of the ground-contact footprint, clipped to the flat base shelf."""
    gi, gj = np.nonzero(ground)
    if len(gi) < 3:
        return np.zeros(ground.shape, dtype=bool)
    pts = np.column_stack([xs[gi], ys[gj]])
    try:
        hull_pts = pts[ConvexHull(pts).vertices]
        tri = Delaunay(hull_pts)
    except (QhullError, ValueError):
        return np.zeros(ground.shape, dtype=bool)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    inside = (tri.find_simplex(np.column_stack([gx.ravel(), gy.ravel()])) >= 0).reshape(ground.shape)
    recessed = ndi.distance_transform_edt(inside) * pitch >= FILLER_RECESS_MM
    return recessed & (gx * gx + gy * gy <= SHELF_SAFE_RADIUS_MM ** 2)


def _inter_leg_cleft_bridge(
    solid_above: np.ndarray,
    ground_hull: np.ndarray,
    roof_idx: np.ndarray,
    pitch: float,
    k_limit: int,
) -> np.ndarray:
    """Bridge narrow inter-leg clefts (e.g. between seated cat front legs) strictly inside silhouette & roof."""
    nz = min(k_limit, solid_above.shape[2])
    if nz <= 0 or not np.any(ground_hull):
        return np.zeros((solid_above.shape[0], solid_above.shape[1], nz), dtype=bool)
    silhouette = solid_above.any(axis=2) & ground_hull
    sil_recessed = (ndi.distance_transform_edt(silhouette) * pitch) >= (FILLER_RECESS_MM + 0.6 * pitch)
    if not np.any(sil_recessed):
        return np.zeros((solid_above.shape[0], solid_above.shape[1], nz), dtype=bool)

    r_vox = max(2, int(round(9.0 / pitch)))
    yy, xx = np.ogrid[-r_vox : r_vox + 1, -r_vox : r_vox + 1]
    disk = (xx * xx + yy * yy) <= (r_vox * r_vox)
    recess_vox = max(1, int(math.ceil(FILLER_RECESS_MM / pitch)))
    ey, ex = np.ogrid[-recess_vox : recess_vox + 1, -recess_vox : recess_vox + 1]
    erode_disk = (ex * ex + ey * ey) <= (recess_vox * recess_vox)

    out = np.zeros((solid_above.shape[0], solid_above.shape[1], nz), dtype=bool)
    # Process in 3-voxel Z slabs for speed, then enforce downward monotonicity and strict roof margin
    step = 3
    roof_safe = roof_idx - max(3, int(math.ceil((FILLER_RECESS_MM + 1.0) / pitch)))
    for k0 in range(0, nz, step):
        k1 = min(nz, k0 + step)
        slab = solid_above[:, :, k0:k1].any(axis=2)
        if not np.any(slab):
            continue
        closed = ndi.binary_closing(slab, structure=disk)
        tucked = ndi.binary_erosion(closed, structure=erode_disk) & sil_recessed
        for k in range(k0, k1):
            out[:, :, k] = tucked & (k <= roof_safe)
    # Enforce monotonic downward support so bridged clefts never create mid-air overhangs
    for k in range(nz - 2, -1, -1):
        out[:, :, k] |= out[:, :, k + 1]
        out[:, :, k] &= sil_recessed & (k <= roof_safe)
    return out


def build_adaptive_filler_manifold(
    sculpt_records: np.ndarray,
    voxelize_fn: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
    remove_checkerboards_fn: Callable[[np.ndarray], np.ndarray],
    surface_nets_fn: Callable[..., np.ndarray],
    repair_manifold_fn: Callable[[np.ndarray], m3d.Manifold],
    unique_verts: np.ndarray | None = None,
    pitch: float = FILLER_PITCH_MM,
    max_voxels: int = MAX_ADAPTIVE_VOXELS,
    error_cls: type[Exception] = ValueError,
) -> m3d.Manifold:
    """Build the watertight underbelly filler for a normalized sculpture grounded at `z = 0`."""
    v = unique_verts.astype(np.float64) if unique_verts is not None else sculpt_records["v"].reshape(-1, 3).astype(np.float64)
    if len(v) == 0:
        return m3d.Manifold()
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    if vmax[2] < 10.0:
        return m3d.Manifold()

    pad = FILLER_RECESS_MM + 4.0 * pitch
    origin = np.array([vmin[0] - pad, vmin[1] - pad, -3.0 * pitch], dtype=np.float64)
    shape = (
        int(math.ceil((vmax[0] - vmin[0] + 2.0 * pad) / pitch)) + 1,
        int(math.ceil((vmax[1] - vmin[1] + 2.0 * pad) / pitch)) + 1,
        int(math.ceil((vmax[2] + pad - origin[2]) / pitch)) + 1,
    )
    if shape[0] * shape[1] * shape[2] > max_voxels:
        raise error_cls(
            "Adaptive filler voxel grid exceeds maximum memory budget; "
            "try 'full_bbox' footprint mode or reduce Footprint Width."
        )
    xs = origin[0] + np.arange(shape[0], dtype=np.float64) * pitch
    ys = origin[1] + np.arange(shape[1], dtype=np.float64) * pitch
    zs = origin[2] + np.arange(shape[2], dtype=np.float64) * pitch
    z0 = int(np.searchsorted(zs, 0.0))
    solid, _, _ = voxelize_fn(sculpt_records, origin, pitch, shape, xs, ys, z0, unique_verts=unique_verts)

    solid_above = solid[:, :, z0:]
    nz_above = solid_above.shape[2]
    z_indices = np.arange(nz_above, dtype=np.int32)[None, None, :]
    roof_idx = np.where(solid_above, z_indices, -1).max(axis=2)

    k_ground = min(nz_above, max(2, int(math.ceil(GROUND_BAND_MM / pitch))))
    ground_hull = _ground_hull_mask(solid_above[:, :, :k_ground].any(axis=2), xs, ys, pitch)
    if not np.any(ground_hull):
        return m3d.Manifold()

    k_top = min(nz_above, max(4, int(math.ceil((FILLER_BAND_FRAC * vmax[2]) / pitch))))
    # Crop XY to ground_hull ROI (+margin) before running 3D EDT for speed
    gx_idx = np.where(ground_hull.any(axis=1))[0]
    gy_idx = np.where(ground_hull.any(axis=0))[0]
    m_vox = max(4, int(math.ceil((FILLER_RECESS_MM + 2.0) / pitch)))
    ix0, ix1 = max(0, int(gx_idx[0]) - m_vox), min(shape[0], int(gx_idx[-1]) + m_vox + 1)
    iy0, iy1 = max(0, int(gy_idx[0]) - m_vox), min(shape[1], int(gy_idx[-1]) + m_vox + 1)
    kz_edt = min(nz_above, k_top + m_vox + 2)

    # Pad bottom slice downward so legs/rump touching z=0 aren't penalized by the z=0 boundary
    sub_solid = solid_above[ix0:ix1, iy0:iy1, :kz_edt]
    sub_padded = np.concatenate([np.repeat(sub_solid[:, :, :1], m_vox, axis=2), sub_solid], axis=2)
    dist3d = ndi.distance_transform_edt(sub_padded) * pitch
    # Also ensure strict horizontal recess inside the overall XY silhouette so SurfaceNets smoothing never bulges out
    sil_xy = solid_above[ix0:ix1, iy0:iy1, :].any(axis=2)
    sil_dist_xy = ndi.distance_transform_edt(sil_xy) * pitch

    # Smooth roof horizontally with a 5x5 minimum filter so steep leg/paw cliffs never leak across SurfaceNets dual cells
    roof_cliff_safe = ndi.minimum_filter(roof_idx, size=5) - max(2, int(math.ceil(1.8 / pitch)))
    recess_thr = FILLER_RECESS_MM + 0.5 * pitch
    seed_sub = (dist3d[:, :, m_vox : m_vox + k_top] >= recess_thr) & (sil_dist_xy[:, :, None] >= recess_thr)
    filler_sub = _torso_shadow_with_draft(seed_sub, pitch)
    filler_sub |= _inter_leg_cleft_bridge(
        solid_above[ix0:ix1, iy0:iy1, :],
        ground_hull[ix0:ix1, iy0:iy1],
        roof_cliff_safe[ix0:ix1, iy0:iy1],
        pitch,
        k_top,
    )
    filler_sub &= ground_hull[ix0:ix1, iy0:iy1, None] & (sil_dist_xy[:, :, None] >= recess_thr)
    k_grid = np.arange(k_top, dtype=np.int32)[None, None, :]
    filler_sub &= k_grid <= roof_cliff_safe[ix0:ix1, iy0:iy1, None]

    # Retain only grounded pedestal components connected to z=0 (no floating stalactites)
    f_labels, f_ncomp = ndi.label(filler_sub)
    if f_ncomp >= 1:
        grounded_ids = np.unique(f_labels[:, :, 0])
        grounded_ids = grounded_ids[grounded_ids > 0]
        filler_sub = np.isin(f_labels, grounded_ids)

    if int(filler_sub.sum()) < MIN_FILLER_VOXELS:
        return m3d.Manifold()

    full = np.zeros((ix1 - ix0, iy1 - iy0, z0 + k_top + 4), dtype=bool)
    full[:, :, z0 : z0 + k_top] = filler_sub
    full[:, :, 1:z0] = filler_sub[:, :, :1]  # extend below z=0 so cut_box slices a crisp flat floor

    sub_pad = np.pad(full, 2)
    sub_origin = origin + np.array([ix0 - 2, iy0 - 2, -2], dtype=np.float64) * pitch
    sdf = (ndi.distance_transform_edt(sub_pad) - ndi.distance_transform_edt(~sub_pad)) * pitch
    sdf = ndi.gaussian_filter(sdf, sigma=0.6)
    sdf[0, :, :] = -10.0
    sdf[-1, :, :] = -10.0
    sdf[:, 0, :] = -10.0
    sdf[:, -1, :] = -10.0
    sdf[:, :, 0] = -10.0
    sdf[:, :, -1] = -10.0
    inside = remove_checkerboards_fn(sdf > 0.0)
    rec = surface_nets_fn(inside, sdf, sub_origin, pitch, False)
    return repair_manifold_fn(rec) if len(rec) else m3d.Manifold()


def build_seal_collar(seal_top_mm: float) -> m3d.Manifold:
    """Flush collar sealing the base's Ø 53 mm opening; its top is coplanar with the base top shelf."""
    if seal_top_mm <= 0.05:
        return m3d.Manifold()
    return m3d.Manifold.cylinder(
        height=seal_top_mm + 0.2,
        radius_low=SEAL_RADIUS_MM,
        radius_high=SEAL_RADIUS_MM,
        circular_segments=128,
    ).translate([0.0, 0.0, -0.2])


def keep_largest_mesh_component(
    u_verts: np.ndarray,
    faces: np.ndarray,
    cav_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Retain only the largest connected triangle component after CSG float32 cleanup."""
    if len(faces) <= 500:
        return faces, cav_mask
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e_dir = np.vstack([
        faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
        faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]],
    ])
    adj = coo_matrix(
        (np.ones(len(e_dir), dtype=np.int8), (e_dir[:, 0], e_dir[:, 1])),
        shape=(len(u_verts), len(u_verts)),
    )
    n_c, v_lab = connected_components(adj, directed=False)
    if n_c <= 1:
        return faces, cav_mask
    f_lab = v_lab[faces[:, 0]]
    keep = f_lab == int(np.bincount(f_lab).argmax())
    return faces[keep], cav_mask[keep]


__all__ = [
    "BASE_HOLE_RADIUS_MM",
    "DEFAULT_BASE_TOP_Z_MM",
    "FILLER_PITCH_MM",
    "MAX_ADAPTIVE_VOXELS",
    "MIN_THROAT_AREA_MM2",
    "PAW_MEC_HEIGHT_FRAC",
    "PAW_SHELF_RATIO",
    "SEAL_RADIUS_MM",
    "build_adaptive_filler_manifold",
    "build_seal_collar",
    "keep_largest_mesh_component",
    "min_enclosing_circle",
]
