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

FILLER_PITCH_MM = 0.65         # voxel pitch used to derive the smooth continuous filler SDF
FILLER_BAND_FRAC = 0.48        # lower-torso band (fraction of height) casting the underbelly pedestal
FILLER_RECESS_MM = 2.4         # filler stays at least this far inside the 3D body surface & silhouette
LEG_TUCK_MM = 3.4              # horizontal recess inside ankle hull so front/hind legs stand in 3D relief
HULL_FILLET_RADIUS_MM = 11.0   # 2D corner-rounding radius turning polygonal paw hulls into smooth curves
FILLER_DRAFT_DEG = 5.0         # continuous inward draft angle as the pedestal drops below the belly
ANKLE_LO_MM = 4.0              # lower Z of ankle band (skips protruding front toe claws at z = 0..4 mm)
ANKLE_HI_MM = 20.0             # upper Z of ankle band defining the leg-tucked horizontal footprint
GROUND_BAND_MM = 15.0          # fallback ground-contact height band for very low sculptures
PAW_MEC_HEIGHT_FRAC = 0.12     # lower-body fraction used for paw-footprint centering & sizing
PAW_SHELF_RATIO = 0.92         # maps target_width_mm=100 -> R_paw_max = 46 mm (inside R = 48.37 mm shelf)
SHELF_SAFE_RADIUS_MM = 48.0    # flat top shelf of `Base with Screw2.stl` ends at R = 48.37 mm
SEAL_RADIUS_MM = 35.0          # basal collar radius at base shelf (clears Ø 63.2 mm throat cone + 2 mm angled wall)
COLLAR_SHELF_RISE_MM = 0.85    # vertical collar height above base shelf before starting the bevel
COLLAR_TAPER_SLOPE = 0.92      # dr/dz magnitude (~47.4 deg from horizontal) for self-supporting basal collar
COLLAR_TOP_RADIUS_MM = 14.5    # top radius where the basal collar merges deep inside slim underbellies
BASE_HOLE_RADIUS_MM = 29.92    # top opening radius of upgraded 45-deg beveled `Base with Screw2.stl`
BASE_STOP_LAND_RADIUS_MM = 29.78  # narrowest radius of the shortened, self-supporting lid stop-ring
DEFAULT_BASE_TOP_Z_MM = 11.803 # flat top shelf height of grounded `Base with Screw2.stl`
MIN_THROAT_AREA_MM2 = math.pi * 8.0 ** 2
MIN_FILLER_VOXELS = 64
MAX_ADAPTIVE_VOXELS = 20_000_000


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


def compute_paw_symmetry_transform(
    points_3d: np.ndarray,
    target_width_mm: float,
) -> tuple[float, float, float] | None:
    """Center laterally on the torso's bilateral spine axis and longitudinally on the ground paws/rump.

    Returns `(cx, cy, scale)` so all ground-contact vertices (`z <= PAW_MEC_HEIGHT_FRAC * H`) sit within
    `R <= 0.5 * PAW_SHELF_RATIO * target_width_mm` (`46.0 mm` at `target_width_mm = 100.0`).
    """
    pts = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        return None
    z_min = float(pts[:, 2].min())
    z_rel = pts[:, 2] - z_min
    h_raw = float(z_rel.max())
    if h_raw <= 1e-9:
        return None

    low_paw = z_rel <= PAW_MEC_HEIGHT_FRAC * h_raw
    if int(low_paw.sum()) < 3:
        return None

    torso_mask = (z_rel >= 0.04 * h_raw) & (z_rel <= 0.45 * h_raw)
    torso_xy = pts[torso_mask, :2] if int(torso_mask.sum()) >= 12 else pts[low_paw, :2]
    cell = max(1e-6, 0.01 * h_raw)
    gi = np.round(torso_xy[:, 0] / cell).astype(np.int64)
    gj = np.round(torso_xy[:, 1] / cell).astype(np.int64)
    _, uniq_idx = np.unique(gi * np.int64(1_000_003) + gj, return_index=True)
    q_xy = np.column_stack([gi[uniq_idx], gj[uniq_idx]]).astype(np.float64) * cell
    if len(q_xy) >= 3:
        cov = np.cov((q_xy - q_xy.mean(axis=0)).T)
        _, eigvecs = np.linalg.eigh(cov)
        fwd_axis = eigvecs[:, 1]
    else:
        fwd_axis = np.array([0.0, 1.0], dtype=np.float64)
    lat_axis = np.array([-fwd_axis[1], fwd_axis[0]], dtype=np.float64)

    fwd = pts[:, 0] * fwd_axis[0] + pts[:, 1] * fwd_axis[1]
    lat = pts[:, 0] * lat_axis[0] + pts[:, 1] * lat_axis[1]

    f_mid = 0.5 * float(fwd[low_paw].min() + fwd[low_paw].max())
    t_fwd = fwd[torso_mask] if int(torso_mask.sum()) >= 12 else fwd[low_paw]
    t_lat = lat[torso_mask] if int(torso_mask.sum()) >= 12 else lat[low_paw]
    f_lo, f_hi = float(t_fwd.min()), float(t_fwd.max())
    f_span = f_hi - f_lo
    slice_mids: list[float] = []
    if f_span > 1e-6:
        edges = np.linspace(f_lo + 0.15 * f_span, f_hi - 0.15 * f_span, 6)
        for s0, s1 in zip(edges[:-1], edges[1:]):
            m = (t_fwd >= s0) & (t_fwd <= s1)
            if np.any(m):
                slice_mids.append(0.5 * float(t_lat[m].min() + t_lat[m].max()))
    l_mid = float(np.median(slice_mids)) if slice_mids else 0.5 * float(t_lat.min() + t_lat.max())

    cx = float(f_mid * fwd_axis[0] + l_mid * lat_axis[0])
    cy = float(f_mid * fwd_axis[1] + l_mid * lat_axis[1])
    r_paw_max = float(np.hypot(pts[low_paw, 0] - cx, pts[low_paw, 1] - cy).max())
    if r_paw_max <= 1e-9:
        return None
    scale = (0.5 * PAW_SHELF_RATIO * float(target_width_mm)) / r_paw_max
    return cx, cy, float(scale)


# ---------------------------------------------------------------- Adaptive Underbelly Filler
def _compute_filleted_ankle_sdf(
    solid_above: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    pitch: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(d_hull_full_2d, active_mask_2d)` for a leg-tucked, corner-filleted 2D ankle footprint."""
    nz = solid_above.shape[2]
    k_lo = min(nz - 1, max(1, int(round(ANKLE_LO_MM / pitch))))
    k_hi = min(nz, max(k_lo + 2, int(math.ceil(ANKLE_HI_MM / pitch))))
    band = solid_above[:, :, k_lo:k_hi].any(axis=2)
    if int(band.sum()) < 20:
        k_gnd = min(nz, max(2, int(math.ceil(GROUND_BAND_MM / pitch))))
        band = solid_above[:, :, :k_gnd].any(axis=2)
    gi, gj = np.nonzero(band)
    if len(gi) < 3:
        return None
    pts = np.column_stack([xs[gi], ys[gj]])
    try:
        hull_pts = pts[ConvexHull(pts).vertices]
        tri = Delaunay(hull_pts)
    except (QhullError, ValueError):
        return None
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    inside_hull = (tri.find_simplex(np.column_stack([gx.ravel(), gy.ravel()])) >= 0).reshape(band.shape)
    in_edt = ndi.distance_transform_edt(inside_hull) * pitch
    core = in_edt >= (LEG_TUCK_MM + HULL_FILLET_RADIUS_MM)
    if np.any(core):
        d_hull = HULL_FILLET_RADIUS_MM - ndi.distance_transform_edt(~core) * pitch
    else:
        eff_fillet = max(2.0, 0.45 * float(in_edt.max()) - LEG_TUCK_MM)
        core_small = in_edt >= (LEG_TUCK_MM + eff_fillet)
        if np.any(core_small):
            d_hull = eff_fillet - ndi.distance_transform_edt(~core_small) * pitch
        else:
            d_hull = in_edt - LEG_TUCK_MM
    d_hull = np.minimum(d_hull, SHELF_SAFE_RADIUS_MM - np.hypot(gx, gy))
    active = d_hull > 0.0
    return (d_hull, active) if np.any(active) else None


def _taubin_smooth_records(
    records: np.ndarray,
    iterations: int = 12,
    lam: float = 0.50,
    mu: float = -0.53,
    pin_z_below: float = 0.02,
) -> np.ndarray:
    """Volume-preserving Taubin (`lambda` / `mu`) fairing so filler walls are free of facet ripples."""
    if len(records) == 0:
        return records
    v_flat = np.ascontiguousarray(records["v"].reshape(-1, 3), dtype=np.float32)
    u32 = v_flat.view(np.uint32)
    h64 = (
        (u32[:, 0].astype(np.uint64) * np.uint64(0x9E3779B185EBCA87))
        ^ (u32[:, 1].astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F))
        ^ u32[:, 2].astype(np.uint64)
    )
    _, first_idx, inv = np.unique(h64, return_index=True, return_inverse=True)
    verts = v_flat[first_idx].astype(np.float64)
    faces = inv.reshape(-1, 3)

    e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    _, uidx = np.unique((e0.astype(np.int64) << np.int64(32)) | e1.astype(np.int64), return_index=True)
    src, dst = e0[uidx], e1[uidx]

    deg = np.bincount(src, minlength=len(verts)).astype(np.float64)
    movable = (deg > 0) & (verts[:, 2] > pin_z_below)
    inv_deg = np.zeros_like(deg)
    inv_deg[movable] = 1.0 / deg[movable]

    for _ in range(iterations):
        for weight in (lam, mu):
            nb_sum = np.zeros_like(verts)
            np.add.at(nb_sum, src, verts[dst])
            lap = nb_sum * inv_deg[:, None] - verts
            verts[movable] += weight * lap[movable]

    out = records.copy()
    v_new = verts[faces]
    out["v"] = v_new.astype(np.float32)
    n = np.cross(v_new[:, 1] - v_new[:, 0], v_new[:, 2] - v_new[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    out["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 1e-12).astype(np.float32)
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
    """Build a smooth, leg-tucked underbelly pedestal for a normalized sculpture grounded at `z = 0`."""
    v = unique_verts.astype(np.float64) if unique_verts is not None else sculpt_records["v"].reshape(-1, 3).astype(np.float64)
    if len(v) == 0:
        return m3d.Manifold()
    vmin, vmax = v.min(axis=0), v.max(axis=0)
    if vmax[2] < 10.0:
        return m3d.Manifold()

    pad = FILLER_RECESS_MM + 5.0 * pitch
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
    roof_idx = np.where(solid_above, np.arange(nz_above, dtype=np.int32)[None, None, :], -1).max(axis=2)

    ankle_res = _compute_filleted_ankle_sdf(solid_above, xs, ys, pitch)
    if ankle_res is None:
        return m3d.Manifold()
    d_hull_full, active_hull = ankle_res

    k_top = min(nz_above, max(4, int(math.ceil((FILLER_BAND_FRAC * vmax[2]) / pitch))))
    gx_idx = np.where(active_hull.any(axis=1))[0]
    gy_idx = np.where(active_hull.any(axis=0))[0]
    m_vox = max(5, int(math.ceil((FILLER_RECESS_MM + 3.0) / pitch)))
    ix0, ix1 = max(0, int(gx_idx[0]) - m_vox), min(shape[0], int(gx_idx[-1]) + m_vox + 1)
    iy0, iy1 = max(0, int(gy_idx[0]) - m_vox), min(shape[1], int(gy_idx[-1]) + m_vox + 1)
    kz_edt = min(nz_above, k_top + m_vox + 2)

    sub_solid = solid_above[ix0:ix1, iy0:iy1, :kz_edt]
    sub_padded = np.concatenate([np.repeat(sub_solid[:, :, :1], m_vox, axis=2), sub_solid], axis=2)
    dist3d = ndi.distance_transform_edt(sub_padded) * pitch

    sil_xy = solid_above[ix0:ix1, iy0:iy1, :].any(axis=2)
    d_sil_2d = (ndi.distance_transform_edt(sil_xy) - ndi.distance_transform_edt(~sil_xy)) * pitch - FILLER_RECESS_MM
    d_hull_2d = np.minimum(d_hull_full[ix0:ix1, iy0:iy1], d_sil_2d)

    roof_min_mm = ndi.minimum_filter(roof_idx, size=5).astype(np.float64) * pitch
    roof_smooth_mm = ndi.gaussian_filter(roof_min_mm, sigma=1.5) - 2.2
    roof_strict_mm = roof_min_mm - 2.0

    d_seed = np.minimum(dist3d[:, :, m_vox : m_vox + k_top] - FILLER_RECESS_MM, d_hull_2d[:, :, None])
    d_shadow = d_seed.copy()
    step_decay = math.tan(math.radians(FILLER_DRAFT_DEG)) * pitch
    for k in range(k_top - 2, -1, -1):
        d_shadow[:, :, k] = np.maximum(d_shadow[:, :, k], d_shadow[:, :, k + 1] - step_decay)

    z_vals = np.arange(k_top, dtype=np.float64)[None, None, :] * pitch
    d_roof = roof_smooth_mm[ix0:ix1, iy0:iy1, None] - z_vals
    d_roof_strict = roof_strict_mm[ix0:ix1, iy0:iy1, None] - z_vals

    sdf_above = np.minimum(np.minimum(d_shadow, d_hull_2d[:, :, None]), d_roof)
    sdf_above = ndi.gaussian_filter(sdf_above, sigma=(1.8, 1.8, 1.8))
    sdf_above = np.minimum(sdf_above, np.minimum(d_sil_2d[:, :, None], d_roof_strict))

    filler_mask = sdf_above > 0.0
    f_labels, f_ncomp = ndi.label(filler_mask)
    if f_ncomp >= 1:
        grounded_ids = np.unique(f_labels[:, :, 0])
        grounded_ids = grounded_ids[grounded_ids > 0]
        ungrounded = (f_labels > 0) & (~np.isin(f_labels, grounded_ids))
        if np.any(ungrounded):
            sdf_above = np.where(ungrounded, -np.abs(sdf_above) - pitch, sdf_above)
            filler_mask = sdf_above > 0.0
    if int(filler_mask.sum()) < MIN_FILLER_VOXELS:
        return m3d.Manifold()

    sdf_full = np.full((ix1 - ix0, iy1 - iy0, z0 + k_top + 4), -10.0, dtype=np.float64)
    sdf_full[:, :, z0 : z0 + k_top] = sdf_above
    sdf_full[:, :, 1:z0] = sdf_above[:, :, :1]

    sdf_pad = np.pad(sdf_full, 2, constant_values=-10.0)
    sdf_pad[0, :, :] = sdf_pad[-1, :, :] = sdf_pad[:, 0, :] = sdf_pad[:, -1, :] = -10.0
    sdf_pad[:, :, 0] = sdf_pad[:, :, -1] = -10.0
    sub_origin = origin + np.array([ix0 - 2, iy0 - 2, -2], dtype=np.float64) * pitch
    inside = remove_checkerboards_fn(sdf_pad > 0.0)
    rec = surface_nets_fn(inside, sdf_pad, sub_origin, pitch, False)
    return repair_manifold_fn(_taubin_smooth_records(rec)) if len(rec) else m3d.Manifold()


def compute_central_roof_z_mm(man_sculpt: m3d.Manifold, radius_mm: float = 15.0) -> float | None:
    """Exact 3D roof height of `man_sculpt` inside `R <= radius_mm` (works across coarse triangles)."""
    if man_sculpt.num_tri() == 0:
        return None
    probe = m3d.Manifold.cylinder(height=600.0, radius_low=radius_mm, radius_high=radius_mm, circular_segments=24)
    clipped = man_sculpt ^ probe
    if clipped.num_tri() == 0:
        return None
    vp = np.asarray(clipped.to_mesh().vert_properties)
    return float(vp[:, 2].max()) if len(vp) > 0 else None


def build_seal_collar(
    seal_top_mm: float,
    wall_thickness_mm: float = 2.0,
    include_bevel: bool = True,
    max_bevel_z_mm: float | None = None,
) -> m3d.Manifold:
    """Build the basal base-hole collar plus optional ~50° self-supporting bevel above the base shelf."""
    if seal_top_mm <= 0.05:
        return m3d.Manifold()
    r_bot = max(
        SEAL_RADIUS_MM,
        BASE_HOLE_RADIUS_MM + 1.0 + wall_thickness_mm * math.hypot(1.0, COLLAR_TAPER_SLOPE) + 0.55,
    )
    rise = COLLAR_SHELF_RISE_MM if include_bevel else 0.0
    collar_top_z = seal_top_mm + rise
    base_disc = m3d.Manifold.cylinder(
        height=collar_top_z + 0.2,
        radius_low=r_bot,
        radius_high=r_bot,
        circular_segments=256,
    ).translate([0.0, 0.0, -0.2])
    if not include_bevel:
        return base_disc

    max_h = (r_bot - COLLAR_TOP_RADIUS_MM) / COLLAR_TAPER_SLOPE
    if max_bevel_z_mm is not None:
        max_h = min(max_h, max(0.0, float(max_bevel_z_mm) - collar_top_z))
    if max_h <= 0.25:
        return base_disc
    r_top = max(COLLAR_TOP_RADIUS_MM, r_bot - COLLAR_TAPER_SLOPE * max_h)
    bevel = m3d.Manifold.cylinder(
        height=max_h + 0.1,
        radius_low=r_bot,
        radius_high=r_top,
        circular_segments=256,
    ).translate([0.0, 0.0, collar_top_z - 0.1])
    return base_disc + bevel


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
    "BASE_STOP_LAND_RADIUS_MM",
    "COLLAR_TAPER_SLOPE",
    "COLLAR_TOP_RADIUS_MM",
    "DEFAULT_BASE_TOP_Z_MM",
    "FILLER_PITCH_MM",
    "MAX_ADAPTIVE_VOXELS",
    "MIN_THROAT_AREA_MM2",
    "PAW_MEC_HEIGHT_FRAC",
    "PAW_SHELF_RATIO",
    "SEAL_RADIUS_MM",
    "build_adaptive_filler_manifold",
    "build_seal_collar",
    "compute_central_roof_z_mm",
    "compute_paw_symmetry_transform",
    "keep_largest_mesh_component",
    "min_enclosing_circle",
]
