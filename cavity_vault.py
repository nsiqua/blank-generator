"""Smooth, self-supporting (>=45 deg gothic-vaulted) internal ash cavity builder and usable volume math.

Eliminates:
1. Shallow internal roof overhangs (`< 45 deg` from horizontal) inside skulls, necks, and elongated dog backs
   so slicers (`Bambu Studio` with `tree(auto)` at `15-30 deg`) never grow support trees up through the base hole.
2. Voxel stair-stepping ("bumpy" internal walls) via continuous-float SDF Gaussian filtering (`sigma = 1.45`)
   combined with volume-preserving Taubin (`lambda = 0.50, mu = -0.53`) surface fairing.
"""
from __future__ import annotations

import math
from typing import Callable

import manifold3d as m3d
import numpy as np
import scipy.ndimage as ndi

from adaptive_filler import _taubin_smooth_records

DEFAULT_ROOF_ANGLE_DEG = 46.0      # pre-smoothing cone angle so post-fairing cavity roof stays >= 45 deg
APEX_BRIDGE_RADIUS_MM = 0.25       # <= 0.5 mm self-bridging gothic arch spine crest (~1 filament width)
CAVITY_GAUSSIAN_SIGMA = 1.35       # smooths side walls BEFORE vaulting so the 50-deg roof crest is never blunted
POST_VAULT_SIGMA = 0.45            # subtle post-vault voxel anti-aliasing without flattening roof peaks
CAVITY_TAUBIN_ITERS = 10           # volume-preserving Taubin surface fairing iterations
WALL_SMOOTH_SLACK_MM = 0.25        # max local inward/outward slack so wall thickness stays >= wall - 0.25 mm

# Exact geometry of upgraded `Base with Screw2.stl` + screwed-in `Bolt Flat (fixed).stl` lid
LID_SEAT_TOP_Z_MM = 9.26           # grounded Z of screwed-in Lid's flat inner top face (stops at z_bot=0.48 mm)
BASE_BEVEL_START_Z_MM = 8.52       # grounded Z where 45-deg internal stop bevel begins at R = 32.88 mm
BASE_BEVEL_ROOT_R_MM = 32.88       # outer thread root radius at `BASE_BEVEL_START_Z_MM`
BASE_STOP_RADIUS_MM = 29.78        # shortened stop-ring inner radius (2.53 mm radial overlap on R=32.31 Lid)
BASE_LAND_LO_Z_MM = 11.62          # lower Z of cylindrical stop land
BASE_LAND_HI_Z_MM = 11.66          # upper Z of cylindrical stop land


def _clear_border_3d(arr: np.ndarray, val: float | bool) -> None:
    arr[0, :, :] = arr[-1, :, :] = val
    arr[:, 0, :] = arr[:, -1, :] = val
    arr[:, :, 0] = arr[:, :, -1] = val


def sculpt_vaulted_cavity_sdf(
    s_raw_sub: np.ndarray,
    kz_floor_sub: int,
    voxel_pitch_mm: float,
    min_roof_angle_deg: float = DEFAULT_ROOF_ANGLE_DEG,
    apex_bridge_radius_mm: float = APEX_BRIDGE_RADIUS_MM,
) -> np.ndarray:
    """Propagate a continuous-float self-supporting gothic arch envelope from cavity peaks down to `kz_floor_sub`."""
    nx, ny, nz = s_raw_sub.shape
    dr = voxel_pitch_mm / math.tan(math.radians(min_roof_angle_deg))

    r_k = 3
    offs = np.arange(-r_k, r_k + 1, dtype=np.float64)
    dx, dy = np.meshgrid(offs, offs, indexing="ij")
    cone_kernel = dr - np.hypot(dx, dy) * voxel_pitch_mm

    struct2d = ndi.generate_binary_structure(2, 2)
    s_vault = s_raw_sub.copy()
    s_prev = np.full((nx, ny), -1e4, dtype=np.float64)

    for k in range(nz - 2, max(0, kz_floor_sub) - 1, -1):
        raw_k = s_raw_sub[:, :, k]
        pos_k = raw_k > 0.0
        if not np.any(pos_k):
            s_prev.fill(-1e4)
            s_vault[:, :, k] = raw_k
            continue

        s_cone = ndi.grey_dilation(s_prev, structure=cone_kernel)
        newly_exposed = pos_k & (s_raw_sub[:, :, k + 1] <= 0.0) & (s_cone <= 0.0)
        if np.any(newly_exposed):
            edt_k = ndi.distance_transform_edt(pos_k) * voxel_pitch_mm
            max_nb = ndi.maximum_filter(edt_k, size=3)
            labels_k, n_ck = ndi.label(pos_k, structure=struct2d)
            seed_mask = np.zeros_like(pos_k)
            far_from_cone_cached: np.ndarray | None = None
            for cid in range(1, n_ck + 1):
                comp = labels_k == cid
                if not np.any(comp & newly_exposed):
                    continue
                comp_max = float(edt_k[comp].max())
                if not np.any(comp & (s_cone > 0.0)):
                    seed_mask |= comp & (edt_k >= max(0.30 * voxel_pitch_mm, comp_max - apex_bridge_radius_mm))
                else:
                    ridge = comp & (edt_k >= max_nb - 0.12 * voxel_pitch_mm) & (edt_k >= min(comp_max - 0.5, 5.0))
                    if np.any(ridge):
                        if far_from_cone_cached is None:
                            far_from_cone_cached = ndi.distance_transform_edt(~(s_cone > 0.0)) * voxel_pitch_mm > 5.5
                        seed_mask |= ridge & far_from_cone_cached

            if np.any(seed_mask):
                s_seed = (
                    ndi.distance_transform_edt(seed_mask) - ndi.distance_transform_edt(~seed_mask)
                ) * voxel_pitch_mm + 0.35 * apex_bridge_radius_mm
                s_cone = np.maximum(s_cone, s_seed)

        cur = np.minimum(raw_k, s_cone)
        if (nz - k) % 8 == 0 and np.any(cur > 0.0):
            ins = cur > 0.0
            re_sdf = (ndi.distance_transform_edt(ins) - ndi.distance_transform_edt(~ins) - 0.5) * voxel_pitch_mm
            cur = np.where(np.abs(cur) < 1.5 * voxel_pitch_mm, cur, re_sdf)

        s_vault[:, :, k] = cur
        s_prev = cur

    return s_vault


def build_smooth_vaulted_cavity_manifold(
    kept_mask: np.ndarray,
    dist_mm: np.ndarray,
    z0_idx: int,
    seal_top_mm: float,
    wall_thickness_mm: float,
    origin: np.ndarray,
    voxel_pitch_mm: float,
    remove_checkerboards_fn: Callable[[np.ndarray], np.ndarray],
    surface_nets_fn: Callable[..., np.ndarray],
    repair_manifold_fn: Callable[[np.ndarray], m3d.Manifold],
    vault_roof: bool = True,
) -> m3d.Manifold:
    """Build a smooth, self-supporting 2-manifold cavity plug extending cleanly below `z = 0`."""
    if not np.any(kept_mask):
        return m3d.Manifold()

    kept_closed = kept_mask.copy()
    z_throat_slice = min(z0_idx + 1, kept_mask.shape[2] - 1)
    kept_closed[:, :, 1 : z_throat_slice + 1] = kept_mask[:, :, z_throat_slice : z_throat_slice + 1]
    _clear_border_3d(kept_closed, False)

    ax_x = np.where(kept_closed.any(axis=(1, 2)))[0]
    ax_y = np.where(kept_closed.any(axis=(0, 2)))[0]
    ax_z = np.where(kept_closed.any(axis=(0, 1)))[0]
    if len(ax_x) == 0 or len(ax_y) == 0 or len(ax_z) == 0:
        return m3d.Manifold()

    x0, x1 = max(0, int(ax_x[0]) - 6), min(kept_closed.shape[0], int(ax_x[-1]) + 7)
    y0, y1 = max(0, int(ax_y[0]) - 6), min(kept_closed.shape[1], int(ax_y[-1]) + 7)
    z0, z1 = max(0, int(ax_z[0]) - 6), min(kept_closed.shape[2], int(ax_z[-1]) + 7)

    sub_kept = kept_closed[x0:x1, y0:y1, z0:z1]
    sub_dist = dist_mm[x0:x1, y0:y1, z0:z1] - wall_thickness_mm
    neg_edt = -ndi.distance_transform_edt(~sub_kept) * voxel_pitch_mm
    s_raw_sub = np.where(sub_kept, np.maximum(0.05 * voxel_pitch_mm, sub_dist), neg_edt)

    z_ref_sub = max(1, z_throat_slice - z0)
    # Replicate the throat cross-section all the way down to z=0 BEFORE Gaussian smoothing
    # so the -10 border never pulls the bottom throat inward!
    s_raw_sub[:, :, : z_ref_sub + 1] = s_raw_sub[:, :, z_ref_sub : z_ref_sub + 1]
    s_raw_sub[0, :, :] = s_raw_sub[-1, :, :] = -10.0
    s_raw_sub[:, 0, :] = s_raw_sub[:, -1, :] = -10.0
    s_raw_sub[:, :, -1] = -10.0

    # Smooth raw cavity SDF FIRST so lower/side walls are bump-free without blunting the sharp vault crest later
    s_base = ndi.gaussian_filter(s_raw_sub, sigma=CAVITY_GAUSSIAN_SIGMA)
    s_base = np.minimum(s_base, s_raw_sub + WALL_SMOOTH_SLACK_MM)
    s_base[:, :, : z_ref_sub + 1] = s_base[:, :, z_ref_sub : z_ref_sub + 1]
    _clear_border_3d(s_base, -10.0)
    _clear_border_3d(s_raw_sub, -10.0)

    if vault_roof:
        kz_floor_sub = max(1, z0_idx + int(round(max(0.0, seal_top_mm) / voxel_pitch_mm)) - z0)
        s_work = sculpt_vaulted_cavity_sdf(s_base, kz_floor_sub, voxel_pitch_mm)
        # Ensure vaulting did not pinch off a tiny isolated upper pocket
        pos_work = s_work > 0.0
        labels3, n3 = ndi.label(pos_work, structure=ndi.generate_binary_structure(3, 1))
        if n3 > 1:
            th_labs = labels3[:, :, min(z_ref_sub, s_work.shape[2] - 1)]
            th_labs = th_labs[th_labs > 0]
            if len(th_labs) > 0:
                main_id = int(np.bincount(th_labs).argmax())
                orphan = (labels3 > 0) & (labels3 != main_id)
                if np.any(orphan):
                    s_work = np.where(orphan, -np.abs(s_work) - voxel_pitch_mm, s_work)
        s_work[:, :, : z_ref_sub + 1] = s_work[:, :, z_ref_sub : z_ref_sub + 1]
        smooth_sdf = ndi.gaussian_filter(s_work, sigma=POST_VAULT_SIGMA)
        smooth_sdf = np.minimum(smooth_sdf, s_raw_sub + WALL_SMOOTH_SLACK_MM)
    else:
        smooth_sdf = s_base

    # Keep throat bottom plug straight below z_ref_sub and seal outer 3D box border
    smooth_sdf[:, :, 1 : z_ref_sub + 1] = smooth_sdf[:, :, z_ref_sub + 1 : z_ref_sub + 2]
    _clear_border_3d(smooth_sdf, -10.0)

    sub_origin = origin + np.array([x0, y0, z0], dtype=np.float64) * voxel_pitch_mm
    inside_smooth = remove_checkerboards_fn(smooth_sdf > 0.0)
    cav_rec = surface_nets_fn(inside_smooth, smooth_sdf, sub_origin, voxel_pitch_mm, False)
    if len(cav_rec) == 0:
        return m3d.Manifold()
    cav_rec = _taubin_smooth_records(
        cav_rec,
        iterations=CAVITY_TAUBIN_ITERS,
        lam=0.50,
        mu=-0.53,
        pin_z_below=0.25,
    )
    return repair_manifold_fn(cav_rec).as_original()


def base_inner_radius_at_grounded_z(z_g: float) -> float:
    """Analytical inner radius of upgraded `Base with Screw2.stl` above `LID_SEAT_TOP_Z_MM`."""
    if z_g <= BASE_LAND_LO_Z_MM:
        return max(BASE_STOP_RADIUS_MM, BASE_BEVEL_ROOT_R_MM - max(0.0, z_g - BASE_BEVEL_START_Z_MM))
    if z_g <= BASE_LAND_HI_Z_MM:
        return BASE_STOP_RADIUS_MM
    return BASE_STOP_RADIUS_MM + (z_g - BASE_LAND_HI_Z_MM)


def compute_net_base_headspace_ml(
    z_sink_mm: float,
    base_top_z_mm: float,
    body_throat_radius_mm: float,
    has_real_base: bool = True,
) -> float:
    """Net usable ash volume delta (mL, unscaled) contributed by the real base below/around the body throat.

    The body chamber volume is measured strictly above `z_sink_mm`, where its 45-deg throat cone has radius
    `r_body(z) = body_throat_radius_mm + (base_top_z_mm - z)`. Once assembled with the upgraded base and
    the screwed-in lid, the true usable ash space additionally:
    - gains the open base bore between the lid's top face (`LID_SEAT_TOP_Z_MM = 9.26 mm`) and `z_sink_mm`, and
    - loses the thin annulus where the base's beveled stop-ring sits inside the body's throat cone.
    """
    if not has_real_base or base_top_z_mm <= LID_SEAT_TOP_Z_MM + 0.05:
        return 0.0
    z_sink = float(z_sink_mm)
    z_top = float(base_top_z_mm)
    r_thr = float(body_throat_radius_mm)

    zs_lo = np.linspace(LID_SEAT_TOP_Z_MM, max(LID_SEAT_TOP_Z_MM, z_sink), 49, dtype=np.float64)
    r_lo = np.array([base_inner_radius_at_grounded_z(float(z)) for z in zs_lo], dtype=np.float64)
    gained_mm3 = float(np.trapezoid(math.pi * r_lo ** 2, zs_lo)) if z_sink > LID_SEAT_TOP_Z_MM else 0.0

    lost_mm3 = 0.0
    if z_top > z_sink:
        zs_hi = np.linspace(z_sink, z_top, 49, dtype=np.float64)
        r_body = r_thr + (z_top - zs_hi)
        r_base = np.array([base_inner_radius_at_grounded_z(float(z)) for z in zs_hi], dtype=np.float64)
        lost_area = math.pi * (r_body ** 2 - np.minimum(r_base, r_body) ** 2)
        lost_mm3 = float(np.trapezoid(lost_area, zs_hi))
    return (gained_mm3 - lost_mm3) / 1000.0
