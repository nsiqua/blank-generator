"""3D Voxelization, Euclidean Distance Transform Hollowing, and Manifold CSG Extraction."""
from __future__ import annotations

import math
from typing import Any

import manifold3d as m3d
import numpy as np
import scipy.ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from adaptive_filler import (
    BASE_HOLE_RADIUS_MM,
    MIN_THROAT_AREA_MM2,
    build_adaptive_filler_manifold,
    build_seal_collar,
    compute_central_roof_z_mm,
    keep_largest_mesh_component,
)
from cavity_vault import build_smooth_vaulted_cavity_manifold

STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
MAX_VOXELS = 20_000_000
VALID_FILLER_MODES = ("adaptive", "frustum")


class HollowingError(ValueError):
    """Raised when hollowing parameters or input geometry are invalid."""


def recompute_normals(records: np.ndarray) -> np.ndarray:
    """Return a copy of STL records with recomputed outward unit face normals."""
    out = records.copy()
    if len(out) == 0:
        return out
    v = out["v"]
    e1 = (v[:, 1] - v[:, 0]).astype(np.float64)
    e2 = (v[:, 2] - v[:, 0]).astype(np.float64)
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    out["n"] = np.divide(n, ln, out=np.zeros_like(n), where=ln > 1e-12).astype(np.float32)
    return out


def _dedup_float32_vertices(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate `(N, 3)` float32 vertices via 64-bit integer hash (`4x` faster than 12-byte void)."""
    v_c = np.ascontiguousarray(verts, dtype=np.float32)
    u32 = v_c.view(np.uint32)
    h64 = (
        (u32[:, 0].astype(np.uint64) * np.uint64(0x9E3779B185EBCA87))
        ^ (u32[:, 1].astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F))
        ^ u32[:, 2].astype(np.uint64)
    )
    _, first_idx, inv = np.unique(h64, return_index=True, return_inverse=True)
    return v_c[first_idx], inv


def _hash_sorted_faces(f: np.ndarray) -> np.ndarray:
    f_s = np.sort(f, axis=1).astype(np.uint64)
    return (
        (f_s[:, 0] * np.uint64(0x9E3779B185EBCA87))
        ^ (f_s[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F))
        ^ (f_s[:, 2] * np.uint64(0x165667B19E3779F9))
    )


def _repair_component_faces(f_in: np.ndarray) -> np.ndarray:
    """Remove zero-volume folded duplicate fins and flip locally inverted triangles using 64-bit keys."""
    f = f_in.astype(np.int64).copy()
    if len(f) == 0:
        return f

    e_u = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    ev64 = (np.minimum(e_u[:, 0], e_u[:, 1]).astype(np.uint64) << np.uint64(32)) | np.maximum(e_u[:, 0], e_u[:, 1]).astype(np.uint64)
    _, e_inv, e_counts = np.unique(ev64, return_inverse=True, return_counts=True)

    _, f_inv, f_counts = np.unique(_hash_sorted_faces(f), return_inverse=True, return_counts=True)
    dup_f_mask = f_counts[f_inv] > 1
    if np.any(dup_f_mask):
        e_per_f = e_inv.reshape(3, len(f))
        drop = np.zeros(len(f), dtype=bool)
        for idx in np.where(dup_f_mask)[0]:
            if (e_counts[e_per_f[:, idx]] == 2).sum() >= 2:
                drop[idx] = True
        f = f[~drop]

    prev_flipped = len(f) + 1
    for _ in range(8):
        if len(f) == 0:
            break
        he0 = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]).astype(np.uint64)
        he1 = np.concatenate([f[:, 1], f[:, 2], f[:, 0]]).astype(np.uint64)
        hev64 = (he0 << np.uint64(32)) | he1
        _, he_inv, he_counts = np.unique(hev64, return_inverse=True, return_counts=True)
        bad_cnt = (he_counts[he_inv] > 1).reshape(3, len(f)).T.sum(axis=1)
        flip_mask = bad_cnt >= 2
        n_flip = int(flip_mask.sum())
        if n_flip == 0 or n_flip >= prev_flipped:
            break
        prev_flipped = n_flip
        f[flip_mask] = f[flip_mask][:, [0, 2, 1]]
    return f


def repair_records_to_manifold(records: np.ndarray) -> m3d.Manifold:
    """Convert STL triangle records into a watertight 2-manifold (`m3d.Manifold`)."""
    v_flat = np.ascontiguousarray(records["v"].reshape(-1, 3), dtype=np.float32)
    if len(v_flat) == 0:
        return m3d.Manifold()
    verts, inv = _dedup_float32_vertices(v_flat)
    faces = inv.reshape(-1, 3).astype(np.uint32)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[valid]
    if len(faces) == 0:
        return m3d.Manifold()

    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adj = coo_matrix(
        (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
        shape=(len(verts), len(verts)),
    )
    n_comp, v_labels = connected_components(adj, directed=False)
    f_labels = v_labels[faces[:, 0]]

    comp_manifolds: list[m3d.Manifold] = []
    for cid in range(n_comp):
        f_sub = faces if n_comp == 1 else faces[f_labels == cid]
        if len(f_sub) < 4:
            continue
        mesh = m3d.Mesh(vert_properties=verts, tri_verts=np.ascontiguousarray(f_sub, dtype=np.uint32))
        man = m3d.Manifold(mesh)
        if man.status() != m3d.Error.NoError:
            f_rep = _repair_component_faces(f_sub)
            mesh = m3d.Mesh(vert_properties=verts, tri_verts=np.ascontiguousarray(f_rep, dtype=np.uint32))
            mesh.merge()
            man = m3d.Manifold(mesh)
        if man.status() == m3d.Error.NoError and man.num_tri() > 0:
            comp_manifolds.append(man)

    if not comp_manifolds:
        return m3d.Manifold()
    if len(comp_manifolds) == 1:
        return comp_manifolds[0]
    return m3d.Manifold.batch_boolean(comp_manifolds, m3d.OpType.Add)


def _manifold_to_records_and_verts(man: m3d.Manifold) -> tuple[np.ndarray, np.ndarray]:
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    rec = np.zeros(len(faces), dtype=STL_DTYPE)
    if len(faces) > 0:
        rec["v"] = verts[faces]
    return rec, verts


def _manifold_to_stl_records(man: m3d.Manifold, compute_normals: bool = True) -> np.ndarray:
    rec, _ = _manifold_to_records_and_verts(man)
    return recompute_normals(rec) if (compute_normals and len(rec) > 0) else rec


def _rasterize_triangles_to_grid(
    tris: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    shape: tuple[int, int, int],
    unique_verts: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize triangle surfaces onto a boolean 3D grid without pinholes."""
    grid = np.zeros(shape, dtype=bool)
    grid_flat = grid.ravel()
    nx, ny, nz = shape
    ny_nz = ny * nz
    inv_pitch = 1.0 / pitch

    def _mark(pts: np.ndarray) -> None:
        idx = np.floor((pts - origin) * inv_pitch + 0.5).astype(np.int64)
        valid = (
            (idx[:, 0] >= 0) & (idx[:, 0] < nx) &
            (idx[:, 1] >= 0) & (idx[:, 1] < ny) &
            (idx[:, 2] >= 0) & (idx[:, 2] < nz)
        )
        if np.all(valid):
            grid_flat[idx[:, 0] * ny_nz + idx[:, 1] * nz + idx[:, 2]] = True
        else:
            v_idx = idx[valid]
            grid_flat[v_idx[:, 0] * ny_nz + v_idx[:, 1] * nz + v_idx[:, 2]] = True

    _mark(unique_verts if unique_verts is not None else tris.reshape(-1, 3))
    _mark(tris.mean(axis=1))

    thresh = pitch * 0.45
    thresh_sq = thresh * thresh
    d01 = tris[:, 1] - tris[:, 0]
    d12 = tris[:, 2] - tris[:, 1]
    d20 = tris[:, 0] - tris[:, 2]
    max_sq = np.maximum(
        d01[:, 0] * d01[:, 0] + d01[:, 1] * d01[:, 1] + d01[:, 2] * d01[:, 2],
        np.maximum(
            d12[:, 0] * d12[:, 0] + d12[:, 1] * d12[:, 1] + d12[:, 2] * d12[:, 2],
            d20[:, 0] * d20[:, 0] + d20[:, 1] * d20[:, 1] + d20[:, 2] * d20[:, 2],
        ),
    )
    large_mask = max_sq > thresh_sq
    if np.any(large_mask):
        large_tris = tris[large_mask]
        large_divs = np.clip(np.ceil(np.sqrt(max_sq[large_mask]) / thresh).astype(np.int64), 2, 80)
        for k in np.unique(large_divs):
            bucket = large_tris[large_divs == k]
            ii, jj = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
            mask_ij = (ii + jj) <= k
            u = (ii[mask_ij] / k).astype(np.float32)
            w = (jj[mask_ij] / k).astype(np.float32)
            t = (1.0 - u - w).astype(np.float32)
            pts = (
                bucket[:, 0:1, :] * t[None, :, None]
                + bucket[:, 1:2, :] * u[None, :, None]
                + bucket[:, 2:3, :] * w[None, :, None]
            ).reshape(-1, 3)
            _mark(pts)
    return grid


def _compute_dual_vertices(
    coords: np.ndarray,
    inside: np.ndarray,
    sdf: np.ndarray,
    origin: np.ndarray,
    pitch: float,
) -> np.ndarray:
    """Compute zero-crossing-projected Naive SurfaceNets vertices inside dual cells."""
    ix, iy, iz = coords[:, 0], coords[:, 1], coords[:, 2]
    corner_offsets = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.int64)
    edge_pairs = (
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    c_vals = np.column_stack([sdf[ix + dx, iy + dy, iz + dz] for dx, dy, dz in corner_offsets])
    c_in = np.column_stack([inside[ix + dx, iy + dy, iz + dz] for dx, dy, dz in corner_offsets])

    acc_pos = np.zeros((len(coords), 3), dtype=np.float64)
    acc_cnt = np.zeros((len(coords), 1), dtype=np.float64)
    for a, b in edge_pairs:
        diff = c_in[:, a] != c_in[:, b]
        if not np.any(diff):
            continue
        va, vb = c_vals[diff, a], c_vals[diff, b]
        denom = va - vb
        alpha = np.clip(np.where(np.abs(denom) > 1e-9, va / denom, 0.5), 0.05, 0.95)[:, None]
        acc_pos[diff] += corner_offsets[a][None, :] + alpha * (corner_offsets[b] - corner_offsets[a])[None, :]
        acc_cnt[diff] += 1.0

    local_pos = np.clip(np.where(acc_cnt > 0, acc_pos / np.maximum(acc_cnt, 1.0), 0.5), 0.02, 0.98)
    return ((coords.astype(np.float64) + local_pos) * pitch + origin[None, :]).astype(np.float32)


def _emit_surface_net_faces(
    inside: np.ndarray,
    cell_idx: np.ndarray,
    invert_normals: bool,
) -> np.ndarray | None:
    """Emit quad-split triangles across all sign-changing X/Y/Z voxel edges."""
    faces: list[np.ndarray] = []

    def _emit_quads(
        c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, flip_mask: np.ndarray
    ) -> None:
        if len(c0) == 0:
            return
        q = np.column_stack([c0, c1, c2, c3])
        if invert_normals:
            flip_mask = ~flip_mask
        q[~flip_mask] = q[~flip_mask][:, ::-1]
        faces.append(q[:, [0, 1, 2]])
        faces.append(q[:, [0, 2, 3]])

    ex, ey, ez = np.where(inside[1:-1, 1:-1, :-1] != inside[1:-1, 1:-1, 1:])
    _emit_quads(
        cell_idx[ex, ey, ez], cell_idx[ex + 1, ey, ez],
        cell_idx[ex + 1, ey + 1, ez], cell_idx[ex, ey + 1, ez],
        inside[1:-1, 1:-1, :-1][ex, ey, ez],
    )
    ex, ey, ez = np.where(inside[1:-1, :-1, 1:-1] != inside[1:-1, 1:, 1:-1])
    _emit_quads(
        cell_idx[ex, ey, ez], cell_idx[ex, ey, ez + 1],
        cell_idx[ex + 1, ey, ez + 1], cell_idx[ex + 1, ey, ez],
        inside[1:-1, :-1, 1:-1][ex, ey, ez],
    )
    ex, ey, ez = np.where(inside[:-1, 1:-1, 1:-1] != inside[1:, 1:-1, 1:-1])
    _emit_quads(
        cell_idx[ex, ey, ez], cell_idx[ex, ey + 1, ez],
        cell_idx[ex, ey + 1, ez + 1], cell_idx[ex, ey, ez + 1],
        inside[:-1, 1:-1, 1:-1][ex, ey, ez],
    )
    return np.vstack(faces) if faces else None


def _taubin_smooth_mesh(verts: np.ndarray, tris: np.ndarray, iterations: int = 8) -> np.ndarray:
    """Vectorized shrink-free Taubin (lambda/mu) smoothing across mesh edges."""
    if len(verts) == 0 or len(tris) == 0:
        return verts
    out = verts.copy()
    edges = np.vstack([
        tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]],
        tris[:, [1, 0]], tris[:, [2, 1]], tris[:, [0, 2]],
    ])
    deg = np.maximum(np.bincount(edges[:, 0], minlength=len(out)).astype(np.float32)[:, None], 1.0)
    src, dst = edges[:, 0], edges[:, 1]
    for _ in range(iterations):
        for lam in (0.45, -0.47):
            nb_sum = np.column_stack([
                np.bincount(src, weights=out[dst, i], minlength=len(out)) for i in range(3)
            ]).astype(np.float32)
            out = out + lam * (nb_sum / deg - out)
    return out


def extract_surface_nets(
    inside: np.ndarray,
    sdf: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    invert_normals: bool = False,
) -> np.ndarray:
    """Vectorized Naive SurfaceNets iso-surface extractor with Taubin fairing."""
    corner_sum = (
        inside[:-1, :-1, :-1].astype(np.int8) + inside[1:, :-1, :-1]
        + inside[:-1, 1:, :-1] + inside[1:, 1:, :-1]
        + inside[:-1, :-1, 1:] + inside[1:, :-1, 1:]
        + inside[:-1, 1:, 1:] + inside[1:, 1:, 1:]
    )
    active = (corner_sum > 0) & (corner_sum < 8)
    coords = np.argwhere(active)
    if len(coords) == 0:
        return np.zeros(0, dtype=STL_DTYPE)

    cell_idx = np.full(active.shape, -1, dtype=np.int32)
    cell_idx[active] = np.arange(len(coords), dtype=np.int32)
    verts = _compute_dual_vertices(coords, inside, sdf, origin, pitch)
    tris = _emit_surface_net_faces(inside, cell_idx, invert_normals)
    if tris is None:
        return np.zeros(0, dtype=STL_DTYPE)

    verts = _taubin_smooth_mesh(verts, tris)
    rec = np.zeros(len(tris), dtype=STL_DTYPE)
    rec["v"] = verts[tris]
    return recompute_normals(rec)


def _validate_hollow_params(
    wall_thickness_mm: float,
    filler_bottom_diam_mm: float,
    filler_top_diam_mm: float,
    filler_height_mm: float,
    throat_diam_mm: float,
    voxel_pitch_mm: float,
    filler_mode: str = "adaptive",
) -> None:
    if not (0.8 <= wall_thickness_mm <= 8.0):
        raise HollowingError("Wall thickness must be between 0.8 mm and 8.0 mm.")
    if not (0.35 <= voxel_pitch_mm <= 2.5):
        raise HollowingError("Voxel pitch must be between 0.35 mm and 2.5 mm.")
    if filler_mode not in VALID_FILLER_MODES:
        raise HollowingError(f"Filler mode must be one of {VALID_FILLER_MODES}.")
    if not (20.0 <= filler_bottom_diam_mm <= 120.0):
        raise HollowingError("Filler bottom diameter must be between 20 mm and 120 mm.")
    if not (10.0 <= filler_top_diam_mm <= 100.0):
        raise HollowingError("Filler top diameter must be between 10 mm and 100 mm.")
    if not (10.0 <= filler_height_mm <= 120.0):
        raise HollowingError("Filler height must be between 10 mm and 120 mm.")
    if not (20.0 <= throat_diam_mm <= 90.0):
        raise HollowingError("Throat diameter must be between 20 mm and 90 mm.")


def _compute_voxel_grid_spec(
    records: np.ndarray,
    wall_thickness_mm: float,
    r_bot: float,
    filler_height_mm: float,
    voxel_pitch_mm: float,
    include_filler: bool,
    filler_mode: str = "adaptive",
) -> tuple[np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray, int]:
    v_flat = records["v"].reshape(-1, 3)
    vmin, vmax = v_flat.min(axis=0).astype(np.float64), v_flat.max(axis=0).astype(np.float64)
    pad_xy = wall_thickness_mm + 4.0 * voxel_pitch_mm
    expand_frustum = include_filler and filler_mode == "frustum"
    min_xy = np.minimum(vmin[:2], -r_bot if expand_frustum else vmin[:2]) - pad_xy
    max_xy = np.maximum(vmax[:2], r_bot if expand_frustum else vmax[:2]) + pad_xy
    z_lo = -3.0 * voxel_pitch_mm
    z_hi = max(vmax[2], filler_height_mm if expand_frustum else vmax[2]) + pad_xy
    origin = np.array([min_xy[0], min_xy[1], z_lo], dtype=np.float64)
    shape = (
        int(math.ceil((max_xy[0] - min_xy[0]) / voxel_pitch_mm)) + 1,
        int(math.ceil((max_xy[1] - min_xy[1]) / voxel_pitch_mm)) + 1,
        int(math.ceil((z_hi - z_lo) / voxel_pitch_mm)) + 1,
    )
    if shape[0] * shape[1] * shape[2] > MAX_VOXELS:
        raise HollowingError("Voxel grid exceeds maximum memory budget; increase voxel pitch or shrink model.")
    xs = origin[0] + np.arange(shape[0], dtype=np.float64) * voxel_pitch_mm
    ys = origin[1] + np.arange(shape[1], dtype=np.float64) * voxel_pitch_mm
    zs = origin[2] + np.arange(shape[2], dtype=np.float64) * voxel_pitch_mm
    return origin, shape, xs, ys, zs, int(np.searchsorted(zs, 0.0))


def _build_outer_manifold(
    records: np.ndarray,
    include_filler: bool,
    r_bot: float,
    r_top: float,
    filler_height: float,
    filler_mode: str = "adaptive",
    seal_top_mm: float = 0.0,
    wall_thickness_mm: float = 2.0,
) -> m3d.Manifold:
    """Build a watertight 2-manifold union of the sculpture, filler, and contoured basal collar."""
    if filler_mode not in VALID_FILLER_MODES:
        raise HollowingError(f"Filler mode must be one of {VALID_FILLER_MODES}.")
    man_sculpt = repair_records_to_manifold(records)
    if man_sculpt.num_tri() == 0:
        return man_sculpt
    combined = man_sculpt.translate([0.0, 0.0, -0.02])
    max_bevel_z: float | None = None
    has_grounded_filler = False
    if include_filler:
        if filler_mode == "adaptive":
            s_rec, s_uv = _manifold_to_records_and_verts(man_sculpt)
            central_top = compute_central_roof_z_mm(man_sculpt)
            if central_top is not None:
                max_bevel_z = central_top - 3.0
            man_filler = build_adaptive_filler_manifold(
                s_rec,
                voxelize_fn=_voxelize_solid_interior,
                remove_checkerboards_fn=_remove_grid_checkerboards,
                surface_nets_fn=extract_surface_nets,
                repair_manifold_fn=repair_records_to_manifold,
                unique_verts=s_uv,
                max_voxels=MAX_VOXELS,
                error_cls=HollowingError,
            )
            if man_filler.num_tri() > 0:
                combined = combined + man_filler
                has_grounded_filler = True
        else:
            slope = (r_top - r_bot) / max(filler_height, 1e-6)
            z_ext = 0.2
            r_bot_ext = r_bot - slope * z_ext
            man_filler = m3d.Manifold.cylinder(
                height=filler_height + z_ext,
                radius_low=r_bot_ext,
                radius_high=r_top,
                circular_segments=128,
            ).translate([0.0, 0.0, -z_ext])
            combined = combined + man_filler
        if seal_top_mm > 0.05:
            use_bevel = (filler_mode == "adaptive") and has_grounded_filler and (max_bevel_z is not None)
            combined = combined + build_seal_collar(
                seal_top_mm,
                wall_thickness_mm=wall_thickness_mm,
                include_bevel=use_bevel,
                max_bevel_z_mm=max_bevel_z,
            )
    cut_box = m3d.Manifold.cube([600.0, 600.0, 60.0], center=True).translate([0.0, 0.0, -30.0])
    return (combined - cut_box).as_original()


def _voxelize_solid_interior(
    outer_records: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    shape: tuple[int, int, int],
    xs: np.ndarray,
    ys: np.ndarray,
    z0_idx: int,
    unique_verts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize the closed outer shell and extract its strict 3D interior without bridging exterior creases."""
    struct6 = ndi.generate_binary_structure(3, 1)
    surf = _rasterize_triangles_to_grid(outer_records["v"], origin, pitch, shape, unique_verts=unique_verts)
    filled = ndi.binary_erosion(
        ndi.binary_fill_holes(ndi.binary_dilation(surf, structure=struct6), structure=struct6),
        structure=struct6,
    ) | surf
    solid_interior = filled & (~surf)
    solid = filled.copy()
    solid[:, :, :z0_idx] = False
    r2_xy = xs[:, None] ** 2 + ys[None, :] ** 2
    return solid, solid_interior, r2_xy


def _extract_main_cavity_mask(
    solid: np.ndarray,
    solid_interior: np.ndarray,
    r2_xy: np.ndarray,
    zs: np.ndarray,
    z0_idx: int,
    shape: tuple[int, int, int],
    wall_thickness_mm: float,
    r_throat: float,
    voxel_pitch_mm: float,
    seal_top_mm: float = 0.0,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute inward EDT with adaptive bottom throat padding and retain only the main cavity.

    When sealed onto the real base (`seal_top_mm > 0`), the throat widens downward at exactly 45 deg
    (`r_floor(z) = r_throat + (seal_top_mm - z)`) so the body's bottom face rests fully on the base's
    45-deg beveled stop-ring and never forms a flat downward-facing ledge over the base opening.
    """
    pad_z = int(math.ceil(wall_thickness_mm / voxel_pitch_mm)) + 4
    padded_interior = np.zeros((shape[0], shape[1], shape[2] + pad_z), dtype=bool)
    padded_interior[:, :, pad_z:] = solid_interior

    # Verify upper sculpture torso actually overlaps the base opening when a tall sculpture is offset
    if seal_top_mm > 0.05 and float(zs[-1]) > seal_top_mm + 22.0 and np.any(solid_interior):
        z_upper = min(shape[2] - 1, int(np.searchsorted(zs, seal_top_mm + 18.0)))
        upper_over_hole = solid_interior[:, :, z_upper:].any(axis=2) & (r2_xy <= (BASE_HOLE_RADIUS_MM ** 2))
        if float(upper_over_hole.sum()) * (voxel_pitch_mm ** 2) < MIN_THROAT_AREA_MM2:
            raise HollowingError(
                "The sculpture's torso does not align over the base opening enough for a bottom-through chamber. "
                "Try enabling 'Center & Size by Paw Footprint', adjusting Offset X/Y, or increasing Footprint Width."
            )

    z_wide = min(max(z0_idx + 2, int(np.searchsorted(zs, seal_top_mm + 8.0))), shape[2] - 1)
    full_pad_circle = r2_xy <= ((r_throat + wall_thickness_mm) ** 2)
    body_covers_full = bool(np.any(full_pad_circle) and np.all(solid[:, :, z_wide][full_pad_circle]))
    if seal_top_mm <= 0.05:
        eff_r_throat = r_throat
    elif body_covers_full:
        eff_r_throat = max(r_throat, BASE_HOLE_RADIUS_MM + 0.55)
    else:
        eff_r_throat = max(min(r_throat, BASE_HOLE_RADIUS_MM + 1.0), BASE_HOLE_RADIUS_MM + 0.55)

    z_pad_top = min(
        shape[2],
        max(z0_idx + 2, int(np.searchsorted(zs, seal_top_mm + 0.25)) + 1) if seal_top_mm > 0.05 else z0_idx + 2,
    )
    z_pad_ref = min(z0_idx + 1, shape[2] - 1)
    cone_extra = max(0.0, float(seal_top_mm)) if seal_top_mm > 0.05 else 0.0
    pad_r = eff_r_throat + cone_extra + wall_thickness_mm
    throat_pad = solid[:, :, z_pad_ref : z_pad_ref + 1] & (r2_xy[:, :, None] <= (pad_r ** 2))
    padded_interior[:, :, : pad_z + z_pad_top] = throat_pad

    if np.any(padded_interior):
        ax_x = np.where(padded_interior.any(axis=(1, 2)))[0]
        ax_y = np.where(padded_interior.any(axis=(0, 2)))[0]
        ax_z = np.where(padded_interior.any(axis=(0, 1)))[0]
        x0, x1 = max(0, int(ax_x[0]) - 2), min(padded_interior.shape[0], int(ax_x[-1]) + 3)
        y0, y1 = max(0, int(ax_y[0]) - 2), min(padded_interior.shape[1], int(ax_y[-1]) + 3)
        z1 = min(padded_interior.shape[2], int(ax_z[-1]) + 3)
        sub_edt = ndi.distance_transform_edt(padded_interior[x0:x1, y0:y1, :z1]) * voxel_pitch_mm
        dist_mm = np.zeros(shape, dtype=np.float64)
        z_copy_end = max(0, z1 - pad_z)
        if z_copy_end > 0:
            dist_mm[x0:x1, y0:y1, :z_copy_end] = sub_edt[:, :, pad_z:z1]
    else:
        dist_mm = np.zeros(shape, dtype=np.float64)
    dist_mm[:, :, :z0_idx] = -1.0

    cavity_raw = dist_mm >= wall_thickness_mm
    floor_top_mm = max(wall_thickness_mm, seal_top_mm)
    floor_z = (zs >= 0.0) & (zs <= floor_top_mm)
    r_floor = eff_r_throat + np.clip(cone_extra - zs, 0.0, None)
    floor_ok = r2_xy[:, :, None] <= (r_floor[None, None, :] ** 2)
    cavity_raw[:, :, floor_z] &= floor_ok[:, :, floor_z]
    cavity_raw[:, :, :z0_idx] = False

    labels, n_comp = ndi.label(cavity_raw, structure=ndi.generate_binary_structure(3, 1))
    kept_mask = np.zeros_like(cavity_raw)
    isolated_removed = 0
    if n_comp > 0:
        z_throat = min(z0_idx + 1, shape[2] - 1)
        throat_labels = labels[:, :, z_throat][r2_xy <= eff_r_throat ** 2]
        throat_labels = throat_labels[throat_labels > 0]
        if len(throat_labels) == 0:
            raise HollowingError(
                "The chamber has no bottom-through opening over the base hole. "
                "Enable Model Filler or adjust Offset X/Y and Footprint Mode."
            )
        main_label = int(np.bincount(throat_labels).argmax())
        if main_label > 0:
            kept_mask = labels == main_label
            isolated_removed = max(0, int(n_comp - 1))
    return kept_mask, isolated_removed, dist_mm


def _remove_grid_checkerboards(ins: np.ndarray) -> np.ndarray:
    """Eliminate 2x2 diagonal voxel checkerboards so SurfaceNets is strictly 2-manifold."""
    out = ins.copy()
    for _ in range(6):
        c_xy = (out[:-1, :-1, :] == out[1:, 1:, :]) & (out[:-1, 1:, :] == out[1:, :-1, :]) & (out[:-1, :-1, :] != out[:-1, 1:, :])
        c_xz = (out[:-1, :, :-1] == out[1:, :, 1:]) & (out[:-1, :, 1:] == out[1:, :, :-1]) & (out[:-1, :, :-1] != out[:-1, :, 1:])
        c_yz = (out[:, :-1, :-1] == out[:, 1:, 1:]) & (out[:, :-1, 1:] == out[:, 1:, :-1]) & (out[:, :-1, :-1] != out[:, :-1, 1:])
        if not (np.any(c_xy) or np.any(c_xz) or np.any(c_yz)):
            break
        if np.any(c_xy):
            ix, iy, iz = np.where(c_xy)
            out[ix, iy, iz] = out[ix + 1, iy + 1, iz] = out[ix + 1, iy, iz] = out[ix, iy + 1, iz] = False
        if np.any(c_xz):
            ix, iy, iz = np.where(c_xz)
            out[ix, iy, iz] = out[ix + 1, iy, iz + 1] = out[ix + 1, iy, iz] = out[ix, iy, iz + 1] = False
        if np.any(c_yz):
            ix, iy, iz = np.where(c_yz)
            out[ix, iy, iz] = out[ix, iy + 1, iz + 1] = out[ix, iy + 1, iz] = out[ix, iy, iz + 1] = False
    return out


def _clear_3d_border(arr: np.ndarray, val: Any) -> None:
    arr[0, :, :] = arr[-1, :, :] = val
    arr[:, 0, :] = arr[:, -1, :] = val
    arr[:, :, 0] = arr[:, :, -1] = val


def _clean_float32_slivers(
    verts: np.ndarray,
    faces: np.ndarray,
    cav_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weld float32 vertices and collapse float64->float32 rounding slivers using 64-bit keys."""
    u_verts, inv = _dedup_float32_vertices(verts)
    if len(u_verts) == len(verts):
        u_verts = np.ascontiguousarray(verts, dtype=np.float32)
        f = faces.copy()
        valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
        if np.all(valid):
            return u_verts, f, cav_mask.copy()
    else:
        f = inv[faces]
        valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])

    f = f[valid]
    c_mask = cav_mask[valid]

    for _ in range(3):
        if len(f) == 0:
            break
        _, f_inv, f_counts = np.unique(_hash_sorted_faces(f), return_inverse=True, return_counts=True)
        dup = f_counts[f_inv] > 1
        if not np.any(dup):
            break
        e_u = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        ev64 = (np.minimum(e_u[:, 0], e_u[:, 1]).astype(np.uint64) << np.uint64(32)) | np.maximum(e_u[:, 0], e_u[:, 1]).astype(np.uint64)
        _, e_inv, e_counts = np.unique(ev64, return_inverse=True, return_counts=True)
        e_per_f = e_inv.reshape(3, len(f))
        drop = np.zeros(len(f), dtype=bool)
        for gid in np.unique(f_inv[dup]):
            idxs = np.where(f_inv == gid)[0]
            if np.all(e_counts[e_per_f[:, idxs[0]]] >= 4) or (e_counts[e_per_f[:, idxs[0]]] == 2).sum() >= 2:
                drop[idxs] = True
            else:
                drop[idxs[1:]] = True
        f = f[~drop]
        c_mask = c_mask[~drop]
    return u_verts, f, c_mask


def _partition_hollow_manifold(
    man_hollow: m3d.Manifold,
    cav_orig_id: int,
    r_throat_default: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Partition `man_hollow` faces into `outer_records` and `cavity_records` via Manifold `run_original_id`."""
    mesh = man_hollow.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    if len(faces) == 0:
        empty = np.zeros(0, dtype=STL_DTYPE)
        return empty, empty, r_throat_default

    cav_mask = np.zeros(len(faces), dtype=bool)
    run_idx = list(mesh.run_index)
    run_ids = list(mesh.run_original_id)
    for i, oid in enumerate(run_ids):
        if int(oid) == int(cav_orig_id):
            t_start = int(run_idx[i]) // 3
            t_end = int(run_idx[i + 1]) // 3
            cav_mask[t_start:t_end] = True

    u_verts, clean_faces, cav_mask = _clean_float32_slivers(verts, faces, cav_mask)
    clean_faces, cav_mask = keep_largest_mesh_component(u_verts, clean_faces, cav_mask)
    rec = np.zeros(len(clean_faces), dtype=STL_DTYPE)
    rec["v"] = u_verts[clean_faces]
    rec = recompute_normals(rec)

    outer_rec = rec[~cav_mask]
    cavity_rec = rec[cav_mask]
    cv = cavity_rec["v"].reshape(-1, 3)
    bot_cv = cv[cv[:, 2] < 0.35]
    r_cav_bot = float(np.median(np.hypot(bot_cv[:, 0], bot_cv[:, 1]))) if len(bot_cv) > 0 else r_throat_default
    return outer_rec, cavity_rec, r_cav_bot


def hollow_sculpture_with_filler(
    records: np.ndarray,
    wall_thickness_mm: float = 2.0,
    filler_bottom_diam_mm: float = 60.0,
    filler_top_diam_mm: float = 34.12,
    filler_height_mm: float = 50.0,
    throat_diam_mm: float = 55.0,
    voxel_pitch_mm: float = 0.65,
    include_filler: bool = True,
    filler_mode: str = "adaptive",
    seal_top_mm: float = 0.0,
    precomputed_outer: tuple[m3d.Manifold, np.ndarray, np.ndarray | None] | None = None,
    vault_roof: bool = True,
) -> dict[str, Any]:
    """Merge sculpture with adaptive/frustum filler and subtract a smooth, self-supporting bottom-through cavity."""
    _validate_hollow_params(
        wall_thickness_mm, filler_bottom_diam_mm, filler_top_diam_mm,
        filler_height_mm, throat_diam_mm, voxel_pitch_mm, filler_mode=filler_mode,
    )
    r_bot, r_top = filler_bottom_diam_mm * 0.5, filler_top_diam_mm * 0.5
    if include_filler and filler_mode == "frustum":
        r_throat = max(5.0, min(throat_diam_mm * 0.5, r_bot - 1.0))
    else:
        r_throat = max(5.0, throat_diam_mm * 0.5)
    eff_seal_top = float(seal_top_mm) if include_filler else 0.0

    if precomputed_outer is not None:
        man_outer, outer_surf_rec, outer_unique_verts = precomputed_outer
    else:
        man_outer = _build_outer_manifold(
            records, include_filler, r_bot, r_top, filler_height_mm,
            filler_mode=filler_mode, seal_top_mm=eff_seal_top, wall_thickness_mm=wall_thickness_mm,
        )
        if man_outer.num_tri() > 0:
            outer_surf_rec, outer_unique_verts = _manifold_to_records_and_verts(man_outer)
        else:
            outer_surf_rec = records
            outer_unique_verts = None

    origin, shape, xs, ys, zs, z0_idx = _compute_voxel_grid_spec(
        outer_surf_rec, wall_thickness_mm, r_bot, filler_height_mm,
        voxel_pitch_mm, include_filler, filler_mode=filler_mode,
    )
    solid, solid_interior, r2_xy = _voxelize_solid_interior(
        outer_surf_rec, origin, voxel_pitch_mm, shape, xs, ys, z0_idx, unique_verts=outer_unique_verts
    )
    kept_mask, isolated_removed, dist_mm = _extract_main_cavity_mask(
        solid, solid_interior, r2_xy, zs, z0_idx, shape,
        wall_thickness_mm, r_throat, voxel_pitch_mm, seal_top_mm=eff_seal_top,
    )
    man_cav = build_smooth_vaulted_cavity_manifold(
        kept_mask,
        dist_mm,
        z0_idx,
        seal_top_mm=eff_seal_top,
        wall_thickness_mm=wall_thickness_mm,
        origin=origin,
        voxel_pitch_mm=voxel_pitch_mm,
        remove_checkerboards_fn=_remove_grid_checkerboards,
        surface_nets_fn=extract_surface_nets,
        repair_manifold_fn=repair_records_to_manifold,
        vault_roof=vault_roof,
    )

    if man_outer.num_tri() > 0 and man_cav.num_tri() > 0:
        man_hollow = man_outer - man_cav
        outer_records, cavity_rec, r_cav_bot = _partition_hollow_manifold(
            man_hollow, man_cav.original_id(), r_throat
        )
        solid_vol_ml = float(man_outer.volume()) / 1000.0
        wall_vol_ml = float(man_hollow.volume()) / 1000.0
        capacity_ml = max(0.0, solid_vol_ml - wall_vol_ml)
    else:
        outer_records = recompute_normals(outer_surf_rec)
        cavity_rec = np.zeros(0, dtype=STL_DTYPE)
        r_cav_bot = r_throat
        voxel_vol_ml = (voxel_pitch_mm ** 3) / 1000.0
        solid_vol_ml = float(solid.sum()) * voxel_vol_ml
        capacity_ml = float(kept_mask.sum()) * voxel_vol_ml
        wall_vol_ml = max(0.0, solid_vol_ml - capacity_ml)

    return {
        "outer_records": outer_records,
        "cavity_records": cavity_rec,
        "body_records": np.concatenate([outer_records, cavity_rec]),
        "capacity_ml": capacity_ml,
        "solid_volume_ml": solid_vol_ml,
        "wall_volume_ml": wall_vol_ml,
        "kept_cavity_components": 1 if np.any(kept_mask) else 0,
        "isolated_pockets_removed": isolated_removed,
        "throat_radius_mm": r_cav_bot,
        "eff_r_throat_mm": float(r_cav_bot),
    }
