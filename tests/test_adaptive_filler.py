"""Tests for paw-footprint centering, the adaptive underbelly filler, the flush base-hole seal,
the adaptive throat, and Dog catalog discovery."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import manifold3d as m3d
import numpy as np
import scipy.ndimage as ndi

import generator
import hollowing

SEAL_TOP_MM = 11.803 - generator.DEFAULT_Z_SINK_MM  # 1.699 mm: flush with base top shelf


def _to_records(man: m3d.Manifold) -> np.ndarray:
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    rec = np.zeros(len(faces), dtype=generator.STL_DTYPE)
    rec["v"] = verts[faces]
    return hollowing.recompute_normals(rec)


def _make_slim_sloped_dog() -> np.ndarray:
    """Standing slim dog (raw mm): 4 legs, sloped narrow torso (tall chest, low rump), raised head + snout."""
    parts = []
    for x in (-8.0, 8.0):
        for y in (-24.0, 24.0):
            parts.append(m3d.Manifold.cylinder(36.0, 4.0, 3.5, circular_segments=24).translate([x, y, 0.0]))
    chest = m3d.Manifold.sphere(14.0, circular_segments=32).translate([0.0, 22.0, 46.0])
    rump = m3d.Manifold.sphere(10.0, circular_segments=32).translate([0.0, -22.0, 36.0])
    torso = m3d.Manifold.batch_hull([chest, rump])
    head = m3d.Manifold.sphere(10.0, circular_segments=32).translate([0.0, 40.0, 72.0])
    neck = m3d.Manifold.batch_hull([m3d.Manifold.sphere(7.0, 24).translate([0.0, 28.0, 52.0]), head])
    snout = m3d.Manifold.sphere(6.0, circular_segments=24).translate([0.0, 52.0, 70.0])
    dog = m3d.Manifold.batch_boolean(parts + [torso, neck, snout], m3d.OpType.Add)
    return _to_records(dog)


def _voxelize(records: np.ndarray, origin: np.ndarray, pitch: float, shape: tuple[int, int, int]) -> np.ndarray:
    xs = origin[0] + np.arange(shape[0]) * pitch
    ys = origin[1] + np.arange(shape[1]) * pitch
    solid, _, _ = hollowing._voxelize_solid_interior(records, origin, pitch, shape, xs, ys, 0)
    return solid


class TestMinEnclosingCircle(unittest.TestCase):
    def test_mec_matches_known_circle(self) -> None:
        rng = np.random.default_rng(3)
        ang = rng.uniform(0, 2 * np.pi, 400)
        rad = np.sqrt(rng.uniform(0, 1, 400)) * 20.0
        pts = np.column_stack([7.0 + rad * np.cos(ang), -3.0 + rad * np.sin(ang)])
        pts = np.vstack([pts, [[27.0, -3.0], [-13.0, -3.0], [7.0, 17.0]]])
        cx, cy, r = generator.min_enclosing_circle(pts)
        self.assertAlmostEqual(cx, 7.0, delta=0.05)
        self.assertAlmostEqual(cy, -3.0, delta=0.05)
        self.assertAlmostEqual(r, 20.0, delta=0.05)
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        self.assertLessEqual(float(d.max()), r + 1e-6)


class TestPawFootprintNormalization(unittest.TestCase):
    def test_paw_mec_centers_and_sizes_ground_contact(self) -> None:
        raw = _make_slim_sloped_dog()
        normed, info = generator.normalize_sculpture(raw, target_width_mm=100.0, footprint_mode="paw_mec")
        v = normed["v"].reshape(-1, 3)
        self.assertAlmostEqual(float(v[:, 2].min()), 0.0, places=4)
        h = float(v[:, 2].max())
        low = v[v[:, 2] <= 0.12 * h, :2].astype(np.float64)
        cx, cy, r = generator.min_enclosing_circle(low)
        self.assertLess(float(np.hypot(cx, cy)), 0.3)
        self.assertAlmostEqual(2.0 * r, 92.0, delta=0.3)
        # Snout overhangs beyond the base edge instead of shrinking the paws
        self.assertGreater(float(np.hypot(v[:, 0], v[:, 1]).max()), 50.0)
        self.assertEqual(info["footprint_mode"], "paw_mec")

    def test_paw_mec_centers_asymmetric_curled_tail_on_torso_spine(self) -> None:
        base_dog = _make_slim_sloped_dog()
        # Attach a low asymmetric curled tail sticking out to one side (+X) at the rear (-Y)
        tail = _to_records(m3d.Manifold.sphere(4.5, circular_segments=20).translate([13.0, -27.0, 4.5]))
        with_tail = np.concatenate([base_dog, tail])
        normed, _ = generator.normalize_sculpture(with_tail, target_width_mm=100.0, footprint_mode="paw_mec")
        v = normed["v"].reshape(-1, 3)
        # Raw Welzl circle on ground contact is pulled sideways (>2.5 mm) by the asymmetric side tail
        h = float(v[:, 2].max())
        low_xy = v[v[:, 2] <= 0.12 * h, :2].astype(np.float64)
        cx_raw, _, _ = generator.min_enclosing_circle(low_xy)
        self.assertGreater(abs(cx_raw), 2.5)
        # Yet spine-symmetric normalization keeps the upper torso/chest centered on X=0 (<0.6 mm)
        upper_torso = v[(v[:, 2] > 0.35 * h) & (v[:, 2] < 0.72 * h)]
        self.assertGreater(len(upper_torso), 50)
        x_mid = 0.5 * float(upper_torso[:, 0].min() + upper_torso[:, 0].max())
        self.assertLess(abs(x_mid), 0.6, f"Expected torso spine centered near X=0, got {x_mid:.2f} mm")
        # All ground-contact points (including tail) still stay safely inside the R=48.37 mm base shelf
        gnd_r = np.hypot(low_xy[:, 0], low_xy[:, 1])
        self.assertLessEqual(float(gnd_r.max()), 46.5)

    def test_invalid_footprint_mode_rejected(self) -> None:
        with self.assertRaises(generator.GeneratorError):
            generator.normalize_sculpture(_make_slim_sloped_dog(), footprint_mode="bogus")


class TestAdaptiveFiller(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.normed, _ = generator.normalize_sculpture(
            _make_slim_sloped_dog(), target_width_mm=100.0, footprint_mode="paw_mec"
        )
        v = cls.normed["v"].reshape(-1, 3)
        cls.pitch = 1.0
        cls.origin = np.array([v[:, 0].min() - 8, v[:, 1].min() - 8, 0.0])
        cls.shape = (
            int(np.ceil(np.ptp(v[:, 0]) + 16)) + 1,
            int(np.ceil(np.ptp(v[:, 1]) + 16)) + 1,
            int(np.ceil(v[:, 2].max() + 8)) + 1,
        )
        cls.sculpt = _voxelize(cls.normed, cls.origin, cls.pitch, cls.shape)

    def _extra_voxels(self, filler_mode: str, seal_top_mm: float = 0.0) -> tuple[np.ndarray, m3d.Manifold]:
        man = hollowing._build_outer_manifold(
            self.normed, True, 30.0, 17.06, 50.0, filler_mode=filler_mode, seal_top_mm=seal_top_mm
        )
        outer = _voxelize(_to_records(man), self.origin, self.pitch, self.shape)
        extra = outer & ~ndi.binary_dilation(self.sculpt, iterations=1)
        return extra, man

    def _violations(self, extra: np.ndarray) -> tuple[int, int]:
        silhouette = self.sculpt.any(axis=2)
        outside_silhouette = int((extra & ~silhouette[:, :, None]).sum())
        z_idx = np.arange(self.shape[2])[None, None, :]
        top_idx = np.where(self.sculpt, z_idx, -1).max(axis=2)
        above_roof = int((extra & (z_idx > top_idx[:, :, None])).sum())
        return outside_silhouette, above_roof

    def test_frustum_reproduces_protrusion_bug(self) -> None:
        extra, _ = self._extra_voxels("frustum", seal_top_mm=0.0)
        outside, _ = self._violations(extra)
        self.assertGreater(outside, 500)

    def test_adaptive_filler_never_leaves_sculpture_silhouette(self) -> None:
        extra, man = self._extra_voxels("adaptive", seal_top_mm=0.0)
        outside, above = self._violations(extra)
        self.assertEqual(outside, 0, f"{outside} filler voxels bulge outside the silhouette")
        self.assertEqual(above, 0, f"{above} filler voxels pierce above the sculpture")
        self.assertGreater(int(extra.sum()), 3000, "filler should bridge the underbelly to the base")
        self.assertEqual(man.status(), m3d.Error.NoError)

    def test_adaptive_filler_walls_are_smooth_and_tucked_behind_legs(self) -> None:
        man_f = hollowing.build_adaptive_filler_manifold(
            self.normed,
            voxelize_fn=hollowing._voxelize_solid_interior,
            remove_checkerboards_fn=hollowing._remove_grid_checkerboards,
            surface_nets_fn=hollowing.extract_surface_nets,
            repair_manifold_fn=hollowing.repair_records_to_manifold,
        )
        self.assertEqual(man_f.status(), m3d.Error.NoError)
        f_rec = _to_records(man_f)
        fv = f_rec["v"].reshape(-1, 3)
        sv = self.normed["v"].reshape(-1, 3)
        # Filler stays tucked behind the front paws (+Y) and inside the outer leg span (X)
        paws = sv[sv[:, 2] <= 12.0]
        f_mid = fv[(fv[:, 2] >= 4.0) & (fv[:, 2] <= 24.0)]
        self.assertGreater(len(f_mid), 100)
        self.assertLess(float(f_mid[:, 1].max()), float(paws[:, 1].max()) - 2.5)
        self.assertLess(float(f_mid[:, 0].max()), float(paws[:, 0].max()) - 2.0)

        # Adjacent side-wall triangles (|nz| < 0.5, z in 4..28 mm) must have smooth dihedral normals (< 4 deg median)
        u_v, inv = hollowing._dedup_float32_vertices(fv)
        faces = inv.reshape(-1, 3)
        fn = f_rec["n"]
        cz = f_rec["v"][:, :, 2].mean(axis=1)
        wall_f = (cz >= 4.0) & (cz <= 28.0) & (np.abs(fn[:, 2]) < 0.5)
        self.assertGreater(int(wall_f.sum()), 200)
        w_faces = faces[wall_f]
        w_normals = fn[wall_f].astype(np.float64)
        edges = np.vstack([w_faces[:, [0, 1]], w_faces[:, [1, 2]], w_faces[:, [2, 0]]])
        f_idx = np.tile(np.arange(len(w_faces)), 3)
        ek = (np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64) << np.int64(32)) | np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
        order = np.argsort(ek)
        ek_s, fi_s = ek[order], f_idx[order]
        shared = ek_s[:-1] == ek_s[1:]
        dots = np.clip((w_normals[fi_s[:-1][shared]] * w_normals[fi_s[1:][shared]]).sum(axis=1), -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(dots))
        self.assertLess(float(np.median(angles_deg)), 4.0, f"Wall facets too rough: median dihedral={np.median(angles_deg):.2f} deg")
        self.assertGreater(len(u_v), 100)

    def test_collar_bevel_leaves_base_hole_completely_unobstructed(self) -> None:
        import math

        res = hollowing.hollow_sculpture_with_filler(
            self.normed, wall_thickness_mm=2.0, throat_diam_mm=60.6, voxel_pitch_mm=0.8,
            include_filler=True, filler_mode="adaptive", seal_top_mm=SEAL_TOP_MM,
        )
        self.assertGreater(res["capacity_ml"], 25.0)
        bv = res["body_records"]["v"].reshape(-1, 3)
        # Across the base seam (z <= SEAL_TOP_MM), ZERO internal walls or ledges may protrude inside R < 29.92 mm!
        seam = bv[bv[:, 2] <= SEAL_TOP_MM + 0.1]
        self.assertGreater(len(seam), 50)
        r_seam_min = float(np.hypot(seam[:, 0], seam[:, 1]).min())
        self.assertGreaterEqual(
            r_seam_min, 29.95,
            f"Internal walls protruded inside Ø59.8mm beveled base hole (min R={r_seam_min:.2f} mm < 29.92 mm)",
        )
        # Internal vaulted cavity roof has negligible (<15 deg from horizontal) downward overhangs
        cv = res["cavity_records"]["v"].astype(np.float64)
        cz = cv[:, :, 2].mean(axis=1)
        nr = np.cross(cv[:, 1] - cv[:, 0], cv[:, 2] - cv[:, 0])
        ar = 0.5 * np.linalg.norm(nr, axis=1)
        nz = np.divide(nr[:, 2], 2.0 * ar, out=np.zeros_like(ar), where=ar > 1e-12)
        shallow_15 = (cz > 10.0) & (nz < -math.cos(math.radians(15.0)))
        self.assertLess(
            float(ar[shallow_15].sum()), 25.0,
            f"Expected self-supporting vaulted cavity roof, got {ar[shallow_15].sum():.2f} mm^2 <15° overhangs",
        )
        # Above the basal collar bevel, zero filler voxels exceed the sculpture silhouette
        ov = res["outer_records"]["v"].reshape(-1, 3)
        outer = _voxelize(res["outer_records"], self.origin, self.pitch, self.shape)
        extra_high = (outer & ~ndi.binary_dilation(self.sculpt, iterations=1)).copy()
        extra_high[:, :, :26] = False
        outside_high, above_high = self._violations(extra_high)
        self.assertEqual(outside_high, 0)
        self.assertEqual(above_high, 0)
        self.assertGreater(len(ov), 100)

    def test_excessive_offset_raises_actionable_throat_error(self) -> None:
        shifted, _ = generator.normalize_sculpture(
            _make_slim_sloped_dog(), target_width_mm=100.0, offset_x_mm=45.0, footprint_mode="paw_mec"
        )
        with self.assertRaises(hollowing.HollowingError):
            hollowing.hollow_sculpture_with_filler(
                shifted, wall_thickness_mm=2.0, throat_diam_mm=55.0, voxel_pitch_mm=1.0,
                include_filler=True, filler_mode="adaptive", seal_top_mm=SEAL_TOP_MM,
            )
        # Disabling filler on a standing dog whose belly floats in midair also raises HollowingError
        with self.assertRaises(hollowing.HollowingError):
            hollowing.hollow_sculpture_with_filler(
                self.normed, wall_thickness_mm=2.0, throat_diam_mm=55.0, voxel_pitch_mm=1.0,
                include_filler=False, seal_top_mm=SEAL_TOP_MM,
            )

    def test_floating_torso_without_ground_contact_falls_back_cleanly(self) -> None:
        floating = _to_records(m3d.Manifold.sphere(15.0, circular_segments=24).translate([0.0, 0.0, 45.0]))
        man = hollowing._build_outer_manifold(
            floating, True, 30.0, 17.06, 50.0, filler_mode="adaptive", seal_top_mm=SEAL_TOP_MM
        )
        self.assertEqual(man.status(), m3d.Error.NoError)

    def test_adaptive_filler_enforces_max_voxels_budget(self) -> None:
        with self.assertRaises(hollowing.HollowingError):
            hollowing.build_adaptive_filler_manifold(
                self.normed,
                voxelize_fn=hollowing._voxelize_solid_interior,
                remove_checkerboards_fn=hollowing._remove_grid_checkerboards,
                surface_nets_fn=hollowing.extract_surface_nets,
                repair_manifold_fn=hollowing.repair_records_to_manifold,
                max_voxels=100,
                error_cls=hollowing.HollowingError,
            )


class TestDogCatalog(unittest.TestCase):
    def test_scan_catalog_discovers_cat_and_dog_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cat_root = Path(tmpdir) / "CAT URNS"
            dog_root = Path(tmpdir) / "DOG URNS"
            (cat_root / "Cat Urn 1 - Tabby" / "Working Files").mkdir(parents=True)
            (dog_root / "Dog Urn 5 - Dachshund" / "Working Files").mkdir(parents=True)
            (cat_root / "Cat Urn 1 - Tabby" / "Working Files" / "Tabby.stl").write_bytes(b"\0" * 5_200_000)
            (dog_root / "Dog Urn 5 - Dachshund" / "Working Files" / "Dachshund.stl").write_bytes(b"\0" * 5_200_000)
            found = generator.scan_catalog([cat_root, dog_root])
            labels = sorted(item["label"] for item in found)
            self.assertEqual(len(found), 2)
            self.assertTrue(any(lbl.startswith("Cat") and "Tabby" in lbl for lbl in labels))
            self.assertTrue(any(lbl.startswith("Dog") and "Dachshund" in lbl for lbl in labels))
            # String path argument also works without unpacking characters
            self.assertEqual(len(generator.scan_catalog(str(dog_root))), 1)

    def test_server_accepts_modes_and_dog_catalog_paths(self) -> None:
        import http.client
        import json
        import threading
        from http.server import ThreadingHTTPServer
        from unittest import mock
        import server

        generator.get_engine(load_real_assets=False)
        dog_bytes = generator.records_to_stl_bytes(_make_slim_sloped_dog(), "DogFixture")
        with tempfile.TemporaryDirectory() as tmpdir:
            dog_root = Path(tmpdir) / "DOG URNS"
            wf = dog_root / "Dog Urn 5 - Dachshund" / "Working Files"
            wf.mkdir(parents=True)
            dog_stl = wf / "Dachshund.stl"
            dog_stl.write_bytes(dog_bytes)

            httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
            port = httpd.server_address[1]
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                with mock.patch.object(generator, "CATALOG_ROOTS", (dog_root,)):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                    conn.request("GET", "/api/status")
                    st = json.loads(conn.getresponse().read())
                    self.assertEqual(st["defaults"]["footprintMode"], "paw_mec")
                    self.assertEqual(st["defaults"]["fillerMode"], "adaptive")
                    conn.close()

                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                    body = json.dumps({
                        "source": "catalog",
                        "catalogPath": str(dog_stl),
                        "footprintMode": "paw_mec",
                        "fillerMode": "adaptive",
                        "voxelPitchMm": 1.2,
                    }).encode("utf-8")
                    conn.request("POST", "/api/preview", body=body, headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    data = resp.read()
                    self.assertEqual(resp.status, 200)
                    self.assertGreater(len(data), 84)
                    conn.close()

                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                    bad = json.dumps({
                        "source": "catalog",
                        "catalogPath": str(dog_stl),
                        "fillerMode": "invalid_filler",
                        "voxelPitchMm": 1.2,
                    }).encode("utf-8")
                    conn.request("POST", "/api/preview", body=bad, headers={"Content-Type": "application/json"})
                    resp2 = conn.getresponse()
                    resp2.read()
                    self.assertEqual(resp2.status, 400)
                    conn.close()

                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                    bad_path = json.dumps({"source": "catalog", "catalogPath": 12345, "voxelPitchMm": 1.2}).encode("utf-8")
                    conn.request("POST", "/api/preview", body=bad_path, headers={"Content-Type": "application/json"})
                    resp3 = conn.getresponse()
                    resp3.read()
                    self.assertEqual(resp3.status, 400)
                    conn.close()
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
