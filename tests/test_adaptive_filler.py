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

    def _extra_voxels(self, filler_mode: str) -> tuple[np.ndarray, m3d.Manifold]:
        man = hollowing._build_outer_manifold(
            self.normed, True, 30.0, 17.06, 50.0, filler_mode=filler_mode, seal_top_mm=SEAL_TOP_MM
        )
        outer = _voxelize(_to_records(man), self.origin, self.pitch, self.shape)
        extra = outer & ~ndi.binary_dilation(self.sculpt, iterations=1)
        k_seal = int(np.ceil((SEAL_TOP_MM + 0.6) / self.pitch))
        extra[:, :, :k_seal] = False  # flush collar lives inside the base, below its top shelf
        return extra, man

    def _violations(self, extra: np.ndarray) -> tuple[int, int]:
        silhouette = self.sculpt.any(axis=2)
        outside_silhouette = int((extra & ~silhouette[:, :, None]).sum())
        z_idx = np.arange(self.shape[2])[None, None, :]
        top_idx = np.where(self.sculpt, z_idx, -1).max(axis=2)
        above_roof = int((extra & (z_idx > top_idx[:, :, None])).sum())
        return outside_silhouette, above_roof

    def test_frustum_reproduces_protrusion_bug(self) -> None:
        extra, _ = self._extra_voxels("frustum")
        outside, _ = self._violations(extra)
        self.assertGreater(outside, 500)

    def test_adaptive_filler_never_leaves_sculpture_silhouette(self) -> None:
        extra, man = self._extra_voxels("adaptive")
        outside, above = self._violations(extra)
        self.assertEqual(outside, 0, f"{outside} filler voxels bulge outside the silhouette")
        self.assertEqual(above, 0, f"{above} filler voxels pierce above the sculpture")
        self.assertGreater(int(extra.sum()), 3000, "filler should bridge the underbelly to the base")
        self.assertEqual(man.status(), m3d.Error.NoError)

    def test_collar_seals_base_hole_flush_with_shelf(self) -> None:
        man = hollowing._build_outer_manifold(
            self.normed, True, 30.0, 17.06, 50.0, filler_mode="adaptive", seal_top_mm=SEAL_TOP_MM
        )
        disk = m3d.Manifold.cylinder(SEAL_TOP_MM - 0.2, 26.4, 26.4, circular_segments=96).translate([0, 0, 0.1])
        self.assertAlmostEqual((man ^ disk).volume(), disk.volume(), delta=disk.volume() * 0.01)
        above = m3d.Manifold.cylinder(1.0, 27.9, 27.9, circular_segments=96).translate([0, 0, SEAL_TOP_MM + 0.15])
        # Above the shelf the collar must not exist; only legs/filler (narrower than Ø 56) remain
        self.assertLess((man ^ above).volume(), above.volume() * 0.9)

    def test_adaptive_throat_keeps_walls_inside_slim_body(self) -> None:
        res = hollowing.hollow_sculpture_with_filler(
            self.normed, wall_thickness_mm=2.0, throat_diam_mm=55.0, voxel_pitch_mm=1.0,
            include_filler=True, filler_mode="adaptive", seal_top_mm=SEAL_TOP_MM,
        )
        self.assertGreater(res["capacity_ml"], 20.0)
        cv = res["cavity_records"]["v"].reshape(-1, 3)
        bot = cv[cv[:, 2] < 0.5]
        self.assertGreater(len(bot), 10, "cavity must open through the bottom")
        ov = res["outer_records"]["v"].reshape(-1, 3)
        band = ov[(ov[:, 2] > SEAL_TOP_MM + 1.0) & (ov[:, 2] < SEAL_TOP_MM + 3.0)]
        # Lateral (X) walls of the lower body are >= ~2 mm thick around the throat opening
        inner_x = band[np.abs(band[:, 1]) < 5.0, 0]
        self.assertGreater(len(inner_x), 0)
        body_half = float(np.abs(inner_x).max())
        bot_mid = bot[np.abs(bot[:, 1]) < 5.0]
        self.assertGreater(len(bot_mid), 0)
        self.assertLess(float(np.abs(bot_mid[:, 0]).max()), body_half - 1.5)
        self.assertLess(float(np.abs(bot[:, 0]).max()), float(np.abs(band[:, 0]).max()) - 1.5)

    def test_excessive_offset_raises_actionable_throat_error(self) -> None:
        shifted, _ = generator.normalize_sculpture(
            _make_slim_sloped_dog(), target_width_mm=100.0, offset_x_mm=45.0, footprint_mode="paw_mec"
        )
        with self.assertRaises(hollowing.HollowingError):
            hollowing.hollow_sculpture_with_filler(
                shifted, wall_thickness_mm=2.0, throat_diam_mm=55.0, voxel_pitch_mm=1.0,
                include_filler=True, filler_mode="adaptive", seal_top_mm=SEAL_TOP_MM,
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
