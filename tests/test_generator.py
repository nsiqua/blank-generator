"""Unit and integration tests for blank-generator."""
from __future__ import annotations

import http.client
import json
import struct
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import manifold3d as m3d
import numpy as np

import generator
import server


def _manifold_to_records(man: m3d.Manifold) -> np.ndarray:
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float32)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    tris = verts[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0)
    rec = np.zeros(len(faces), dtype=generator.STL_DTYPE)
    rec["n"] = normals
    rec["v"] = tris
    return rec


def _make_synthetic_cat_raw() -> np.ndarray:
    """Create a watertight synthetic sculpture in unit space (~0.70 x 0.66 x 0.98)
    with a body, protruding muzzle (+Y), and two ear tips at the top.
    """
    body = m3d.Manifold.cylinder(height=0.72, radius_low=0.35, radius_high=0.22, circular_segments=48)
    head = m3d.Manifold.sphere(0.20, circular_segments=32).translate([0.0, 0.03, 0.72])
    muzzle = m3d.Manifold.sphere(0.08, circular_segments=20).translate([0.0, 0.20, 0.70])
    ear_l = m3d.Manifold.cylinder(0.14, 0.07, 0.01, circular_segments=16).translate([-0.11, 0.0, 0.84])
    ear_r = m3d.Manifold.cylinder(0.14, 0.07, 0.01, circular_segments=16).translate([0.11, 0.0, 0.84])
    cat = body + head + muzzle + ear_l + ear_r
    return _manifold_to_records(cat)


def _make_synthetic_cat_with_floating_pocket() -> np.ndarray:
    """Create a scaled ~100x95x135 mm sculpture plus a small disconnected sphere
    whose internal pocket should be discarded when keeping only the main cavity.
    """
    raw = _make_synthetic_cat_raw()
    normed, _ = generator.normalize_sculpture(raw, target_width_mm=100.0)
    # Add a small watertight sphere (R=6 mm -> internal cavity R=4 mm, disconnected from main body)
    pocket_ball = _manifold_to_records(
        m3d.Manifold.sphere(6.0, circular_segments=16).translate([42.0, 0.0, 120.0])
    )
    return np.concatenate([normed, pocket_ball])


class TestStlParsingAndNormalization(unittest.TestCase):
    def test_load_stl_records_recomputes_zero_normals(self) -> None:
        raw = _make_synthetic_cat_raw()
        zeroed = raw.copy()
        zeroed["n"] = 0.0
        stl_bytes = generator.records_to_stl_bytes(zeroed, "Zero normals test")

        loaded = generator.load_stl_records(stl_bytes)
        self.assertEqual(len(loaded), len(raw))
        lengths = np.linalg.norm(loaded["n"], axis=1)
        self.assertTrue(np.allclose(lengths, 1.0, atol=1e-4))

    def test_normalize_sculpture_scales_centers_and_grounds(self) -> None:
        raw = _make_synthetic_cat_raw()
        # Deliberately shift away from origin first
        shifted = raw.copy()
        shifted["v"] += np.array([15.0, -8.0, 4.0], dtype=np.float32)

        # Default `paw_mec` scales the ground paw enclosing circle to 0.92 * target_width_mm (92 mm)
        normed_mec, info_mec = generator.normalize_sculpture(
            shifted, target_width_mm=100.0, yaw_deg=0.0, offset_x_mm=0.0, offset_y_mm=0.0
        )
        verts_mec = normed_mec["v"].reshape(-1, 3)
        self.assertAlmostEqual(float(verts_mec[:, 2].min()), 0.0, places=4)
        self.assertAlmostEqual(float(np.ptp(verts_mec[:, 0])), 92.0, delta=0.25)

        # Explicit `full_bbox` scales overall XY bounding span to exact target_width_mm (100 mm)
        normed, info = generator.normalize_sculpture(
            shifted, target_width_mm=100.0, yaw_deg=0.0, offset_x_mm=0.0, offset_y_mm=0.0,
            footprint_mode="full_bbox",
        )
        verts = normed["v"].reshape(-1, 3)
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        span = vmax - vmin
        center_xy = (vmin[:2] + vmax[:2]) / 2.0

        self.assertAlmostEqual(float(max(span[0], span[1])), 100.0, places=3)
        self.assertAlmostEqual(float(vmin[2]), 0.0, places=4)
        self.assertAlmostEqual(float(center_xy[0]), 0.0, places=3)
        self.assertAlmostEqual(float(center_xy[1]), 0.0, places=3)
        self.assertGreater(info["scale_applied"], 100.0)

    def test_detect_face_azimuth_deg_points_toward_muzzle(self) -> None:
        raw = _make_synthetic_cat_raw()
        normed, _ = generator.normalize_sculpture(raw, target_width_mm=100.0)
        # Muzzle is at +Y (+90 deg); ears are at (-X, +X)
        az_default = generator.detect_face_azimuth_deg(normed)
        self.assertAlmostEqual(az_default, 90.0, delta=8.0)

        # Rotate -48.5 deg so face moves to +41.5 deg (matching Scottish Fold / Shorthair)
        rot_41, _ = generator.normalize_sculpture(raw, target_width_mm=100.0, yaw_deg=-48.5)
        az_rot = generator.detect_face_azimuth_deg(rot_41)
        self.assertAlmostEqual(az_rot, 41.5, delta=8.0)

    def test_parse_blank_header_roundtrip(self) -> None:
        hdr = generator.format_blank_header(
            capacity_ml=521.2, face_deg=41.5, body_tris=3689159, base_tris=3679726
        )
        self.assertEqual(len(hdr), 80)
        parsed = generator.parse_blank_header(hdr)
        self.assertEqual(parsed["format"], "BLANKv1")
        self.assertAlmostEqual(parsed["cap_ml"], 521.2, places=1)
        self.assertAlmostEqual(parsed["face_deg"], 41.5, places=1)
        self.assertEqual(parsed["body_tris"], 3689159)
        self.assertEqual(parsed["base_tris"], 3679726)


class TestHollowingAndFiller(unittest.TestCase):
    def test_hollow_sculpture_with_filler_creates_bottom_through_cavity(self) -> None:
        raw = _make_synthetic_cat_raw()
        normed, _ = generator.normalize_sculpture(raw, target_width_mm=100.0)

        res = generator.hollow_sculpture_with_filler(
            normed,
            wall_thickness_mm=2.0,
            filler_bottom_diam_mm=60.0,
            filler_top_diam_mm=34.12,
            filler_height_mm=50.0,
            throat_diam_mm=60.6,
            voxel_pitch_mm=1.0,
            include_filler=True,
        )
        self.assertGreater(res["capacity_ml"], 120.0)
        self.assertGreater(res["wall_volume_ml"], 30.0)
        self.assertGreater(res["solid_volume_ml"], res["capacity_ml"])
        self.assertEqual(res["kept_cavity_components"], 1)

        # Verify bottom throat opening at z ~ 0 has inner boundary around R = 30.3 mm
        cavity_verts = res["cavity_records"]["v"].reshape(-1, 3)
        near_bottom = cavity_verts[cavity_verts[:, 2] < 1.0]
        self.assertGreater(len(near_bottom), 20)
        r_bot = np.hypot(near_bottom[:, 0], near_bottom[:, 1])
        self.assertAlmostEqual(float(np.median(r_bot)), 30.3, delta=1.5)

        # Verify cavity normals point inward (toward XY centerline for side walls around mid-height)
        cav_tri = res["cavity_records"]["v"]
        cav_n = res["cavity_records"]["n"]
        mid_mask = (cav_tri[:, :, 2].mean(axis=1) > 30.0) & (cav_tri[:, :, 2].mean(axis=1) < 55.0)
        self.assertTrue(np.any(mid_mask))
        centroids_xy = cav_tri[mid_mask, :, :2].mean(axis=1)
        radial_dot = (centroids_xy * cav_n[mid_mask, :2]).sum(axis=1)
        self.assertLess(float(np.median(radial_dot)), 0.0)

        # Ensure zero rogue interior triangles (e.g. buried filler cone/cap) inside open ash chamber
        body_v = res["body_records"]["v"].reshape(-1, 3)
        body_r = np.hypot(body_v[:, 0], body_v[:, 1])
        rogue = body_v[(body_r < 15.0) & (body_v[:, 2] > 25.0) & (body_v[:, 2] < 80.0)]
        self.assertEqual(len(rogue), 0)

    def test_hollow_discards_isolated_pocket_components(self) -> None:
        with_pocket = _make_synthetic_cat_with_floating_pocket()
        res = generator.hollow_sculpture_with_filler(
            with_pocket,
            wall_thickness_mm=2.0,
            throat_diam_mm=55.0,
            voxel_pitch_mm=1.0,
            include_filler=True,
        )
        self.assertEqual(res["kept_cavity_components"], 1)
        self.assertGreaterEqual(res["isolated_pockets_removed"], 1)
        # Ensure no cavity vertices exist inside the floating sphere around (42, 0, 120)
        cv = res["cavity_records"]["v"].reshape(-1, 3)
        near_ball = cv[(cv[:, 0] > 32.0) & (cv[:, 2] > 110.0)]
        self.assertEqual(len(near_ball), 0)

    def test_hollow_culls_buried_lower_crease_triangles(self) -> None:
        raw = _make_synthetic_cat_raw()
        normed, _ = generator.normalize_sculpture(raw, target_width_mm=100.0)
        # Simulate deep paw/belly fold inside the filler cone (R < 22 mm, Z in 2..32 mm)
        crease_ball = _manifold_to_records(
            m3d.Manifold.sphere(10.0, circular_segments=20).translate([10.0, 0.0, 16.0])
        )
        with_crease = np.concatenate([normed, crease_ball])
        res = generator.hollow_sculpture_with_filler(
            with_crease,
            wall_thickness_mm=2.0,
            filler_bottom_diam_mm=60.0,
            filler_top_diam_mm=34.12,
            filler_height_mm=50.0,
            throat_diam_mm=55.0,
            voxel_pitch_mm=1.0,
            include_filler=True,
        )
        bv = res["body_records"]["v"].reshape(-1, 3)
        br = np.hypot(bv[:, 0], bv[:, 1])
        inside_throat = bv[(br < 25.0) & (bv[:, 2] < 45.0)]
        self.assertEqual(len(inside_throat), 0)

    def test_hollowed_body_is_watertight_single_component_and_slicer_safe(self) -> None:
        raw = _make_synthetic_cat_raw()
        normed, _ = generator.normalize_sculpture(raw, target_width_mm=100.0)
        # Add protruding lower paws that straddle the filler frustum boundary (R ~ 24..38 mm, Z ~ 0..18 mm)
        paw_l = _manifold_to_records(
            m3d.Manifold.sphere(9.0, circular_segments=24).translate([-24.0, 18.0, 7.0])
        )
        paw_r = _manifold_to_records(
            m3d.Manifold.sphere(9.0, circular_segments=24).translate([24.0, 18.0, 7.0])
        )
        sculpt = np.concatenate([normed, paw_l, paw_r])
        normed_paws, _ = generator.normalize_sculpture(sculpt, target_width_mm=100.0)

        res = generator.hollow_sculpture_with_filler(
            normed_paws,
            wall_thickness_mm=2.0,
            filler_bottom_diam_mm=60.0,
            filler_top_diam_mm=34.12,
            filler_height_mm=50.0,
            throat_diam_mm=55.0,
            voxel_pitch_mm=1.0,
            include_filler=True,
        )
        body = res["body_records"]
        self.assertEqual(len(body), len(res["outer_records"]) + len(res["cavity_records"]))

        # Check 3D mesh topology: 0 open edges, 0 non-manifold edges, 1 connected component
        v_flat = np.ascontiguousarray(body["v"].reshape(-1, 3), dtype=np.float32)
        v_void = v_flat.view(np.dtype((np.void, 12))).ravel()
        u_void, inv = np.unique(v_void, return_inverse=True)
        u_verts = u_void.view(np.float32).reshape(-1, 3)
        faces = inv.reshape(-1, 3)
        edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        ev = np.ascontiguousarray(edges, dtype=np.int64).view(np.dtype((np.void, 16))).ravel()
        _, ec = np.unique(ev, return_counts=True)
        open_edges = int((ec == 1).sum())
        nm_edges = int((ec > 2).sum())
        self.assertEqual(open_edges, 0, f"Expected 0 open edges, got {open_edges}")
        self.assertEqual(nm_edges, 0, f"Expected 0 non-manifold edges, got {nm_edges}")

        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        adj_edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]]])
        adj = coo_matrix((np.ones(len(adj_edges), dtype=np.int8), (adj_edges[:, 0], adj_edges[:, 1])), shape=(len(u_verts), len(u_verts)))
        n_comp, _ = connected_components(adj, directed=False)
        self.assertEqual(n_comp, 1, f"Expected 1 connected component so slicers do not invert cavity normals, got {n_comp}")

    def test_repair_nonmanifold_sculpture_with_flipped_and_folded_triangles(self) -> None:
        raw = _make_synthetic_cat_raw()
        normed, _ = generator.normalize_sculpture(raw, target_width_mm=100.0)
        corrupted = normed.copy()
        # Flip winding of 2 triangles
        corrupted["v"][0] = corrupted["v"][0, [0, 2, 1]]
        corrupted["v"][10] = corrupted["v"][10, [0, 2, 1]]
        # Append a zero-volume folded fin sharing 1 edge with triangle 20 and a new apex vertex
        fin1 = corrupted[20:21].copy()
        fin1["v"][0, 2] = fin1["v"][0].mean(axis=0) + np.array([0.0, 0.0, 0.2], dtype=np.float32)
        fin2 = fin1.copy()
        fin2["v"][0] = fin2["v"][0, [0, 2, 1]]
        corrupted = np.concatenate([corrupted, fin1, fin2])

        res = generator.hollow_sculpture_with_filler(
            corrupted, wall_thickness_mm=2.0, throat_diam_mm=55.0, voxel_pitch_mm=1.0, include_filler=True
        )
        v_flat = np.ascontiguousarray(res["body_records"]["v"].reshape(-1, 3), dtype=np.float32)
        v_void = v_flat.view(np.dtype((np.void, 12))).ravel()
        _, inv = np.unique(v_void, return_inverse=True)
        faces = inv.reshape(-1, 3)
        edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        ev = np.ascontiguousarray(edges, dtype=np.int64).view(np.dtype((np.void, 16))).ravel()
        _, ec = np.unique(ev, return_counts=True)
        self.assertEqual(int((ec == 1).sum()), 0)


class TestBlankAndLidAssembly(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = _make_synthetic_cat_raw()
        self.base = _manifold_to_records(generator.build_fallback_base_manifold())
        self.lid = _manifold_to_records(generator.build_fallback_lid_manifold())

    def test_generate_blank_outputs_valid_contract_and_lid_and_plate(self) -> None:
        blank_res = generator.generate_blank(
            sculpture_records=self.raw,
            base_records=self.base,
            lid_records=self.lid,
            breed_name="Test_Scottish_Fold",
            voxel_pitch_mm=1.0,
            export_mode="blank",
        )
        meta = blank_res["metadata"]
        self.assertGreater(meta["capacity_ml"], 120.0)
        self.assertEqual(meta["base_tris"], len(self.base))
        self.assertEqual(meta["total_tris"], meta["body_tris"] + meta["base_tris"])

        # Verify binary STL header & triangle partition order (body FIRST, base SECOND)
        stl_bytes = blank_res["stl_bytes"]
        parsed = generator.parse_blank_header(stl_bytes[:80])
        self.assertEqual(parsed["body_tris"], meta["body_tris"])
        self.assertEqual(parsed["base_tris"], meta["base_tris"])
        n_tris = struct.unpack("<I", stl_bytes[80:84])[0]
        self.assertEqual(n_tris, meta["total_tris"])

        loaded = generator.load_stl_records(stl_bytes)
        body_part = loaded[: meta["body_tris"]]
        base_part = loaded[meta["body_tris"] :]
        self.assertAlmostEqual(float(base_part["v"][:, :, 2].min()), 0.0, places=3)
        self.assertAlmostEqual(float(body_part["v"][:, :, 2].min()), 10.104, delta=0.1)

        # Lid mode
        lid_res = generator.generate_blank(
            sculpture_records=self.raw,
            base_records=self.base,
            lid_records=self.lid,
            breed_name="Test_Scottish_Fold",
            voxel_pitch_mm=1.0,
            export_mode="lid",
        )
        lid_loaded = generator.load_stl_records(lid_res["stl_bytes"])
        self.assertEqual(len(lid_loaded), len(self.lid))
        self.assertAlmostEqual(float(lid_loaded["v"][:, :, 2].min()), 0.0, places=4)

        # Combined plate mode (Urn + Lid side by side without overlapping)
        plate_res = generator.generate_blank(
            sculpture_records=self.raw,
            base_records=self.base,
            lid_records=self.lid,
            breed_name="Test_Scottish_Fold",
            voxel_pitch_mm=1.0,
            export_mode="plate",
        )
        plate_loaded = generator.load_stl_records(plate_res["stl_bytes"])
        self.assertEqual(len(plate_loaded), meta["total_tris"] + len(self.lid))

    def test_scaling_and_lid_clearance_sync(self) -> None:
        scale = 0.80
        res_blank = generator.generate_blank(
            sculpture_records=self.raw,
            base_records=self.base,
            lid_records=self.lid,
            breed_name="Scaled_Cat",
            blank_scale=scale,
            lid_clearance_mm=0.20,
            voxel_pitch_mm=1.0,
            export_mode="blank",
        )
        res_lid = generator.generate_blank(
            sculpture_records=self.raw,
            base_records=self.base,
            lid_records=self.lid,
            breed_name="Scaled_Cat",
            blank_scale=scale,
            lid_clearance_mm=0.20,
            voxel_pitch_mm=1.0,
            export_mode="lid",
        )
        dims = res_blank["metadata"]["dimensions_mm"]
        # Under default paw_mec (92 mm paw footprint), outer base diameter (99.36 mm) defines overall XY span
        self.assertAlmostEqual(dims[0], 99.36 * scale, delta=0.5)

        lid_loaded = generator.load_stl_records(res_lid["stl_bytes"])
        lv = lid_loaded["v"].reshape(-1, 3)
        orig_lv = self.lid["v"].reshape(-1, 3)
        orig_span_x = float(orig_lv[:, 0].max() - orig_lv[:, 0].min())
        orig_span_z = float(orig_lv[:, 2].max() - orig_lv[:, 2].min())
        new_span_x = float(lv[:, 0].max() - lv[:, 0].min())
        new_span_z = float(lv[:, 2].max() - lv[:, 2].min())

        # Radial clearance adds 2 * 0.20 = 0.40 mm to XY diameter while Z scales strictly by `scale`
        self.assertAlmostEqual(new_span_x, orig_span_x * scale + 0.40, delta=0.05)
        self.assertAlmostEqual(new_span_z, orig_span_z * scale, delta=0.05)
        # Ensure central axis vertices remain locked at (128, 128) with zero tearing
        tri_with_center = np.zeros(2, dtype=generator.STL_DTYPE)
        tri_with_center["v"][0] = [[128.0, 128.0, 0.0], [160.306, 128.0, 0.0], [128.0, 160.306, 0.0]]
        tri_with_center["v"][1] = [[128.0, 128.0, 8.78], [95.694, 128.0, 8.78], [128.0, 95.694, 8.78]]
        scaled_center = generator.scale_lid_records(tri_with_center, scale_factor=scale, clearance_mm=0.20)
        c_pts = scaled_center["v"][:, 0, :2]
        self.assertLess(float(np.hypot(c_pts[:, 0] - 128.0, c_pts[:, 1] - 128.0).max()), 1e-4)

    def test_skip_hollowing_preserves_input_shell(self) -> None:
        res = generator.generate_blank(
            sculpture_records=self.raw,
            base_records=self.base,
            lid_records=self.lid,
            breed_name="PreHollowed",
            skip_hollowing=True,
            include_filler=False,
            export_mode="blank",
        )
        self.assertEqual(res["metadata"]["body_tris"], len(self.raw))


class TestServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Ensure engine singleton uses lightweight fallbacks if needed without failing
        cls.engine = generator.get_engine(load_real_assets=False)
        cls.raw_bytes = generator.records_to_stl_bytes(_make_synthetic_cat_raw(), "Synthetic Cat")
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _req(self, method: str, path: str, body: bytes | dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = dict(headers or {})
        payload = body
        if isinstance(body, dict):
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = dict(resp.getheaders())
        conn.close()
        return resp.status, resp_headers, data

    def test_status_catalog_upload_preview_and_generate(self) -> None:
        code, _, body = self._req("GET", "/api/status")
        self.assertEqual(code, 200)
        status = json.loads(body)
        self.assertTrue(status["ready"])

        code, _, body = self._req("GET", "/api/catalog")
        self.assertEqual(code, 200)
        catalog = json.loads(body)
        self.assertIn("items", catalog)

        # Simulate hot-reloaded pre-cache BlankEngine instance missing newly added attributes
        eng = generator.get_engine(load_real_assets=False)
        for attr in ("_hollow_cache", "_outer_cache_key", "_outer_cache_val", "_hollow_lock", "base_unit_placed"):
            if hasattr(eng, attr):
                delattr(eng, attr)

        # Upload synthetic sculpture
        code, _, body = self._req(
            "POST",
            "/api/upload?role=sculpture",
            body=self.raw_bytes,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "UnitTest_Cat.stl"},
        )
        self.assertEqual(code, 200)
        up = json.loads(body)
        self.assertEqual(up["role"], "sculpture")
        self.assertEqual(up["filename"], "UnitTest_Cat.stl")

        # Preview
        code, hdrs, data = self._req(
            "POST",
            "/api/preview",
            body={"source": "uploaded", "wallThicknessMm": 2.0, "voxelPitchMm": 1.2},
        )
        self.assertEqual(code, 200)
        self.assertIn("X-Capacity-Ml", hdrs)
        self.assertIn("X-Lid-Diameter-Mm", hdrs)
        self.assertGreater(len(data), 84)

        # Generate blank, lid, and plate
        for mode in ("blank", "lid", "plate"):
            code, hdrs, data = self._req(
                "POST",
                "/api/generate",
                body={
                    "source": "uploaded",
                    "breedName": "UnitTest_Cat",
                    "exportMode": mode,
                    "wallThicknessMm": 2.0,
                    "voxelPitchMm": 1.2,
                },
            )
            self.assertEqual(code, 200)
            self.assertIn("Content-Disposition", hdrs)
            n_tris = struct.unpack("<I", data[80:84])[0]
            self.assertGreater(n_tris, 100)

    def test_deploy_to_customizer_and_error_paths(self) -> None:
        # Ensure uploaded sculpture is active
        code, _, _ = self._req(
            "POST",
            "/api/upload?role=sculpture",
            body=self.raw_bytes,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "DeployTest.stl"},
        )
        self.assertEqual(code, 200)

        # Deploy to temporary mocked pet-urn-customizer directory
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(generator, "PET_URN_CUSTOMIZER_DIR", Path(tmpdir)):
                code, _, body = self._req(
                    "POST",
                    "/api/deploy-to-customizer",
                    body={
                        "source": "uploaded",
                        "breedName": "../../Evil Name",
                        "wallThicknessMm": 2.0,
                        "voxelPitchMm": 1.2,
                    },
                )
            self.assertEqual(code, 200)
            res = json.loads(body)
            saved = Path(res["savedPath"])
            saved_lid = Path(res["savedLidPath"])
            self.assertEqual(saved.parent.resolve(), Path(tmpdir).resolve())
            self.assertTrue(saved.exists())
            self.assertTrue(saved_lid.exists())

        # Deploy to temporary mocked bambu-3mf-generator directory (Blank + Lid)
        with tempfile.TemporaryDirectory() as tmp3mf:
            with mock.patch.object(generator, "BAMBU_3MF_GEN_DIR", Path(tmp3mf)):
                code, _, body3mf = self._req(
                    "POST",
                    "/api/deploy-to-3mf-generator",
                    body={
                        "source": "uploaded",
                        "breedName": "../../Cleo_Cat",
                        "wallThicknessMm": 2.0,
                        "voxelPitchMm": 1.2,
                    },
                )
            self.assertEqual(code, 200)
            res3mf = json.loads(body3mf)
            saved_blank = Path(res3mf["savedBlankPath"])
            saved_lid = Path(res3mf["savedLidPath"])
            self.assertTrue(saved_blank.exists())
            self.assertTrue(saved_lid.exists())
            self.assertEqual(saved_blank.parent.resolve(), (Path(tmp3mf) / "models").resolve())

        # 404 unknown route
        code, _, _ = self._req("GET", "/nonexistent")
        self.assertEqual(code, 404)
        code, _, _ = self._req("POST", "/nonexistent", body={})
        self.assertEqual(code, 404)

        # GET / and custom base/lid upload routes
        code, _, html = self._req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn(b"Pet Urn Blank Generator", html)
        base_bytes = generator.records_to_stl_bytes(
            _manifold_to_records(generator.build_fallback_base_manifold()), "Base"
        )
        lid_bytes = generator.records_to_stl_bytes(
            _manifold_to_records(generator.build_fallback_lid_manifold()), "Lid"
        )
        code, _, _ = self._req(
            "POST", "/api/upload?role=base", body=base_bytes,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "CustomBase.stl"},
        )
        self.assertEqual(code, 200)
        code, _, _ = self._req(
            "POST", "/api/upload?role=lid", body=lid_bytes,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "CustomLid.stl"},
        )
        self.assertEqual(code, 200)

        # 400 validation errors
        code, _, _ = self._req("POST", "/api/upload?role=badrole", body=self.raw_bytes)
        self.assertEqual(code, 400)
        code, _, _ = self._req("POST", "/api/upload?role=sculpture", body=b"tiny")
        self.assertEqual(code, 400)
        code, _, _ = self._req(
            "POST",
            "/api/generate",
            body={"source": "uploaded", "exportMode": "invalid_mode", "voxelPitchMm": 1.2},
        )
        self.assertEqual(code, 400)
        code, _, _ = self._req(
            "POST",
            "/api/preview",
            body={"source": "catalog", "catalogPath": r"C:\Windows\System32\nope.stl"},
        )
        self.assertEqual(code, 400)


class TestWeightScalingDecimationAndCLI(unittest.TestCase):
    def test_target_weight_kg_scales_capacity_and_lid(self) -> None:
        raw = _make_synthetic_cat_raw()
        base = _manifold_to_records(generator.build_fallback_base_manifold())
        lid = _manifold_to_records(generator.build_fallback_lid_manifold())
        target_kg = 6.0
        res = generator.generate_blank(
            sculpture_records=raw,
            base_records=base,
            lid_records=lid,
            breed_name="Weight_Scaled",
            target_weight_kg=target_kg,
            voxel_pitch_mm=1.0,
            export_mode="blank",
        )
        self.assertAlmostEqual(res["metadata"]["capacity_ml"], target_kg * generator.ML_PER_KG, delta=2.0)

        # Large-scale plate positioning (> 1.0) ensures no overlap between Urn and Lid
        large_plate = generator.generate_blank(
            sculpture_records=raw,
            base_records=base,
            lid_records=lid,
            breed_name="Large_Plate",
            blank_scale=1.25,
            skip_hollowing=True,
            include_filler=False,
            export_mode="plate",
        )
        self.assertGreater(len(large_plate["stl_bytes"]), 84)

    def test_ascii_stl_and_validation_errors(self) -> None:
        ascii_stl = (
            b"solid tri\n"
            b"  facet normal 0 0 1\n"
            b"    outer loop\n"
            b"      vertex 0 0 0\n"
            b"      vertex 1 0 0\n"
            b"      vertex 0 1 0\n"
            b"    endloop\n"
            b"  endfacet\n"
            b"endsolid tri\n"
        )
        # Pad over 84 bytes so ASCII parser branch runs cleanly
        ascii_stl += b" " * 40
        rec = generator.load_stl_records(ascii_stl)
        self.assertEqual(len(rec), 1)

        with self.assertRaises(generator.GeneratorError):
            generator.load_stl_records(b"short")
        with self.assertRaises(generator.GeneratorError):
            generator.load_stl_records(Path(r"C:\definitely_missing_12345.stl"))
        with self.assertRaises(generator.GeneratorError):
            generator.normalize_sculpture(rec, target_width_mm=2.0)
        with self.assertRaises(generator.GeneratorError):
            generator.normalize_sculpture(rec, target_width_mm=5000.0)
        with self.assertRaises(generator.GeneratorError):
            generator.hollow_sculpture_with_filler(rec, wall_thickness_mm=0.2)
        with self.assertRaises(generator.GeneratorError):
            generator.hollow_sculpture_with_filler(rec, filler_height_mm=500.0)
        with self.assertRaises(generator.GeneratorError):
            generator.hollow_sculpture_with_filler(rec, voxel_pitch_mm=0.1)
        with self.assertRaises(generator.GeneratorError):
            generator.generate_blank(sculpture_records=rec, blank_scale=0.05)

    def test_scan_catalog_filters_and_finds_raw_stls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            wf = root / "Cat Urn 99 - TestBreed" / "Working Files"
            wf.mkdir(parents=True)
            # Small STL (<5MB) and *_Blank.stl should be skipped; >=5MB raw STL should be included
            (wf / "tiny.stl").write_bytes(b"\x00" * 1024)
            (wf / "TestBreed_Complete_Blank.stl").write_bytes(b"\x00" * 5_200_000)
            (wf / "TestBreed.stl").write_bytes(b"\x00" * 5_200_000)
            found = generator.scan_catalog(root)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["breedName"], "TestBreed")

    def test_decimate_and_cli_roundtrip(self) -> None:
        raw = _make_synthetic_cat_raw()
        dec = generator.decimate_records(raw, grid=0.1)
        self.assertGreater(len(dec), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_stl = tmp / "CliCat.stl"
            out_dir = tmp / "out"
            in_stl.write_bytes(generator.records_to_stl_bytes(raw, "CliCat"))
            with mock.patch.object(generator, "get_engine", return_value=generator.BlankEngine(load_real_assets=False)):
                with mock.patch.object(sys, "argv", ["generator.py", str(in_stl), "--out-dir", str(out_dir), "--pitch", "1.2"]):
                    generator._main()
            self.assertTrue((out_dir / "CliCat_Complete_Blank.stl").exists())
            self.assertTrue((out_dir / "CliCat_Lid.stl").exists())

    def test_net_base_headspace_volume_matches_above_lid_bore(self) -> None:
        delta_ml = generator.compute_net_base_headspace_ml(10.104, 11.8025, 30.5, has_real_base=True)
        self.assertGreater(delta_ml, 1.5)
        self.assertLess(delta_ml, 3.0)
        self.assertEqual(generator.compute_net_base_headspace_ml(10.104, 11.8025, 30.5, has_real_base=False), 0.0)


if __name__ == "__main__":
    unittest.main()
