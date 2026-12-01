# Agent Guidelines (`agent.md`)

> **Project:** Pet Urn Blank Generator (`blank-generator`)  
> **Stack:** Python 3.10+ (`numpy`, `scipy`, `trimesh`, `manifold3d`, `shapely`, `mapbox_earcut`), Vanilla JS + Three.js (`0.170.0`), Standard Library HTTP Server (`127.0.0.1:8001`).

---

## 1. Codebase Map
| File | Role | Key Responsibilities |
|---|---|---|
| `adaptive_filler.py` | Adaptive Filler & Spine-Symmetric Centering | Exact Welzl Minimum Enclosing Circle (`min_enclosing_circle`), spine-symmetric paw centering (`compute_paw_symmetry_transform`), continuous-SDF + Taubin-smoothed leg-tucked underbelly filler (`build_adaptive_filler_manifold`), and `256`-segment contoured `~50°` basal collar (`build_seal_collar`). |
| `hollowing.py` | 3D Voxelization & SurfaceNets Engine | Triangle rasterization, solid hole filling, EDT hollowing with unobstructed circular bottom throat (`_extract_main_cavity_mask`), single main-cavity connected-component filtering, `adaptive` / `frustum` outer union, and vectorized SurfaceNets extraction. |
| `generator.py` | Core Blank & Lid Pipeline + Batch CLI | STL loading/recomputing normals, `paw_mec` / `full_bbox` sculpture normalization (`normalize_sculpture`), ear/muzzle symmetry detection (`detect_face_azimuth_deg`), `BLANKv1` header formatting/parsing, `CAT URNS` + `DOG URNS` catalog discovery, `BlankEngine` singleton, and CLI/batch runner. |
| `server.py` | Local HTTP Server (`:8001`) | Serves `index.html`, readiness/catalog metadata, binary STL uploads, tagged preview STLs, full-resolution STL downloads, deployment to `pet-urn-customizer` (`/api/deploy-to-customizer`), and deployment of Blank + Lid to `bambu-3mf-generator` (`/api/deploy-to-3mf-generator`). Hot-reloads `adaptive_filler.py`, `hollowing.py`, and `generator.py` while preserving `_ENGINE`. |
| `index.html` | Single-Page 3D Studio | Dark-mode UI with Cat/Dog breed catalog + drag-drop STL upload, paw-footprint & adaptive-filler controls, live capacity readouts, and Three.js Solid / X-Ray / Cross-Section cutaway viewport. |
| `tests/test_generator.py` | Core Test Suite | Unit and HTTP integration tests covering normalization, SDF hollowing, pocket removal, `BLANKv1` partition contract, lid scaling/clearance, and server API endpoints. |
| `tests/test_adaptive_filler.py` | Adaptive Filler Test Suite | Unit and integration tests covering Welzl MEC, paw-footprint centering, zero-protrusion adaptive filler on sloped/slim dogs, flush base-hole collar, adaptive throat wall thickness, and Dog catalog API routes. |

---

## 2. Critical Technical Invariants (DO NOT BREAK)

### 2.1 Preserve Exterior Sculpture Triangles Untouched
- Raw breed sculptures (~1.8M–2.0M triangles) often have non-manifold micro-defects (`m3d.Error.NotManifold`).
- **Never** run full-mesh CSG booleans or full-mesh remeshing on the exterior sculpture. Keep exterior triangles intact (clipping only flat bottom-cap triangles inside `R < throat_radius`) and synthesize only the smooth inner cavity and filler skirt.

### 2.2 Deterministic `BLANKv1` Triangle Partition & Header Contract
- All exported Complete Blanks **must** place `[Body (outer + filler + cavity)]` triangles **FIRST** (`[0 : body_tris]`), followed by `[Base with Screw2]` triangles **SECOND** (`[body_tris : body_tris + base_tris]`).
- The 80-byte binary STL header **must** follow:
  `BLANKv1|cap_ml=<V0>|face_deg=<AZ>|body_tris=<N1>|base_tris=<N2>`
- `Base with Screw2.stl` is transformed via `_transform_base_to_blank_space()` (`-90°` XY rotation, `+(128, 128, -z_min)`) to match `pet-urn-customizer/engraver.py`.

### 2.3 Preview Triangle Tagging (`a` attribute)
- Full exports (`blank`, `lid`, `plate`) must keep the 2-byte STL attribute `a = 0`.
- Preview exports (`preview=True`) tag `a` with `TAG_OUTER=1`, `TAG_CAVITY=2`, `TAG_BASE=3`, `TAG_LID=4` so `index.html`'s `parseTaggedStl()` can render X-Ray and two-tone Cross-Section cutaway views.

### 2.4 Sub-Voxel EDT Calibration & Bottom-Through Padding
- In `hollowing.py`, pad below `z = 0` **only** inside `r_throat + wall_thickness` with zero gap across `z0_idx`, and subtract `0.5 * voxel_pitch_mm` from `distance_transform_edt` so physical wall thickness matches `wall_thickness_mm` regardless of voxel pitch.

### 2.5 Large Binary File Hygiene
- Never commit `*.stl` or `*.3mf` files. Keep `assets/` and `output/` git-ignored (`*.stl` is in `.gitignore`).

---

## 3. Development & Verification Commands
```powershell
# Run unit & integration test suite
python -m unittest discover -s "c:\Users\Kasutaja\.gemini\antigravity\scratch\blank-generator\tests" -v

# Start local Web UI on http://127.0.0.1:8001
python server.py

# CLI single-breed generation
python generator.py "path/to/Breed.stl" --out-dir ./output --plate
```
