# Product Requirements Document (`prd.md`)

> **Product Name:** Pet Urn Blank Generator (`blank-generator`)  
> **Document Version:** 1.0 (MVP)  
> **Date:** 2026-11-16  
> **Status:** Active MVP

---

## 1. Overview & Vision
**Pet Urn Blank Generator** automates the preparation of 3D-printable, hollow pet urn blanks and matching screw-cover lids from raw pet sculpture STL files. Previously, creating each breed blank required a multi-step manual workflow across Bambu Studio and Chitubox (scaling raw sculptures, merging `Model Filler.stl`, running 2.0 mm `Bottom through` hollowing, assembling with `Base with Screw2.stl`, and pairing `Bolt Flat (fixed).stl`).

This application unifies that pipeline into a single local Python + Three.js studio and batch CLI that produces deterministic, `pet-urn-customizer`-compatible binary STL blanks (`BLANKv1` header contract) and matching screw lids in seconds.

---

## 2. Target Users & Use Cases
- **Primary User (Maker / Catalog Operator):** Converts raw cat/dog breed sculptures (e.g., 15 cat breeds and 15 dog breeds) into hollowed, base-assembled blanks and matching lids without touching Bambu Studio or Chitubox.
- **Downstream Consumer (`pet-urn-customizer` / Pet Urn Customizer):** Consumes generated `<Breed>_Complete_Blank.stl` files with deterministic triangle partitioning (`[Body] -> [Base]`) and `BLANKv1` header metadata (`cap_ml`, `face_deg`, `body_tris`, `base_tris`) to support automatic weight scaling and front-aligned text engraving across all breeds.

---

## 3. MVP Feature Set

### 3.1 Input Handling & Reusable Component Defaults
- **Raw Sculpture Input:** Select from auto-discovered breed folders (`CAT URNS` / `models/`) or upload any `.stl` via drag-and-drop.
- **Pre-Hollowed Bypass:** Optional "Skip Hollowing" toggle for sculptures already hollowed externally.
- **Mechanical Components:** Auto-loads `Base with Screw2.stl` (from `assets/` or sibling `pet-urn-customizer/`) and `Bolt Flat (fixed).stl` (from `assets/`), with custom STL overrides via UI upload and procedural manifold fallbacks for headless tests.

### 3.2 Parametric Scaling, Alignment & Filler Bridging
- Uniformly scales max XY footprint to `target_width_mm` (default `100.0 mm`), centers XY, grounds `Z_min = 0`, and sinks onto the base top shelf at `z_sink_mm` (default `10.104 mm`).
- Merges a parametric watertight filler frustum (default `Ø 60.0 -> Ø 34.12 × 50.0 mm`) to bridge gaps between paws/legs and seal over the `Ø 53 mm` base opening.
- Automatically estimates facial symmetry azimuth (`detect_face_azimuth_deg`) from ear tips and muzzle protrusion.

### 3.3 3D SDF "Bottom-Through" Hollowing (`hollowing.py`)
- Preserves **100% of the exterior sculpture triangles untouched** (no loss of fur/ear detail).
- Voxelizes the merged sculpture + filler onto a 3D grid, runs Euclidean Distance Transform (`scipy.ndimage.distance_transform_edt`) with sub-voxel `-0.5 * pitch` surface calibration, and extracts a smooth 2-manifold inner shell via vectorized Naive SurfaceNets.
- **Keep Main Cavity Only:** Connected-component labeling (`scipy.ndimage.label`) discards isolated pockets inside ears, paws, or tails.
- **Bottom-Through Throat:** Opens a circular `Ø 55.0 mm` (`R = 27.5 mm`) throat at `z = 0` matching `Base with Screw2.stl`'s `Ø 53.0 mm` (`R = 26.5 mm`) threaded collar, while giving wider outer paws a solid `2.0 mm` floor against the base shelf.

### 3.4 Matching Screw-Cover Lid & Export Modes
- Computes exact internal chamber capacity (`mL` / `fl oz`) and recommended pet live weight (`44.0 mL/kg`).
- Synchronizes uniform `blank_scale` (or `target_weight_kg` override) across both the Complete Blank and `Bolt Flat (fixed).stl`, with optional radial XY `lid_clearance_mm` compensation.
- **Exports:**
  1. `<Breed>_Complete_Blank.stl` (`BLANKv1` header, `[Body tris] + [Base tris]`)
  2. `<Breed>_Lid.stl` (`LIDv1` header)
  3. `<Breed>_Plate_With_Lid.stl` (Urn + Lid side-by-side on the build plate)
  4. One-click **Send to Customizer** saving directly to `pet-urn-customizer/`.
  5. One-click **Send to 3MF Generator** saving both Blank and Lid directly to `bambu-3mf-generator/models/`.

### 3.5 Interactive 3D Inspection (`index.html`)
- Z-up Three.js viewport with `220 × 220 mm` build-plate grid.
- **Solid**, **X-Ray Cavity** (translucent blue outer shell + glowing orange inner cavity), and **Cross-Section Cutaway** (live X/Y/Z clipping plane slider with two-tone exterior/interior coloring).
- Quick camera presets (`3/4 View`, `Bottom Throat`, `Top`).

---

## 4. HTTP API Contract (`server.py` on `:8001`)
| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Serves `index.html`. |
| `/api/status` | `GET` | Readiness, loaded base/lid status, defaults, and uploaded filenames. |
| `/api/catalog` | `GET` | Lists discovered raw sculpture STLs in breed folders. |
| `/api/upload?role=sculpture\|base\|lid` | `POST` | Binary STL upload (`application/octet-stream`, `X-Filename` header). |
| `/api/preview` | `POST` | Returns fast tagged binary STL preview + geometry/capacity metadata headers. |
| `/api/generate` | `POST` | Returns full-resolution Blank, Lid, or Plate binary STL. |
| `/api/deploy-to-customizer` | `POST` | Exports full-resolution Blank directly to `pet-urn-customizer/`. |
| `/api/deploy-to-3mf-generator` | `POST` | Exports full-resolution Blank and Lid directly to `bambu-3mf-generator/models/`. |
