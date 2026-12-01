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
- **Raw Sculpture Input:** Select from auto-discovered breed folders (`CAT URNS` + `DOG URNS` + `models/`, `5–165 MB`) or upload any `.stl` via drag-and-drop.
- **Pre-Hollowed Bypass:** Optional "Skip Hollowing" toggle for sculptures already hollowed externally.
- **Mechanical Components:** Auto-loads `Base with Screw2.stl` (from `assets/` or sibling `pet-urn-customizer/`) and `Bolt Flat (fixed).stl` (from `assets/`), with custom STL overrides via UI upload and procedural manifold fallbacks for headless tests.

### 3.2 Spine-Symmetric Paw Alignment & Model-Adaptive Underbelly Filler
- **Spine-Symmetric Paw Alignment (`footprint_mode="paw_mec"` default):** Centers laterally on the torso's bilateral spine axis (median of 5 mid-torso slice midpoints, immune to curled side tails) and longitudinally on the ground paws/rump (`z <= 0.12 H`), scaling uniformly so `R_paw_max = 0.46 × target_width_mm` (`46.0 mm` at default `100.0 mm`, safely inside `Base with Screw2.stl`'s `R = 48.37 mm` flat shelf while allowing snouts/tails to overhang in midair; `"full_bbox"` toggle retained). Grounds `Z_min = 0` and sinks onto the base shelf at `z_sink_mm` (`10.104 mm`).
- **Model-Adaptive Underbelly Filler (`filler_mode="adaptive"` default):** Synthesizes a watertight, porcelain-smooth 3D underbelly pedestal from a continuous floating-point SDF (`z <= 0.48 H`, `2.4 mm` 3D recess, `5°` draft), tucked `3.4 mm` behind/inside the `11 mm` corner-filleted ankle footprint (`z ∈ [4, 20] mm`) and finished with volume-preserving Taubin (`λ / μ`) mesh fairing plus a `256`-segment `~50°` contoured basal collar (manual circular frustum `Ø 60.0 -> Ø 34.12 × 50.0 mm` retained under Advanced settings).
- Automatically estimates facial symmetry azimuth (`detect_face_azimuth_deg`) from ear tips and muzzle protrusion.

### 3.3 3D SDF "Bottom-Through" Hollowing (`hollowing.py`)
- Preserves **100% of the exposed exterior sculpture detail untouched**.
- Voxelizes the merged sculpture + filler onto a 3D grid, runs Euclidean Distance Transform (`scipy.ndimage.distance_transform_edt`), and extracts a smooth 2-manifold inner shell via vectorized Naive SurfaceNets.
- **Keep Main Cavity Only:** Connected-component labeling (`scipy.ndimage.label`) discards isolated pockets inside ears, paws, or tails.
- **Unobstructed Circular Bottom-Through Throat:** Opens a clean circular `Ø 54–55 mm` (`R_min >= 26.8 mm > 26.5 mm`) throat across the base seam on both wide and slim breeds, tapering smoothly up into the underbelly chamber with zero internal cavity walls or ledges protruding over `Base with Screw2.stl`'s `Ø 53.0 mm` screw hole.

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
