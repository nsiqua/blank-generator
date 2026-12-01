# Project Memory (`memory.md`)

> **Last Updated:** 2026-12-01  
> **Repository:** `blank-generator` (Pet Urn Blank Generator)  
> **Status:** Active (Adaptive Underbelly Filler + Paw-Footprint MEC + Cat/Dog Catalog on `:8001` & Batch CLI)

---

## 1. Project Summary
**Pet Urn Blank Generator** automates converting raw pet sculpture STLs into hollow, `pet-urn-customizer`-ready Complete Pet Urn Blanks (`<Breed>_Complete_Blank.stl`) and matching Screw-Cover Lids (`<Breed>_Lid.stl` / `<Breed>_Plate_With_Lid.stl`), replacing the manual Bambu Studio + Chitubox workflow.

---

## 2. Measured Ground-Truth Domain Facts (From `Scottish Fold` & `CAT URNS`)
- **Raw Breed STLs:** Typically ~1.87M–1.99M triangles, normalized unit bounding spans (`max XY ~ 0.51–0.82`, `Z ~ 0.98`); 12 of 15 cat breed raw STLs had `m3d.Error.NotManifold` solely due to 1–15 flipped triangles or folded duplicate fins (`0` open boundary edges across all 15 breeds). `repair_records_to_manifold()` repairs all 15 breeds to `m3d.Error.NoError`.
- **`Base with Screw2.stl`:** `3,679,726` triangles, manifold, outer $\varnothing\,99.36\text{ mm}$ ($R = 49.68\text{ mm}$), top flat shelf $R \in [26.50, 48.38]\text{ mm}$, $Z \in [-5.7975, +6.0050]\text{ mm}$ (height $11.803\text{ mm}$).
- **`Model Filler.stl`:** Raw frustum `50 × 50 × 50 mm` ($R_{\text{bot}}=25\text{ mm} \to R_{\text{top}}=14.22\text{ mm}$, non-manifold); scaled to `60 × 60 × 50 mm` ($R_{\text{bot}}=30.0\text{ mm} \to R_{\text{top}}=17.06\text{ mm}$) in manual workflow. Replaced in `hollowing.py` with a parametric watertight frustum unioned via 3D CSG.
- **`Bolt Flat (fixed).stl`:** `2,836` triangles, watertight manifold, $\varnothing\,64.61 \times 8.78\text{ mm}$ centered at $(128, 128)$, $Z \in [0, 8.78]\text{ mm}$.
- **Assembly Offsets:** Body centered at $XY = (128, 128)\text{ mm}$ and sunk to $Z = 10.104\text{ mm}$ ($1.70\text{ mm}$ overlap into the base top face at $Z = 11.803\text{ mm}$).
- **Compatibility Fix vs. Bambu Studio:** Manual Bambu Studio exports of `Scottish Fold complete BLANK.stl` placed `[Base]` before `[Cat Body]` and had no metadata header. `blank-generator` enforces `[Body FIRST] -> [Base SECOND]` + an 80-byte `BLANKv1` header (`BLANKv1|cap_ml=...|face_deg=...|body_tris=...|base_tris=...`).

---

## 3. Architecture Decisions
1. **Watertight 3D CSG Hollowing (`hollowing.py`):**
   - Repairs minor winding/folded-fin defects in raw sculptures (`repair_records_to_manifold`) and computes the exact 3D CSG union `man_outer = (man_sculpt + man_filler) - cut_box` in `manifold3d`, eliminating sawtooth gaps where the filler frustum meets the cat's paws.
   - Extracts the strict 3D interior voxel mask and computes a calibrated 3D Euclidean Distance Transform (`dist_mm >= wall_thickness_mm`) with open throat padding (`R <= r_throat + wall_thickness_mm`).
   - Removes $2 \times 2$ diagonal voxel checkerboards (`_remove_grid_checkerboards`), extracts a closed 2-manifold cavity plug (`man_cav`) extending slightly below $z = 0$, and performs exact 3D CSG subtraction `man_hollow = man_outer - man_cav`.
   - Partitions `man_hollow` into `outer_records` and `cavity_records` via `mesh.run_original_id` and cleans `float64 -> float32` rounding slivers (`_clean_float32_slivers`), yielding a **single connected, watertight 2-manifold body (`open_edges = 0`, `nm_edges = 0`, `n_comp = 1`, `signed_vol > 0`)** that slices cleanly at every layer in Bambu Studio without auto-repair normal inversion or solid bridging across the cavity.
2. **Throat-Only Bottom Padding:** Padding below `z = 0` is restricted to `R <= r_throat + wall_thickness` inside the solid footprint so the bottom opening exits cleanly at `Ø 55.0 mm` over the base's `Ø 53.0 mm` hole while wide outer paws retain a `2.0 mm` floor sitting flush on the base shelf.
3. **Tagged Preview STL & Hot-Reload:** Preview STLs use the 2-byte binary STL `a` attribute (`1=outer, 2=cavity, 3=base, 4=lid`) so `index.html` renders Solid, X-Ray Cavity, and Two-Tone Cross-Section Cutaway modes from a single `model/stl` response. `server.py` hot-reloads both `hollowing.py` and `generator.py`.
4. **Shared `Base with Screw2.stl`:** Referenced from sibling `../pet-urn-customizer/Base with Screw2.stl` to avoid duplicating 184 MB on disk; `Bolt Flat (fixed).stl` and `Model Filler.stl` live in `assets/`.
5. **High-Throughput Pipeline Optimization (`hollowing.py` & `generator.py`):**
   - **64-Bit Integer Topology Hashing:** Replaced all 12-byte/16-byte/24-byte `np.void` `np.unique` sorts in `repair_records_to_manifold`, `_repair_component_faces`, and `_clean_float32_slivers` with 64-bit integer SIMD radix sorts (`_dedup_float32_vertices`, `(e_min << 32) | e_max`, and 64-bit face hashes), accelerating vertex/edge/face topology passes by `3.5x–4x` while preserving original vertex ordering when no duplicates exist.
   - **Tight Cropped 3D ROI Cavity Extraction:** `_build_closed_cavity_manifold` crops the 3D voxel grid to the tight bounding box of `kept_closed` (`+5` voxels margin) before running the dual 3D Euclidean Distance Transforms and Gaussian smoothing, cutting cavity extraction time by `3.6x` (`3.5s -> 0.96s`) with identical output.
   - **2-Stage Memoization Cache (`_outer_cache` & `_hollow_cache`):** `BlankEngine` caches the normalized sculpture and repaired outer manifold (`_outer_cache`, independent of `voxel_pitch_mm` and `preview`) as well as the hollowed body (`_hollow_cache`). Generating a full-resolution `0.65 mm` export right after a `1.2 mm` preview reuses the outer manifold directly (skipping the 2M-triangle normalization, mesh repair, and filler CSG union), and subsequent exports (**Download Lid**, **Download Plate**, **Send to Customizer**, **Send to 3MF Generator**) complete in `< 0.5–1.5s`.

6. **Model-Adaptive Underbelly Filler, Paw-Footprint MEC & Slim-Breed Base Seal (`adaptive_filler.py`, `hollowing.py`, `generator.py`):**
   - **Paw-Footprint MEC (`footprint_mode="paw_mec"` default):** Computes Welzl's exact Minimum Enclosing Circle on the lower `12%` support band (`z <= 0.12 H`), centers `(cx, cy)` at `(0, 0)`, and scales uniformly to `0.92 * target_width_mm` (`Ø 92 mm` at default `100 mm`), keeping all paws inside `Base with Screw2.stl`'s `Ø 96.74 mm` flat top shelf while allowing long snouts/tails (`Dachshund`, `German Shepherd`, `Doberman`) to overhang naturally in midair (`"full_bbox"` retained as an optional mode).
   - **3D Torso-Shadow & Cleft-Bridging Filler (`filler_mode="adaptive"` default):** Derives the underbelly pedestal directly from the sculpture's 3D solid (`z <= 0.58 H`, recessed `>= 1.8 mm` inside the 3D surface and XY silhouette, projected downward with a `5°` draft angle, bridged across narrow inter-leg clefts, clipped to the recessed ground-paw convex hull and a `5×5`-minimum-filtered roof ceiling). Guarantees `0` voxels outside the 2D silhouette or above the roof across all 30 Cat & Dog sculptures (`"frustum"` retained in Advanced settings).
   - **Flush `Ø 56 × 1.70 mm` Base-Hole Seal & Adaptive Throat:** Unions a `R = 28.0 mm` collar (`z_local ∈ [-0.2, base_top_z - z_sink_mm]`) coplanar with the base's flat top shelf (`Z_blank = 11.803 mm`, `1.32 mm` above the `8.78 mm` screw lid) and derives `throat_pad_xy` from `solid_interior` just above the collar (`z_ref`), preserving the full `Ø 55 mm` circular throat on wide models and narrowing into a `>= 2.0 mm`-walled oval throat inside slim breeds (`Cane Corso`, `Doberman`, `Dachshund`).
   - **Multi-Catalog Discovery (`CATALOG_ROOTS`):** Scans both `CAT URNS` and `DOG URNS` (`5–165 MB` raw sculptures, excluding pre-assembled `> 165 MB` blanks/customer urns). Automatically inherited by `bulk-3mf-generator (:8003)`.
