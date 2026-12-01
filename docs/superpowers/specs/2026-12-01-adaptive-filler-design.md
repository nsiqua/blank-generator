# Adaptive Underbelly Filler & Paw-Footprint Centering — Design

> **Date:** 2026-12-01 · **Status:** Approved in chat · **Scope:** `blank-generator` (inherited by `bulk-3mf-generator`)

## Problem
The fixed circular filler frustum (`Ø 60 → 34.12 × 50 mm` at XY `(0, 0)`) was calibrated for wide sitting cats.
On slim or sloped sculptures it protrudes out of the body. Measured at `Footprint Width = 100 mm`:

- `Dachshund.stl`: lower body only `43–50 mm` wide; `11,893 mm³` of cone outside the silhouette (up to `18.9 mm`)
  and `614 mm³` piercing the sloped back.
- All 15 dog breeds protrude `5.8–29 mm`; slim cats (Sphynx, Devon Rex, Siamese, Bengal) `21–29 mm`.
- Whole-mesh bounding-box centering pushes snout-heavy dogs backwards (Dachshund paws shifted `+10.5 mm`), so the
  cone sits under the chest/shoulder instead of between the legs.
- `Base with Screw2.stl` has a fixed `Ø 53.0 mm` opening; some slim dogs' paw spans are narrower than that.

## Decisions (user-approved)
1. **Spine-symmetric paw centering & sizing** (`footprint_mode="paw_mec"`, default; `"full_bbox"` kept as a toggle).
   2D grid-deduplicated PCA (`0.04 H .. 0.45 H`) finds the torso spine and bilateral axes; lateral position is centered on
   the median of 5 mid-torso slice midpoints (preventing curled side tails from shifting `Dachshund`/`Labrador` by `3–5.4 mm`),
   longitudinal position is centered on the ground paws/rump (`z ≤ 0.12 H`), and uniform scale sets max ground-paw radius to
   `0.46 × target_width_mm` (`R_paw = 46 mm` at default → inside the `R = 48.37 mm` flat base shelf). Snouts/tails may overhang.
2. **Smooth, leg-tucked adaptive underbelly filler** (`filler_mode="adaptive"`, default; `"frustum"` kept in Advanced).
   Built from a continuous floating-point 3D distance field (`0.65 mm` pitch, `z ≤ 0.48 H`, `2.4 mm` 3D body recess, `5°`
   continuous linear draft) clipped horizontally to an `11 mm` corner-filleted, `3.4 mm` inward-tucked ankle footprint
   (`z ∈ [4, 20] mm`, skipping protruding toe claws so legs stand cleanly in 3D relief with zero skin bleed-through),
   faired with 3D Gaussian (`sigma = 1.8`) + 12-iteration volume-preserving Taubin (`λ / μ`) mesh smoothing. Every filler
   triangle stays strictly inside the body silhouette and below the local roof with porcelain-smooth curved walls.
3. **Contoured basal collar & unobstructed `Ø 53.0 mm` screw opening**: `R = 30.67 mm` collar across `z_local ≤ seal_top + 1.6 mm`
   tapering inward above `Z = 13.4 mm` at `~50°` (`slope = 0.85`) into the waist/underbelly, paired with a circular
   `eff_r_throat = 27.5 mm` throat pad through `seal_top_mm`. Guarantees `R_seam_min ≥ 26.8 mm > 26.50 mm` so zero internal
   cavity walls or flat ledges protrude into `Base with Screw2.stl`'s `Ø 53.0 mm` bottom opening.
4. **Catalog** discovers both `CAT URNS` and `DOG URNS`.

## Components
| Unit | Change |
|---|---|
| `generator.normalize_sculpture` | `footprint_mode`; `adaptive_filler.compute_paw_symmetry_transform()` |
| `adaptive_filler.build_adaptive_filler_manifold` | 3D EDT shadow + cleft bridge → SDF → SurfaceNets → manifold |
| `hollowing._build_outer_manifold` | `filler_mode`, contoured `build_seal_collar` (`~50°` bevel) |
| `hollowing._extract_main_cavity_mask` | circular bottom throat padding through `seal_top_mm` + torso-overlap check |
| `BlankEngine` caches | keys include `footprint_mode`, `filler_mode`, `seal_top_mm`, `wall_thickness_mm` |
| `server.py` / `index.html` | `footprintMode`, `fillerMode`; Dog catalog root allow-listed |

## Error handling
- Adaptive filler empty (no ground contact under torso) → collar only, no exception.
- Throat mask smaller than `Ø 20 mm` → `HollowingError` with an actionable message (adjust offsets / footprint mode).
- Invalid mode strings → `GeneratorError` (HTTP 400).

## Testing
- Synthetic slim, sloped "dog" fixture: zero filler voxels outside the sculpture's XY silhouette, none above the local roof.
- Slim fixture throat: cavity bottom stays `≥ 2 mm` inside the body; collar seals the `Ø 53 mm` hole.
- MEC unit test; paw centering test; Dog catalog discovery; API accepts/rejects modes.
- Real-data audit over all 30 Cat & Dog sculptures: protrusion = 0, watertight, single component, throat present.
