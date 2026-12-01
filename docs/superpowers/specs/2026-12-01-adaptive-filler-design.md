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
1. **Paw-footprint centering & sizing** (`footprint_mode="paw_mec"`, default; `"full_bbox"` kept as a toggle).
   Minimum Enclosing Circle of the lower `12 %` support band is centered at `(0, 0)` and scaled to
   `Ø = 0.92 × target_width_mm` (`Ø 92 mm` at default → inside the `Ø 96.7 mm` flat base shelf). Snouts/tails may overhang.
2. **Adaptive underbelly filler** (`filler_mode="adaptive"`, default; `"frustum"` kept in Advanced).
   Filler = downward "shadow" of the torso band (`z ≤ 0.58 H`), recessed `1.8 mm` inside the 3D body surface,
   with a `5°` inward draft per mm of drop + narrow inter-leg cleft bridging, clipped to the recessed convex hull
   of the ground contact (`z ≤ 15 mm`), a `5×5`-minimum-filtered roof ceiling, and the flat base shelf (`R ≤ 48 mm`).
   Every filler voxel stays strictly inside the body silhouette and below the local roof → no back/flank protrusion.
3. **Flush base-hole seal**: `Ø 56 mm` collar for `z_local ∈ [0, base_top − z_sink]` (`1.70 mm`), coplanar with the
   base's top shelf (`Z = 11.803 mm`), hidden inside the base everywhere except where it seals the hole.
4. **Adaptive throat**: bottom opening = `Ø throat` circle ∩ points `≥ wall_thickness` inside the body's lower
   cross-section. Wide breeds keep the full `Ø 55 mm`; slim breeds get a `2 mm`-walled oval.
5. **Catalog** discovers both `CAT URNS` and `DOG URNS`.

## Components
| Unit | Change |
|---|---|
| `generator.normalize_sculpture` | `footprint_mode`; `adaptive_filler.min_enclosing_circle()` (Welzl on convex hull) |
| `adaptive_filler.build_adaptive_filler_manifold` | 3D EDT shadow + cleft bridge → SDF → SurfaceNets → manifold |
| `hollowing._build_outer_manifold` | `filler_mode`, `seal_top_mm` collar |
| `hollowing._extract_main_cavity_mask` | adaptive 2D throat mask sampled just above `seal_top_mm` |
| `BlankEngine` caches | keys include `footprint_mode`, `filler_mode`, `seal_top_mm` |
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
