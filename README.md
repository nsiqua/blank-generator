# Pet Urn Blank Generator (`blank-generator`)

Automated local 3D web studio and batch CLI for converting raw pet sculpture STL files into hollowed, base-assembled Pet Urn Blanks (`<Breed>_Complete_Blank.stl`) and matching Screw-Cover Lids (`<Breed>_Lid.stl`), ready for `pet-urn-customizer` (**Pet Urn Customizer**).

## Features
- **Automated End-to-End Pipeline:** Centers & scales raw sculptures by their **paw/lower-body Minimum Enclosing Circle** (`paw_mec`, keeping every paw inside `Base with Screw2.stl`'s `Ø 96.7 mm` flat shelf while allowing snouts/tails to overhang in midair), detects facial orientation, synthesizes a **model-adaptive 3D underbelly filler** (`1.8 mm` recessed inside the 3D body silhouette + `5°` draft + flush `Ø 56 × 1.70 mm` base-hole seal), hollows with `2.0 mm` wall thickness and an **adaptive bottom-through throat** (`Ø 55 mm` on wide models, `2.0 mm`-walled oval inside slim breeds), and assembles onto `Base with Screw2.stl`.
- **Cat & Dog Breed Auto-Discovery:** Automatically indexes raw sculptures across both `CAT URNS` and `DOG URNS` catalogs (`5–165 MB`), plus supports drag-and-drop `.stl` uploads.
- **Synchronized Screw-Cover Lid:** Scales `Bolt Flat (fixed).stl` identically with optional XY thread clearance compensation (`lid_clearance_mm`), and supports standalone Lid or combined Urn + Lid build-plate export.
- **Interactive Three.js Inspection (`http://127.0.0.1:8001`):**
  - Drag-and-drop raw `.stl` upload or breed catalog picker.
  - **Solid**, **X-Ray Cavity**, and live **Cross-Section Cutaway** (X/Y/Z slice plane slider) views.
  - One-click **Send to Customizer** export directly into `pet-urn-customizer/`.
  - One-click **Send to 3MF Generator (:8002)** export of both `<Breed>_Complete_Blank.stl` and `<Breed>_Lid.stl` directly into `bambu-3mf-generator/models/`.
- **`BLANKv1` Contract:** Stamps measured ash chamber volume (`cap_ml`), `face_deg`, `body_tris`, and `base_tris` into the 80-byte STL header with deterministic `[Body] -> [Base]` triangle ordering.

## Quick Start
```powershell
# Install dependencies (if not already installed)
pip install -r requirements.txt

# Launch the Web UI (http://localhost:8001)
python server.py

# Generate Blank + Lid + Combined Plate via CLI
python generator.py "path/to/Scottish Fold.stl" --out-dir ./output --plate

# Batch-convert an entire breed catalog directory
python generator.py --batch "C:\Users\Kasutaja\Downloads\PET URNS 1\CAT URNS" --out-dir ./output
```

## Running Tests
```powershell
python -m unittest discover -s tests -v
```
