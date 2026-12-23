# Multi-block dataset and model workflow

This document covers the public ports of the thesis main multi-block experiment:

- `scripts/multiblock.py` — preparation of the per-block DTM/label tiles and the
  U-Net training/inference workflow;
- `scripts/balanced.py` — the registered loss-only follow-up that weights
  negative pixels in BCE and compares validation ensembles.

Both scripts keep the original scientific algorithms (5 terrain channels,
west–east zone split, 128 px patches, U-Net, AdamW/plateau schedule, 9 m
triangular candidate lattice, balanced loss and validation gate). Survey data
paths and polygon attribute names are not embedded in the code; they are
configurable arguments. No real training is required to prepare a baseline or
to exercise the interface to `scripts/spatial_validation.py`.

## Dependencies

- Preparation and inference: `numpy`, `scipy`, `rasterio`, `shapely`, `pyshp`
  (`shapefile` module), `torch` (CUDA for training/inference), and `scikit-learn`
  (only for the historical per-pixel logistic comparator in `infer`).
- `scripts/spatial_validation.py` additionally uses its existing dependencies.
- Tests need `pytest`; the synthetic workflow test does not train and does not
  require `scikit-learn`.

## Input schemas

### DTM

A single-band GeoTIFF with finite elevation values in a defined CRS. Pixels
must be square. Negative/nodata or masked cells (and cells outside the dataset)
are treated as unobserved; terrain features are only valid where all horizon
supports are observed. Polygon coordinates must be in the **same CRS and units**
as the DTM (no reprojection is performed).

### Block polygons

One polygon per surveyed block; the union of blocks defines the valid terrain
support. Accepted vector containers:

- GeoJSON FeatureCollection (`.geojson` / `.json`),
- a single shapefile (`.shp`),
- a ZIP containing one or more shapefiles (use `--block-layer name.shp` when the
  archive has more than one; the argument matches the archive member suffix).

`--block-id-field NAME` names the property used as the block identifier (JSON
values or row labels in `split_frozen.json`). If omitted, a property named `id`,
`ID`, `block_id` or `block` is used, otherwise the 1-based feature index.

### Land-use reference polygons

Same accepted containers, passed with `--landuse` and `--landuse-layer`.
Attributes are generic:

- `--class-field FIELD` (default `LANDUSE_GR`) is the class property;
- `--positive-values` / `--negative-values` are comma-separated class values
  mapped to target `1` / `0` (defaults are the canonical thesis labels
  `Areal Dapat Ditanam` / `Areal Tidak Dapat Ditanam`);
- any other class value is ignored (target `-1`), as in the original
  `combine_targets` rule.

Example with custom schema:

```bash
python scripts/multiblock.py prepare \
  --out outputs/baseline_001 \
  --dtm /path/to/dtm.tif \
  --blocks /path/to/blocks.geojson --block-id-field block_code \
  --landuse /path/to/landuse.geojson \
  --class-field crop_class \
  --positive-values plantable \
  --negative-values not_plantable
```

When input polygons use a different attribute schema, `prepare` writes a
normalised copy at `<out>/reference_polygons.zip` with layer
`reference_landuse.shp` and canonical fields `OBJECTID` and `LANDUSE_GR`
(`Areal Dapat Ditanam` / `Areal Tidak Dapat Ditanam`). Pass that ZIP to the
existing spatial-validation shared-object audit:

```bash
python scripts/spatial_validation.py \
  --out outputs/spatial_validation/run_001 \
  --baseline-dir outputs/baseline_001 \
  --landuse-zip outputs/baseline_001/reference_polygons.zip \
  --landuse-layer reference_landuse.shp --skip-full-hashes
```

This is why the generic schema still plugs into the unchanged
`src/revision_experiments.py` audit, which reads `OBJECTID` (or `id`) and
`LANDUSE_GR`.

## CLI

### `scripts/multiblock.py`

```bash
# 1. prepare tiles, zone split, normalisation and reference ZIP
python scripts/multiblock.py prepare \
  --out <baseline-dir> --dtm <dtm.tif> \
  --blocks <blocks.geojson|zip|shp> --landuse <landuse.geojson|zip|shp> \
  [--block-layer a.shp] [--landuse-layer b.shp] \
  [--block-id-field NAME] [--class-field LANDUSE_GR] \
  [--positive-values V1,V2] [--negative-values V1,V2] \
  [--split-quantiles 0.7 0.85] [--guard-m 80] [--patch 128] \
  [--tile-size 512] [--distances 1 2 4 8 16 32] \
  [--seeds 42 137 2026] [--epochs 60] [--patience 12] [--base-filters 32]

# 2. train (CUDA only; explicit local authorisation required)
python scripts/multiblock.py train --out <baseline-dir> --authorize-local

# 3. inference, probability map, candidate lattice and evaluation
python scripts/multiblock.py infer --out <baseline-dir>

# or all three stages (train gate still applies)
python scripts/multiblock.py all --dtm ... --blocks ... --landuse ... \
  --out <baseline-dir> --authorize-local
```

Defaults mirror the thesis protocol: seeds `42,137,2026`, 60 epochs with
patience 12, 32 base filters, 128 px patches, batch 16, learning rate `1e-4`,
80 m guard each side, horizon distances up to 32 m, max 4096 training patches
per epoch, threshold fixed at 0.5 for the historical multiblock report.
`--split-quantiles` defaults to the original `0.7 0.85` support-weighted block
centroid cuts; smaller test datasets can pass two other increasing fractions
(e.g. `0.33 0.67`). The output directory must be absent or empty.

`train` refuses with exit code 2 before touching CUDA unless
`--authorize-local` is given. `infer` needs checkpoints from `train` and writes
`maps/probability.tif`, `kandidat_titik.csv`, `evaluation.json`,
`VERIFIED.json`, `HASIL.md` and `STATUS.json`.

### `scripts/balanced.py`

```bash
# initialise a fresh namespace only (dry-run default, no training)
python scripts/balanced.py --baseline <baseline-dir> --out <balanced-dir>

# train + ensemble validation gate + test diagnostic (explicit authorisation)
python scripts/balanced.py --baseline <baseline-dir> --out <balanced-dir> \
  --run-training --authorize-local
```

The CLI refuses `--run-training` without `--authorize-local` before creating the
output namespace. `initialise_experiment` symlinks baseline inputs read-only and
freezes `protocol.json` with the negative weight `n_pos/n_neg` from the baseline
TRAIN support histogram (the original balanced-loss semantics). Training runs
fresh seeds, selects checkpoints on inner-validation BCE, compares ensemble
negative Dice and positive Dice against the multiblock models on validation,
records `validation_comparison.json`, then calls the same inference/report stage
and writes `COMPLETE.json`. No array under the baseline is modified; tile SHA-256
hashes are checked before completion.

## Output contract

### Baseline directory (`multiblock.py prepare`)

| Path | Content |
| --- | --- |
| `grid.json` | `width`, `height`, `transform` (6 affine values, north-up), `crs` |
| `manifest.json` | list of `{name, row, col, height, width, valid, labeled}`; `name` is `tile_<row>_<col>` |
| `tiles/<name>/f.npy` | `(5, tile_size, tile_size)` float32: elevation, slope_deg, aspect_sin, aspect_cos, geometric exposure (`E*`) |
| `tiles/<name>/v.npy` | bool observed-valid mask (blocks ∪ observed DTM); cells outside `height/width` are false |
| `tiles/<name>/y.npy` | int8 target: `1` positive, `0` negative, `-1` unknown/conflict/outside valid |
| `tiles/<name>/split.npy` | int8 frozen baseline zone (-1 excluded, 0/1/2 zones) from the block-centroid quantiles; **spatial validation recomputes its own fold roles and ignores this file** |
| `tiles/<name>/bid.npy` | uint16 block raster index (1-based row in `split_frozen.json`); `0` outside blocks |
| `split_frozen.json` | cuts, guard, quantiles, block records with ids/coverage/centroid zone |
| `patches.json` | `{"0": [[tile_idx,row,col],...], "1": ..., "2": ...}` patch samples wholly inside each frozen zone |
| `normalization.json` | per-channel `mean`/`std` from TRAIN-zone labelled pixels only |
| `support.json` | `histogram` shape `(3,2)` `[negative,positive]` per zone, patch counts, valid cell/hectare counts |
| `protocol.json` | frozen configuration, target/claim wording and the generic input schema used |
| `source.json` | input file names/paths and SHA-256 provenance |
| `reference_polygons.zip` | normalised land-use polygons, layer `reference_landuse.shp`, fields `OBJECTID`, `LANDUSE_GR` |

`scripts/spatial_validation.py --baseline-dir <baseline>` reads
`grid.json`, `manifest.json`, `tiles/*/{y,v,f}.npy` and the baseline documents;
it accepts the directory produced here unchanged when given the normalised
reference ZIP and layer.

### Balanced directory (`balanced.py`)

The namespace contains read-only symlinks to the baseline (`tiles`,
`manifest.json`, `patches.json`, `normalization.json`, `split_frozen.json`,
`support.json`, `grid.json`), plus `protocol.json`, `models/seed_*/{history.json,
last.pt,best.pt,TRAIN_DONE.json}`, `validation_comparison.json`, and (after the
shared inference stage) `maps/probability.tif`, `kandidat_titik.csv`,
`baseline_protocol.json`, `evaluation.json`, `VERIFIED.json`, `HASIL.md`,
`STATUS.json` and `COMPLETE.json`.

## Scientific limits

- The target is a land-use reference surface, not independently field-validated
  microsite suitability; scores measure agreement with that reference.
- Reference objects can be shared across spatial roles; this is within-estate
  spatial-zone evaluation, not unseen-object or external-site generalisation.
- `E*` is a dimensionless geometric proxy, not radiation.
- Candidate points are an illustrative 9 m lattice and do not relocate existing
  palms or imply access, bench, cut-fill or operational approval.
- The tests run on tiny synthetic data only; they verify code-path and schema
  compatibility, never scientific performance.
