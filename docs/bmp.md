# BMP agronomy stages: flat 9.2 m lattice, terrace 8–12 m rows, bounded revision

This page documents the deterministic BMP stages ported from the thesis scripts into portable
public modules. They take a **standard local terrain input** — a north-up DTM GeoTIFF plus
block/positive/exclusion polygons (GeoJSON, or a zipped shapefile with a configurable layer
suffix) — and write points, alignments, residual-class rasters and summaries to an output
directory. There is no workbook, no private path, no block name and no stored coordinate: every
input is a command-line argument.

The stages are *design proposals*, not operational plans. Nothing here is field- or
engineering-approved, and every point and line is written with `field_approved = false`.

## Modules

| file | role |
| --- | --- |
| `src/bmp_common.py` | BMP constants (9.2 / 8.2 / 8–12 m band, 10 m target), pure helpers (`deg_to_pct`, `pct_to_deg`, `cell_ha`, `px_to_xy`, `cumlen`, `simplify_runs`, `gradient_components`, `slope_percent`, `synth_plane`), vector/IO helpers (`read_polygons`, `split_landuse`, `block_attributes`, `load_rules`, `load_dtm`, `load_mask`, `write_feature_collection`), and the shared `TerrainContext` |
| `src/bmp_flat.py` | flat/undulating stage: residual class raster (0–6), global equilateral 9.2 m lattice enumeration, retained-point CSVs/GeoJSON, status raster, per-block accounting, geometry self-checks |
| `src/bmp_terrace.py` | terrace stage: `ExactRef` / `SpatialHash` reference checks, contour marching along elevation, coverage gap fill, 8.2 m planting points, residual classes 7–10, `load_scene`, `generate_proposal`, `partition_terrace`, exports, synthetic test suite |
| `src/bmp_revision.py` | bounded revision: same-level stitching (≤ 8 m gaps), gap fill of > 12 m cells, new points on lines without points, residual partition, geometry/point audits, TERBIT/KARANTINA gates, exports |
| `scripts/bmp_flat.py` | CLI for the flat stage |
| `scripts/bmp_terrace.py` | CLI for the terrace stage |
| `scripts/bmp_revision.py` | CLI for the revision stage |
| `tests/test_bmp_fixtures.py` | shared synthetic build helpers (plane DTM, block/feature writers) — not a test module |
| `tests/test_bmp_flat.py`, `tests/test_bmp_terrace.py`, `tests/test_bmp_revision.py` | unit tests on synthetic inputs and end-to-end CLI tests |

Dependencies: numpy, scipy (`ndimage`, `sparse.csgraph`, `spatial.cKDTree`), rasterio,
shapely, contourpy, pyshp (`shapefile`, only for zipped shapefiles) — all already in
`requirements.txt`. No torch, no GPU, no training.

## Commands

```bash
# 1. flat stage: residual classes + retained 9.2 m points
python scripts/bmp_flat.py \
  --dtm input/dtm.tif --blocks input/blocks.geojson \
  [--excluded input/excluded.geojson] [--positive input/positive.geojson] \
  --out outputs/bmp_flat

# 2. terrace stage: 8–12 m rows on elevation contours + 8.2 m points
python scripts/bmp_terrace.py \
  --dtm input/dtm.tif --blocks input/blocks.geojson \
  [--excluded input/excluded.geojson] [--flat-csv outputs/bmp_flat/titik_datar_dipertahankan.csv] \
  --out outputs/bmp_terrace

# 3. revision: stitch, gap fill, new points, residual partition
python scripts/bmp_revision.py \
  --dtm input/dtm.tif --blocks input/blocks.geojson \
  --terrace-geojson outputs/bmp_terrace/teras_alignments_EPSG32650.geojson \
  --terrace-points-csv outputs/bmp_terrace/titik_teras_EPSG32650.csv \
  --out outputs/bmp_revision
```

`--blocks` accepts a GeoJSON FeatureCollection or a `.zip` shapefile with `--block-suffix`;
without `--positive`/`--excluded` the block polygons are positive and a `--landuse-suffix`
layer, when given, is split on `--landuse-key` / `--positive-value`. The DTM must be single-band,
north-up and square-pixel; the 0.5 m native resolution is only a convention — areas are computed
with `cell_ha(res_m)` from the actual pixel size. `--epsg` overrides the code in output file names.
All three scripts accept `--quiet` and print progress to stderr otherwise.

## Inputs

* **DTM** — single-band GeoTIFF; NoData (and non-finite values) mark non-observed terrain.
* **blocks** — one polygon per block, with an id and name attribute (`--block-id-key`,
  `--block-name-key`; falling back to common alternatives when the columns differ).
* **positive / excluded** — optional polygon layers of plantable and excluded ground. Exact
  polygons are authoritative: points and 0.25 m line samples must lie inside the block
  footprint, inside positive ground and outside every exclusion.
* **domain / support rasters** (terrace stage) — optional. `--domain-raster` supplies the
  previous status raster and its class-3 pixels become the terrace domain; otherwise the domain
  is rebuilt from the DTM as `15% < slope ≤ 40%` inside allowed block ground.
  `--support-raster` overrides the design support; the default is rebuilt from the DTM.
* **flat points** (terrace stage) — optional CSV of retained flat points (`x,y`), seeded into
  the same spatial hash so flat↔terrace pairs keep the provisional 9.2 m rule.

## Algorithm summary (port of the thesis logic)

### Flat stage (9.2 m triangular lattice)

* Clean boundary convention: flat `slope ≤ 15%`, terrace `15% < slope ≤ 40%`, steep `> 40%`
  (percent = `tan(deg)·100`, boundary tests at 15.0 / 15.0000001 / 40.0 / 40.0000001).
* One shared global equilateral lattice, spacing 9.2 m, single phase across all blocks
  (row offset `dy = s·√3/2`, alternating half-spacing). A node survives when its pixel is in
  the block raster and its coordinates pass the exact polygon checks.
* Pixel classes: `0` unsupported, `1` prohibited/non-plantable, `2` steep, `3` terrace-required
  (left ungenerated here), `6` flat candidate, `255` outside the block domain. Classes `4`
  (E* below train p25) and `5` (model probability < 0.5) are applied **only** when an evidence
  raster + `--theta` and/or a probability raster are supplied; a non-finite probability under
  support is an error, as in the thesis generator. Without them the summary records
  `evidence_gate = not_applied` / `probability_gate = not_applied`.

### Terrace stage (8–12 m rows, 8.2 m points)

* Row **shape** follows genuine elevation contours of the smoothed DTM (`LEVEL_FIELD =
  "elevation"`; an exact anisotropic cross-slope field is kept as the alternative). A fixed
  elevation step cannot hold the 8–12 m band (a 20% plane would give 50 m rows), so spacing is
  enforced independently.
* Row **spacing**: per block, one march over the whole design support (`TARGET_SPACING = 10`,
  `MIN_ROW_SPACING = 8`, `MAX_ROW_SPACING = 12`). Candidate contours step every 0.25 m; a run is
  accepted only when every vertex is ≥ target from every already-accepted row (Euclidean
  distance field) and the run is at least 12 m long. Accepted rows are ordered downhill→uphill.
* Design support = domain band ∪ permitted, non-steep (smoothed slope 15–40%), in-block ground
  within a 12 m apron of the band. It is a modelling aid that lets narrow ribbons carry rows;
  reported areas stay on the untouched band.
* Gap fill inserts contour rows into residual components farther than 12 m from any row, up to
  two rounds (each ≥ 12 m, 8 m clearance).
* Lines are clipped to the exact source geometry at 0.25 m samples; clipped runs shorter than
  12 m are rejected and recorded.
* Planting points advance by **8.2 m Euclidean chord** (not chainage) along each accepted line,
  starting at 0.5 m; a candidate that conflicts is nudged along the line in 0.5 m steps up to
  6 m, then either accepted or recorded as a spacing/source rejection. One incremental spatial
  hash holds retained flat points (9.2 m flat–flat, 8.2 m terrace–terrace, 9.2 m flat–terrace
  provisional rule) and checks the nearest point **per kind**.
* Residual partition of the old class 3 (0.5 m raster): `7` corridor ≤ 5 m (half target, not a
  bench), `8` 5–12 m, `9` > 12 m unresolved gap, `10` component smaller than 400 px.

### Revision stage (two bounded fixes)

* **Stitching**: same-level endpoint pairs with 0.25–8.0 m gaps (≤ 600), sorted by gap, each
  endpoint used once. Admissible only when the 0.5 m bridge samples lie in design support,
  inside block/positive geometry and outside exclusions, stay within 1.0 m of the stored level,
  and stay on ≤ 40% slope. Hairpins are rejected by `merged_self_clearance` (samples more than
  16 m apart in chainage that come within 8 m of each other). Each merged line is re-audited
  (`stitched_line_ok`: 0.25 m support, source geometry, level, slope, self-clearance) and rolled
  back to its source lines when it fails.
* **Gap fill**: per block window over the terrace domain, contour rows inserted from the
  elevation field for residual components farther than 12 m from any row, up to 4 rounds, then
  validated by `apply_fill` (≥ 12 m, inside source geometry, in support, ≥ 8 m from every
  existing row).
* **Points**: new points placed at 8.2 m chord only on lines that do not already own points
  (a merged line inherits its sources' points), with the same hash seeded by retained points
  and retained flat points. Frozen points are never moved or deleted.
* Gates are recorded as counts: lines without points, lines outside support/source, lines on
  > 40% slope, terrace–terrace pairs under 8.2 m, flat–terrace pairs under 9.2 m, leftover
  class 3. Status is `TERBIT` when every gate is zero, else `KARANTINA`.

## Outputs

Flat stage (`--out`): `titik_awal_semua.csv`, `titik_datar_dipertahankan.csv`,
`titik_awal_semua_EPSG<epsg>.geojson`, `titik_datar_dipertahankan_EPSG<epsg>.geojson`,
`status_residual_EPSG<epsg>.tif` (uint8, nodata 255), `akuntansi_residual_per_blok.csv`,
`ringkasan_desain.json`, `uji_sintetik.json`.

Terrace stage: `teras_alignments_EPSG<epsg>.geojson`, `teras_alignments.csv`,
`titik_teras_EPSG<epsg>.csv`, `titik_teras_EPSG<epsg>.geojson`,
`titik_gabungan_datar_teras.csv`, `status_teras_EPSG<epsg>.tif` (classes 7–10, nodata 255),
`akuntansi_teras_per_blok.csv`, `ringkasan_teras.json` (plus `uji_sintetik_teras.json` unless
`--no-synthetic-tests`).

Revision stage: `teras_revisi_EPSG<epsg>.geojson`, `teras_revisi.csv`,
`titik_teras_revisi_EPSG<epsg>.csv`, `titik_teras_revisi_EPSG<epsg>.geojson`,
`titik_gabungan_datar_teras_revisi.csv`, `sisa_teras_EPSG<epsg>.tif`,
`sambungan_diterima.csv`, `isi_celah_ditolak.csv`, `titik_revisi_ditolak.csv`,
`ringkasan_revisi.json` (`sebelum` / `reparasi` / `sesudah` / `audit` / `gerbang` / `status`).

GeoJSON layers carry an explicit EPSG CRS block; point and line properties include
`field_approved = false`.

## Residual classes

| code | meaning |
| --- | --- |
| 0 | unsupported (in block, no terrain support) |
| 1 | prohibited reference / non-plantable (outside positive or inside exclusion) |
| 2 | steep > 40% — not planted |
| 3 | terrace required (15–40%) — before terrace generation |
| 4 | flat, E* below threshold (only with the evidence gate) |
| 5 | flat, model probability below threshold (only with the probability gate) |
| 6 | flat candidate domain |
| 7 | terrace corridor, ≤ 5 m from a generated row |
| 8 | terrace between rows, 5–12 m |
| 9 | terrace unresolved gap, > 12 m |
| 10 | terrace component smaller than the 400 px minimum |
| 255 | outside the block domain |

## Tests

```bash
PYTHONPATH=<runtime deps> .venv/bin/python -m pytest \
  tests/test_bmp_flat.py tests/test_bmp_terrace.py tests/test_bmp_revision.py -q
```

25 tests: geometry self-checks and class boundaries; lattice spacing and exclusion rejection;
the ported terrace synthetic suite (contour axes, 22% plane marching, factory-of-pairs clearance,
exclusion clipping, monotone gap fill, chord-vs-chainage, class boundaries); module-level row
and point generation on a 22% plane with measured 8–12 m row gaps; partition; stitch
acceptance/rejection (6 m accept, out-of-support, exclusion, > 8 m, hairpin, level difference);
merge/rollback; gap-fill validation and 8 m clearance; revision point placement with the shared
hash and owned-line skip; and three end-to-end CLI runs from synthetic DTM + GeoJSON polygons to
point/line outputs (including clipping around an exclusion hole and the revision chain).

## Limitations and scope

* Deterministic geometry only. The thesis gates that need prepared-tile E* and a trained model
  probability raster are optional inputs; no training runs here.
* NOT claimed (same list as the thesis scenario): bench width, cut/fill volumes, riser geometry,
  longitudinal grade, drainage, soil stability, field or engineering approval, learned terrace
  geometry, or any E* improvement.
* The flat↔terrace transition spacing (9.2 m) is a **provisional, non-BMP** rule.
* The 5 m corridor / 12 m gap classes are coverage bookkeeping, not bench geometry.
* `MIN_RUN_LEN = 12 m`, `MIN_COMP_PX = 400 px` and the 12 m apron are algorithmic guards, not
  BMP requirements.
* Coverage is exact on source polygons with no buffer; the pixel-centre raster can differ at
  sub-pixel boundaries, so per-block accounting rounds raster areas to hectares at the actual
  pixel size.
* The revision stage repairs only within its two bounded moves; a `KARANTINA` status means it
  could not make the frozen design pass every gate, not that the design is invalid.
