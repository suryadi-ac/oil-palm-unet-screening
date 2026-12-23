# Paired comparison methods: contribution scoring and layout comparison

This document describes two public, self-contained scripts ported from the
thesis analysis code:

- `scripts/contribution_scoring.py` — paired no-map candidate contribution
  scoring for frozen checkpoints;
- `scripts/compare_layout.py` — paired comparison of an expert/planned layout
  against a design layout (clipping, density, spacing, matching, corridors).

Both scripts consume explicit, configurable inputs describing a private
dataset; no paths, block identifiers, coordinates or data values are embedded
in the code. Neither script trains a model or tunes a threshold.

---

## 1. `scripts/contribution_scoring.py`

### Scientific logic retained

**Arms on one fixed common mask.** Every run is scored on the same candidate
set: candidates whose exact reference is known (`reference >= 0`) *and* whose
position belongs to the retained outer-test patch protocol. The mask is fixed
before any run is scored, so no checkpoint can shrink or grow the candidate set
by filtering. Candidates without an exact reference (unknown) are excluded from
every denominator and reported separately as `n_unknown_excluded`.

**No reference gating.** Three arms are compared:

| arm | accept rule |
|---|---|
| `rule_only` | the candidate's rule flag (`rule_selected`) |
| `model_only` | per-run candidate probability `>=` that run's frozen threshold |
| `rule_model` | `rule_selected` AND model acceptance |

The exact reference is used only to form the confusion vector
`[tn, fp, fn, tp]` (reference `1` = trainable). It never gates an arm, so the
comparison isolates what the model adds to (or removes from) the rule without
map/reference leakage.

**Contribution decomposition.** From the three confusion vectors the script
derives the counts that the thesis reports, e.g.
`model_extra_blocked_nonplantable`, `model_extra_blocked_plantable`,
`nonplantable_blocked_by_model_only`, `nonplantable_blocked_by_rule_only`,
`nonplantable_passed_by_rule_and_model`, together with shares (`pct`) over the
relevant denominators and per-arm Dice / macro-Dice / balanced accuracy.

**Checkpoint metadata and no-leakage checks.** Before any score is produced,
each run must pass strict checks (all ported from the original protocol; a
failure aborts with exit code 2 and writes no output):

- `config.fold` equals the expected fold;
- `config.plan_digest` equals the expected plan digest;
- `config.patch` equals the expected patch size;
- `channel_indices` is non-empty and its length equals both `normalization.mean`
  and `normalization.std`, with `std > 0` and finite values (train-only
  normalisation);
- the frozen threshold is in `[0, 1]`, equals both
  `evaluation.threshold_selection.frozen_threshold` and the `TRAIN_DONE` value,
  and belongs to the stored selection grid (a threshold outside the grid is
  refused);
- the declared arm matches the checkpoint configuration
  (`rot90` augmentation → `C4_rot90`, five channels → `C5_none`, otherwise
  `C4_none`);
- the stored evaluation artefact is internally consistent: `n` equals the
  confusion-matrix sum, and the stored `dice`, `dice_negative`, `macro_dice`,
  `specificity`, `balanced_accuracy`, `accuracy` agree with the stored
  confusion matrix.

**Protocol availability labels.** When a geometry JSON is supplied, candidate
eligibility is computed from the patch protocol rather than read from a column:

1. `role_at`: easting segments with a guard band around each role boundary
   (role names `train=0`, `val=1`, `test=2`; guarded/outside → `-1`);
2. patch grid lookup: `col = floor((x - x0) / res)`, `row = floor((y0 - y) / res)`,
   tile coordinates rounded down to `tile` pixels, local patch origin
   `r0 = (row mod tile) // patch * patch`;
3. a patch is *full* when `r0 + patch <= height` and `c0 + patch <= width`;
4. only full patches listed in the retained outer-test `positions` are scored;
5. every candidate gets exactly one availability label:
   `retained_outer_test_patch`, `test_role_patch_not_retained`,
   `test_role_pixel_but_no_full_patch`, `no_full_patch` or
   `outside_outer_test_role`.

**Exact reference join** (`assign_exact_reference`): point-in-polygon join with
configurable group and subtype field names. Invalid rings are repaired with
`buffer(0)` and counted; polygons whose group value matches neither the
positive nor the negative configured value are skipped and counted; a point
inside both a positive and a negative polygon is a `CONFLICT` with reference
`-1`; among same-group polygons the smallest-area polygon supplies the subtype.

**Aggregation.** Per-arm summary statistics (mean and sd of each contribution
field) are reported in `by_arm` and `aggregate.csv`.

### Inputs

`--candidates CSV` (required) — columns:

| column | required | meaning |
|---|---|---|
| `id` | yes | integer candidate id |
| `x`, `y` | yes | candidate coordinates |
| `rule_selected` | yes | 0/1 or true/false rule flag |
| `in_outer_test` | unless `--geometry` | explicit protocol membership 0/1 |
| `reference_target` | unless `--reference` | 1 plantable, 0 not, -1 unknown |
| `subtype` | no | optional subtype label |

`--predictions CSV` (required) — long form `run_id,candidate_id,probability`;
every run must provide a finite probability for every candidate id.

`--runs JSON` (required) — list of run objects (or `{"runs": [...]}`), e.g.:

```json
[
  {
    "run_id": "example_run",
    "arm": "C4_none",
    "frozen_threshold": 0.5,
    "threshold_grid": [0.3, 0.5, 0.7],
    "config": {
      "fold": 0, "plan_digest": "example-digest", "patch": 128,
      "channel_indices": [0, 1, 2, 3], "seed": 0, "augmentation": "none"
    },
    "normalization": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
    "evaluation": {
      "threshold_selection": {"frozen_threshold": 0.5, "grid": [0.3, 0.5, 0.7]},
      "test": {"metrics": {
        "n": 20, "confusion_matrix": [[8, 2], [2, 8]],
        "dice": 0.8, "dice_negative": 0.8, "macro_dice": 0.8,
        "specificity": 0.8, "balanced_accuracy": 0.8
      }}
    },
    "train_done": {"evaluation": {"frozen_threshold": 0.5}}
  }
]
```

Optional inputs:

- `--reference GEOJSON` plus `--group-field`, `--positive-value`,
  `--negative-value` and optionally `--subtype-field`: compute the exact
  reference by point-in-polygon join instead of reading `reference_target`.
- `--geometry JSON` with keys `grid` (`{"transform": [res, 0, x0, 0, -res, y0]}`),
  `manifest` (`[{"row", "col", "height", "width"}]`), `positions`
  (`[[tile_index, patch_row, patch_col], ...]`) and `plan`
  (`{"segments": [[x_start, role], ...], "guard_m": g,
  "boundaries": [{"x": xb}, ...]}`).
- `--patch` (default 128), `--tile` (default 512), `--fold`,
  `--plan-digest` — expected protocol values checked against every run.

### Usage

```sh
python scripts/contribution_scoring.py \
  --candidates candidates.csv \
  --predictions predictions.csv \
  --runs runs.json \
  --out results/contribution_run \
  --fold 0 --plan-digest example-digest --patch 128
```

Outputs (fresh `--out` directory): `summary.json` (common mask counts,
availability counts, per-run arms + contribution + validation details,
`by_arm`), `arms.csv` (one row per run), `aggregate.csv` (one row per arm).

### Limitations

- The script consumes candidate probabilities. It does not run inference, so
  pixel-level recomputation of the full outer-test confusion matrix from raw
  tile arrays is not performed; stored evaluation artefacts are validated for
  internal consistency instead (confusion matrix ↔ derived metrics ↔ `n`).
- Subtype-level confusion tables from the original source are not produced;
  subtype labels are computed by the reference join but only the aggregate arms
  and contribution counts are scored.
- Roles and patches come from the supplied geometry JSON; when geometry is
  omitted, protocol membership is accepted from the `in_outer_test` column.

---

## 2. `scripts/compare_layout.py`

### Scientific logic retained

**Clipping to a declared common support.** Every point set is clipped through:
block polygon → footprint polygon → optional feature-support polygon. The
density denominator is the area (hectares) of that common support
(`block ∩ footprint ∩ support`), reported as `common_support_ha` together with
the intermediate areas.

**Exhaustive attrition.** Each delivered point outside the common support is
attributed to exactly one exclusive reason:

- `di_luar_batas_blok` — outside the block;
- `dalam_blok_tapi_di_luar_footprint` — inside the block, outside the footprint;
- `dalam_footprint_tapi_tanpa_support` — inside the footprint, outside the
  feature support.

The three counts are checked to sum exactly to `n_missing_common_support`
(`jumlah_sama_dengan_n_missing`).

**Density.** `kepadatan_titik_per_ha_common` = common-support points / common
support hectares; `kepadatan_titik_per_ha_delivered` = delivered points / common
support hectares; `sel_common_per_titik` = common-support cells per common point
(0.25 m² cells for a 0.5 m grid — computed from the ha denominator, no raster).

**Spacing and rules.** Per kind (`flat`, `terrace`):

- nearest-neighbour spacing distribution (all delivered points and common-only
  points), reported as n / mean / sd / min / p05 / median / p95 / max;
- pair violations: unordered pairs with `d < rule - tolerance` are violations;
  pairs in `[rule - tolerance, rule)` are reported as a marginal rounding band
  (tolerance default 1 mm, because four-decimal coordinates make a nominal rule
  distance appear slightly below it);
- thresholds: `flat_spacing_m`, `terrace_spacing_m` (within kind) and
  `transition_spacing_m` (cross kind, explicit provisional rule);
- sensitivity: thresholds are *tightened* by each value in `sensitivities`
  with `tol = 0`, to separate real violations from floating-point rounding;
- compliance: neighbouring pairs are all unordered pairs with
  `d < compliance_near_mult × rule`; that multiplier is only a search window,
  because the rule has no maximum spacing. Compliance is the share of those
  pairs with `d >= rule - tolerance`, with the pair-distance p05 / median / p95
  reported alongside. `flat` and `terrace` are computed separately.

**One-to-one matching.** For each configured pair of sets, a maximum bipartite
matching (Hopcroft–Karp, `scipy.sparse.csgraph.maximum_bipartite_matching`) is
built on the graph of pairs within `match_tolerance_m`. Each point is used at
most once, so the matched count cannot be inflated by mapping one point to many.
Reported: matched count, matched share of each set, nearest-neighbour distances
in both directions, and the share of points within tolerance in each direction.

**Corridor overlap.** Two line layers are clipped to the block polygon, each
buffered by `corridor_buffer_m` (default 5 m), then compared: Dice, IoU, recall
(`1 − length of A outside corridor B / length A`), precision (`1 − length of B
outside corridor A / length B`) and symmetric Hausdorff distance. The output
notes that Hausdorff is dominated by the single farthest segment.

### Config JSON

```json
{
  "block": "block.geojson",
  "footprint": "footprint.geojson",
  "support": "optional_feature_support.geojson",
  "sets": {
    "design": {"csv": "design_points.csv", "kind_column": "kind", "label": "design"},
    "expert": {"csv": "expert_points.csv", "kind_column": "kind", "label": "expert"}
  },
  "rules": {
    "flat_spacing_m": 9.2,
    "terrace_spacing_m": 8.2,
    "transition_spacing_m": 9.2,
    "tolerance_m": 0.001,
    "match_tolerance_m": 2.5,
    "compliance_near_mult": 1.5,
    "sensitivities": [0.001, 0.01, 0.1],
    "corridor_buffer_m": 5.0
  },
  "match_pairs": [{"a": "design", "b": "expert", "tolerance_m": 2.5}],
  "corridor": {"a": "lines_design.geojson", "b": "lines_expert.geojson", "buffer_m": 5.0}
}
```

Point CSV columns: `x`, `y`, optional kind column with values `flat` or
`terrace` (or a `kind_map` translating other labels; a set without a kind
column uses `default_kind`, default `flat`). Geometry files are GeoJSON feature
collections; multipart features are unioned.

### Usage

```sh
python scripts/compare_layout.py --config comparison.json --out results/comparison_run
```

The output directory must not exist; the script refuses to overwrite results.
Outputs: `summary.json` (clip areas, per-set metrics, violations, sensitivity,
compliance, matching, corridor), `point_sets.csv` (one row per point set),
`matching.csv` (one row per matched pair).

### Limitations

- Clipping is vector-only. The original comparison also used a 0.5 m raster
  footprint mask and reported points whose centre cell was inside the footprint
  but whose vector coordinate was outside (`edge_in`); here points are
  classified purely by vector `covers`, so a small number of edge points can
  differ. Attrition, densities and all denominators are computed from the
  vector common support.
- Spacing statistics use delivered points (as in the original); densities use
  the common support.
- Terrain profile analysis of terrace lines (grade, slope samples, gaps between
  lines) and slope/exposure summaries per point are not ported.
- Corridor overlap and matching are descriptive paired comparisons, not
  significance tests; no accuracy claim is made.

---

## 3. Tests

Both scripts are covered by tiny synthetic CLI tests (no private data):

```sh
python -m pytest tests/test_contribution_scoring.py tests/test_compare_layout.py -q
```

The tests exercise the contribution decomposition on an exact confusion matrix,
reference-join priority/conflict/repair, role guard band, all four patch
availability labels, each leakage refusal route (fold, digest, patch, channels,
normalisation, threshold/grid, arm, stored artefact), the shared-mask CLI
scoring, geometry-driven availability, attrition exhaustiveness, tolerance band,
one-to-one bipartite matching, compliance, and corridor overlap.

## 4. Dependencies

- Python 3.12, `numpy`, `scipy` (spatial trees, sparse bipartite matching),
  `shapely` 2.x (point-in-polygon, buffers, hausdorff).
- No `rasterio`, `shapefile`, `torch` or training stack is required by these
  two scripts; no GPU use.
