#!/usr/bin/env python3
"""Paired no-map candidate contribution scoring for frozen checkpoints.

Public research code porting the checkpoint contribution protocol:

- every run is scored on ONE fixed common candidate mask (exact reference
  present AND inside the retained outer-test patch positions), so no run can
  change the candidate set by filtering;
- candidates without an exact reference (unknown) are excluded from the
  denominator and reported separately, never counted as any subtype;
- the exact reference is used ONLY to score the arms.  rule_only,
  model_only and rule+model are gated by the rule flag and/or the run's own
  frozen threshold, never by the reference;
- each run's checkpoint metadata must pass strict leakage checks before any
  score is produced: fold, plan digest, patch size, channel/normalisation
  consistency (train-only normalisation, std > 0), a frozen threshold that
  equals the stored evaluation and belongs to the stored selection grid, and a
  declared arm that matches the checkpoint configuration;
- stored evaluation artefacts are checked for internal consistency
  (confusion matrix vs. its derived metrics, n).

No training, no threshold tuning and no inference is performed here: the
caller supplies candidate positions, per-run candidate probabilities and run
metadata as explicit, configurable inputs.  Pixel-level recomputation of the
full outer-test confusion matrix requires the raw tile arrays and is out of
scope for this generic implementation (see docs/comparison.md).

Inputs (CLI):
  --candidates CSV   id,x,y,rule_selected[,in_outer_test,reference_target,subtype]
  --predictions CSV  run_id,candidate_id,probability
  --runs JSON        run metadata (checkpoint config, normalisation, threshold,
                     stored evaluation / train_done artefacts)
  --out DIR          fresh output directory
  optional --reference GEOJSON  exact reference polygons with configurable
                     group/subtype fields (replaces reference_target column)
  optional --geometry JSON      grid + manifest + retained test positions +
                     role plan; computes protocol availability from geometry
                     instead of the explicit in_outer_test column.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

DEFAULT_PATCH = 128
DEFAULT_TILE = 512
ROLE_TEST = 2
ROLE_NAMES = {0: "train", 1: "val", 2: "test"}
ARM_NESTED = "C4_none"
ARM_FIVE_CHANNEL = "C5_none"
ARM_ROT90 = "C4_rot90"
ARM_ORDER = (ARM_NESTED, ARM_FIVE_CHANNEL, ARM_ROT90)
CONFLICT_SUBTYPE = "CONFLICT"
NO_POLYGON_SUBTYPE = "NO_POLYGON"


class LeakageError(ValueError):
    """Checkpoint metadata failed a protocol / no-leakage check."""


# ------------------------------------------------------------------- tiny helpers
def jnum(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, allow_nan=False, default=jnum)
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path = Path(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def pct(a, b):
    return None if not b else round(100.0 * a / b, 4)


def _as_bool(value, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"cannot parse boolean for {field}: {value!r}")


def _as_int(value, field: str) -> int:
    text = str(value).strip()
    if text == "":
        raise ValueError(f"missing value for {field}")
    return int(float(text))


def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------ arm scoring logic
def arm_metrics(name: str, c) -> dict:
    """Confusion vector c = [tn, fp, fn, tp] against exact reference (1=trainable)."""
    tn, fp, fn, tp = (int(v) for v in c)
    n = tn + fp + fn + tp
    pp, npas = tp, fp
    fb, cb = fn, tn
    d1 = 2 * pp / (2 * pp + npas + fb) if 2 * pp + npas + fb else None
    d0 = 2 * cb / (2 * cb + npas + fb) if 2 * cb + npas + fb else None
    return OrderedDict([
        ("arm", name), ("n_scored", n),
        ("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp),
        ("accepted", pp + npas), ("rejected", fb + cb),
        ("plantable_passed", pp), ("nonplantable_passed", npas),
        ("falsely_blocked", fb), ("correctly_blocked", cb),
        ("dice", d1), ("dice_negative", d0),
        ("macro_dice", None if d1 is None or d0 is None else (d1 + d0) / 2),
        ("nonplantable_recall_pct", pct(cb, cb + npas)),
        ("plantable_retention_pct", pct(pp, pp + fb)),
        ("accept_precision_pct", pct(pp, pp + npas)),
        ("balanced_accuracy_pct", None if (cb + npas) == 0 or (pp + fb) == 0
         else round(100.0 * (0.5 * cb / (cb + npas) + 0.5 * pp / (pp + fb)), 4)),
    ])


def contribution_from_arms(cm_rule, cm_model, cm_both) -> dict:
    """Derive contribution counts from the three arm confusion vectors."""
    r = arm_metrics("rule_only", cm_rule)
    m = arm_metrics("model_only", cm_model)
    b = arm_metrics("rule_model", cm_both)
    rule_non = r["nonplantable_passed"]
    rule_pl = r["plantable_passed"]
    both_non = b["nonplantable_passed"]
    both_pl = b["plantable_passed"]
    extra_non = rule_non - both_non
    lost_pl = rule_pl - both_pl
    model_only_block_rule_pass = extra_non              # rule pass, model block
    rule_only_block_model_pass = m["nonplantable_passed"] - both_non  # rule block, model pass
    both_block = b["correctly_blocked"]
    return OrderedDict([
        ("n_scored", b["n_scored"]),
        ("n_nonplantable_reference", b["nonplantable_passed"] + b["correctly_blocked"]),
        ("n_plantable_reference", b["plantable_passed"] + b["falsely_blocked"]),
        ("rule_pass_n", r["accepted"]),
        ("rule_pass_nonplantable", rule_non),
        ("rule_pass_plantable", rule_pl),
        ("model_extra_blocked_nonplantable", extra_non),
        ("model_extra_blocked_nonplantable_pct_of_rule_pass_nonplantable", pct(extra_non, rule_non)),
        ("model_extra_blocked_nonplantable_pct_of_all_nonplantable",
         pct(extra_non, b["nonplantable_passed"] + b["correctly_blocked"])),
        ("model_extra_blocked_plantable", lost_pl),
        ("model_extra_blocked_plantable_pct_of_rule_pass_plantable", pct(lost_pl, rule_pl)),
        ("model_extra_blocked_plantable_pct_of_all_plantable",
         pct(lost_pl, b["plantable_passed"] + b["falsely_blocked"])),
        ("nonplantable_blocked_by_rule_and_model", both_block),
        ("nonplantable_blocked_by_model_only", model_only_block_rule_pass),
        ("nonplantable_blocked_by_rule_only", rule_only_block_model_pass),
        ("nonplantable_passed_by_rule_and_model", both_non),
        ("nonplantable_passed_by_rule_and_model_pct_of_nonplantable",
         pct(both_non, b["nonplantable_passed"] + b["correctly_blocked"])),
    ])


def confusion_vector(ref, accept) -> np.ndarray:
    """Return [tn, fp, fn, tp] against reference >= 0 (1 = plantable)."""
    ref = np.asarray(ref)
    acc = np.asarray(accept, dtype=bool)
    valid = ref >= 0
    rv = ref[valid]
    ac = acc[valid]
    return np.array([
        int(np.count_nonzero(~ac & (rv == 0))),   # tn
        int(np.count_nonzero(ac & (rv == 0))),    # fp
        int(np.count_nonzero(~ac & (rv == 1))),   # fn
        int(np.count_nonzero(ac & (rv == 1))),    # tp
    ], dtype=np.int64)


def score_arms(ref, rule, prob, threshold: float):
    """Three arm confusion vectors on the already-masked candidate set."""
    ref = np.asarray(ref)
    rule = np.asarray(rule, dtype=bool)
    prob = np.asarray(prob, dtype=float)
    accept = prob >= float(threshold)
    cm_rule = confusion_vector(ref, rule)
    cm_model = confusion_vector(ref, accept)
    cm_both = confusion_vector(ref, rule & accept)
    return cm_rule, cm_model, cm_both


# --------------------------------------------------------------- reference join
def read_geojson_polygons(path) -> list:
    """Read a GeoJSON FeatureCollection into [(shapely geometry, properties)]."""
    from shapely.geometry import shape

    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    feats = doc.get("features") if isinstance(doc, dict) else doc
    out = []
    for feat in feats or []:
        geom = feat.get("geometry")
        if not geom:
            continue
        out.append((shape(geom), dict(feat.get("properties") or {})))
    return out


def assign_exact_reference(polygons, x, y, *, group_field: str,
                           positive_value: str, negative_value: str,
                           subtype_field: str | None = None):
    """Exact point-in-polygon join with explicit group/subtype field names.

    Semantics retained from the thesis protocol:
    - invalid rings are repaired with buffer(0) and counted;
    - polygons whose group value matches neither configured value are skipped
      and counted (they never make a point "known");
    - a point inside both a positive and a negative polygon is a CONFLICT and
      gets reference -1; a point inside several same-group polygons takes the
      subtype of the smallest-area polygon.
    Returns (ref, subtype, group, meta) with ref in {1, 0, -1}.
    """
    import shapely
    from shapely import STRtree, contains_xy

    geoms, sub, grp, area = [], [], [], []
    repaired = unknown_group = 0
    pos = str(positive_value).strip()
    neg = str(negative_value).strip()
    for g, props in polygons:
        if g.is_empty:
            continue
        if not g.is_valid:
            g = g.buffer(0)
            repaired += 1
        raw = props.get(group_field)
        val = "" if raw is None else str(raw).strip()
        k = 1 if val == pos else (0 if val == neg else -1)
        if k < 0:
            unknown_group += 1
            continue
        geoms.append(g)
        sub.append("" if subtype_field is None else str(props.get(subtype_field) or "").strip())
        grp.append(k)
        area.append(g.area)

    if not geoms:
        ref = np.full(len(x), -1, dtype=np.int8)
        subtype = np.full(len(x), NO_POLYGON_SUBTYPE, dtype=object)
        group = np.full(len(x), -1, dtype=np.int8)
        meta = dict(
            n_polygons_raw=len(polygons), n_polygons_used=0,
            n_polygons_repaired=repaired, n_polygons_unknown_group_skipped=unknown_group,
            n_points=len(x), n_hit_any=0, n_unknown=len(x), n_conflict=0,
            n_multi_polygon_hits=0,
        )
        return ref, subtype, group, meta

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    grp = np.asarray(grp, dtype=np.int8)
    area = np.asarray(area, dtype=np.float64)
    sub = np.asarray(sub, dtype=object)

    tree = STRtree(geoms)
    qi, pi = tree.query(shapely.points(x, y))
    hit_any = np.zeros(len(x), dtype=bool)
    pos_hit = np.zeros(len(x), dtype=bool)
    neg_hit = np.zeros(len(x), dtype=bool)
    n_hit = np.zeros(len(x), dtype=np.int16)
    best_area = np.full(len(x), np.inf)
    best_sub = np.full(len(x), "", dtype=object)
    best_grp = np.full(len(x), -1, dtype=np.int8)

    for k in range(len(geoms)):
        m = qi[pi == k]
        if m.size == 0:
            continue
        inside = contains_xy(geoms[k], x[m], y[m])
        ii = m[inside]
        if ii.size == 0:
            continue
        hit_any[ii] = True
        n_hit[ii] += 1
        if grp[k] == 1:
            pos_hit[ii] = True
        else:
            neg_hit[ii] = True
        better = area[k] < best_area[ii]
        jj = ii[better]
        best_area[jj] = area[k]
        best_sub[jj] = sub[k]
        best_grp[jj] = grp[k]

    ref = np.full(len(x), -1, dtype=np.int8)
    ref[hit_any & pos_hit & ~neg_hit] = 1
    ref[hit_any & neg_hit & ~pos_hit] = 0
    conflict = hit_any & pos_hit & neg_hit
    subtype = np.where(hit_any, best_sub, NO_POLYGON_SUBTYPE).astype(object)
    subtype[conflict] = CONFLICT_SUBTYPE
    group = np.where(hit_any, best_grp, -1).astype(np.int8)
    group[conflict] = -1
    meta = dict(
        n_polygons_raw=len(polygons), n_polygons_used=len(geoms),
        n_polygons_repaired=repaired, n_polygons_unknown_group_skipped=unknown_group,
        n_points=int(len(x)), n_hit_any=int(hit_any.sum()),
        n_unknown=int((~hit_any).sum()), n_conflict=int(conflict.sum()),
        n_multi_polygon_hits=int((n_hit > 1).sum()),
    )
    return ref, subtype, group, meta


# ------------------------------------------------------- role and patch protocol
def role_at(plan: dict, x) -> np.ndarray:
    """Exact role lookup: easting segments with a guard band around boundaries."""
    x = np.asarray(x, dtype=np.float64)
    roles = np.full(x.shape, -1, dtype=np.int8)
    segs = plan["segments"]
    for i, (start, role) in enumerate(segs):
        end = segs[i + 1][0] if i + 1 < len(segs) else np.inf
        roles[(x >= float(start)) & (x < float(end))] = int(role)
    guard = float(plan.get("guard_m", 0.0))
    for b in plan.get("boundaries", []):
        bx = float(b["x"] if isinstance(b, dict) else b)
        roles[np.abs(x - bx) < guard] = -1
    return roles


def _grid_params(grid: dict):
    t = grid["transform"]
    res = float(t[0])
    x0 = float(t[2])
    y0 = float(t[5])
    if res <= 0:
        raise ValueError("grid transform resolution must be positive")
    return res, x0, y0


def protocol_availability(x, y, *, plan, grid, manifest, positions,
                          patch: int = DEFAULT_PATCH, tile: int = DEFAULT_TILE,
                          test_role: int = ROLE_TEST):
    """Classify candidates by patch-level outer-test availability.

    Returns (availability labels, in_retained_outer_test_patch mask, roles).
    Mirrors the thesis protocol:
      - patch grid: floor((x-x0)/res), floor((y0-y)/res), tiles of `tile` px;
      - candidate belongs to a full patch when r0+patch <= height and
        c0+patch <= width of its tile;
      - only full patches listed in `positions` are retained outer-test
        patches; candidates elsewhere get an explicit availability label.
    """
    res, x0, y0 = _grid_params(grid)
    cols = np.floor((np.asarray(x, dtype=float) - x0) / res).astype(np.int64)
    rows = np.floor((y0 - np.asarray(y, dtype=float)) / res).astype(np.int64)
    n = len(cols)
    tile_lookup = {}
    for i, t in enumerate(manifest):
        tile_lookup[(int(t["row"]), int(t["col"]))] = i

    cand_tile = np.full(n, -1, dtype=np.int64)
    cand_r0 = np.zeros(n, dtype=np.int64)
    cand_c0 = np.zeros(n, dtype=np.int64)
    patch_full = np.zeros(n, dtype=bool)
    for i in range(n):
        tr = int(rows[i] // tile * tile)
        tc = int(cols[i] // tile * tile)
        ti = tile_lookup.get((tr, tc), -1)
        cand_tile[i] = ti
        if ti < 0:
            continue
        h, w = int(manifest[ti]["height"]), int(manifest[ti]["width"])
        lr = int(rows[i]) % tile
        lc = int(cols[i]) % tile
        r0, c0 = lr // patch * patch, lc // patch * patch
        cand_r0[i], cand_c0[i] = r0, c0
        patch_full[i] = (r0 + patch <= h and c0 + patch <= w)

    pos_set = set()
    for p in positions:
        if isinstance(p, dict):
            pos_set.add((int(p["tile"]), int(p["row"]), int(p["col"])))
        else:
            pos_set.add((int(p[0]), int(p[1]), int(p[2])))

    in_test_patch = np.zeros(n, dtype=bool)
    for i in range(n):
        if patch_full[i]:
            in_test_patch[i] = (int(cand_tile[i]), int(cand_r0[i]), int(cand_c0[i])) in pos_set

    role = role_at(plan, x)
    availability = np.full(n, "outside_outer_test_role", dtype=object)
    availability[~patch_full] = "no_full_patch"
    availability[(role == test_role) & ~patch_full] = "test_role_pixel_but_no_full_patch"
    availability[in_test_patch] = "retained_outer_test_patch"
    availability[(role == test_role) & patch_full & ~in_test_patch] = "test_role_patch_not_retained"
    return availability, in_test_patch, role


# --------------------------------------------------- checkpoint metadata / leakage
def _derive_arm(cfg: dict, n_channels: int, arm_nested: str, arm_five: str, arm_rot: str) -> str:
    if str(cfg.get("augmentation", "none")) == "rot90":
        return arm_rot
    if n_channels == 5:
        return arm_five
    return arm_nested


def check_stored_metrics(stored) -> tuple[list[str], bool]:
    """Internal consistency of a stored evaluation metric block (no pixel data)."""
    problems: list[str] = []
    if not isinstance(stored, dict):
        return ["stored metrics block missing"], False
    cm = stored.get("confusion_matrix")
    if not (isinstance(cm, list) and len(cm) == 2
            and all(isinstance(r, list) and len(r) == 2 for r in cm)):
        return ["stored confusion_matrix missing or malformed"], False
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    total = tn + fp + fn + tp
    if stored.get("n") is not None and int(stored["n"]) != total:
        problems.append(f"stored n={stored['n']} disagrees with confusion sum={total}")
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    dice_neg = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else None
    sen = tp / (tp + fn) if tp + fn else None
    spe = tn / (tn + fp) if tn + fp else None
    expected = {
        "dice": dice,
        "dice_negative": dice_neg,
        "macro_dice": None if dice is None or dice_neg is None else (dice + dice_neg) / 2,
        "specificity": spe,
        "balanced_accuracy": None if sen is None or spe is None else (sen + spe) / 2,
        "accuracy": (tn + tp) / total if total else None,
    }
    for key, exp in expected.items():
        if key in stored and stored[key] is not None:
            if exp is None or abs(float(stored[key]) - exp) > 1e-9:
                problems.append(f"stored {key}={stored[key]} disagrees with confusion matrix")
    return problems, not problems


def validate_run(run: dict, *, fold=None, plan_digest=None, patch: int = DEFAULT_PATCH,
                 arm_nested: str = ARM_NESTED, arm_five: str = ARM_FIVE_CHANNEL,
                 arm_rot: str = ARM_ROT90, arm_order=ARM_ORDER):
    """Strict no-leakage metadata checks for one checkpoint run.

    Returns (problems, details).  Empty problems means the run may be scored.
    """
    problems: list[str] = []
    cfg = run.get("config") or {}
    ev = run.get("evaluation") or {}
    td = run.get("train_done") or {}
    ts = ev.get("threshold_selection") or {}
    details: dict = {}

    if fold is not None:
        got_fold = _int_or_none(cfg.get("fold"))
        if got_fold is None or got_fold != int(fold):
            problems.append(f"config fold={cfg.get('fold')!r} != expected fold={fold}")
    if plan_digest is not None and str(cfg.get("plan_digest")) != str(plan_digest):
        problems.append(
            f"config plan_digest={cfg.get('plan_digest')!r} != expected {plan_digest!r}")
    got_patch = _int_or_none(cfg.get("patch"))
    if got_patch is None or got_patch != int(patch):
        problems.append(f"config patch={cfg.get('patch')!r} != expected patch={patch}")

    channels = [int(c) for c in (cfg.get("channel_indices") or [])]
    norm = run.get("normalization") or cfg.get("normalization") or {}
    mean = [float(v) for v in (norm.get("mean") or [])]
    std = [float(v) for v in (norm.get("std") or [])]
    if not channels:
        problems.append("config channel_indices missing or empty")
    if not (len(channels) == len(mean) == len(std)):
        problems.append(
            f"normalization mean/std length {len(mean)}/{len(std)} != "
            f"channel_indices length {len(channels)}")
    if not std or min(std) <= 0:
        problems.append("normalization std missing or non-positive (must be train-only)")
    if any(not math.isfinite(v) for v in mean + std):
        problems.append("normalization mean/std contains non-finite values")
    details["n_channels"] = len(channels)

    thr_raw = run.get("frozen_threshold", ts.get("frozen_threshold"))
    try:
        thr = float(thr_raw)
    except (TypeError, ValueError):
        thr = None
        problems.append(f"frozen_threshold missing or non-numeric: {thr_raw!r}")
    if thr is not None:
        if not (0.0 <= thr <= 1.0):
            problems.append(f"frozen_threshold {thr} outside [0, 1]")
        ts_thr = ts.get("frozen_threshold")
        if ts_thr is not None and abs(float(ts_thr) - thr) > 1e-12:
            problems.append(
                f"threshold {thr} disagrees with threshold_selection.frozen_threshold {ts_thr}")
        td_thr = ((td.get("evaluation") or {}).get("frozen_threshold"))
        if td_thr is not None and abs(float(td_thr) - thr) > 1e-12:
            problems.append(f"threshold {thr} disagrees with train_done frozen_threshold {td_thr}")
        grid = ts.get("grid")
        if grid is None:
            grid = run.get("threshold_grid")
        if grid is not None:
            grid_f = [float(g) for g in grid]
            if not any(abs(g - thr) <= 1e-12 for g in grid_f):
                problems.append(f"threshold {thr} not in saved selection grid {grid_f}")
        else:
            problems.append("threshold selection grid missing (cannot verify frozen threshold)")
    details["threshold"] = thr

    derived_arm = _derive_arm(cfg, len(channels), arm_nested, arm_five, arm_rot)
    declared_arm = run.get("arm")
    if declared_arm is not None and declared_arm not in arm_order:
        problems.append(f"declared arm {declared_arm!r} not in allowed arms {list(arm_order)}")
    elif declared_arm is not None and declared_arm != derived_arm:
        problems.append(
            f"declared arm {declared_arm!r} != derived arm {derived_arm!r} from checkpoint config")
    if derived_arm not in arm_order:
        problems.append(f"derived arm {derived_arm!r} not in allowed arms {list(arm_order)}")
    details["arm"] = derived_arm

    stored = ((ev.get("test") or {}).get("metrics"))
    stored_problems, stored_ok = check_stored_metrics(stored)
    problems.extend(stored_problems)
    details["stored_ok"] = stored_ok
    details["stored_problems"] = stored_problems
    return problems, details


# ------------------------------------------------------------------- scoring core
def shared_masks(ref, in_outer_test):
    """One fixed mask for every run: known reference AND retained outer-test patch."""
    ref = np.asarray(ref)
    in_test = np.asarray(in_outer_test, dtype=bool)
    common = ref >= 0
    eligible = common & in_test
    return common, eligible, int(np.count_nonzero((ref < 0) & in_test))


def score_runs(cand: dict, probs_by_run: dict, runs: list[dict], *,
               patch: int = DEFAULT_PATCH, fold=None, plan_digest=None) -> dict:
    """Validate every run, then score the three arms on the shared mask."""
    ref = np.asarray(cand["reference"], dtype=np.int8)
    rule = np.asarray(cand["rule"], dtype=bool)
    in_test = np.asarray(cand["in_outer_test"], dtype=bool)
    common, eligible, unknown_in_test = shared_masks(ref, in_test)
    n_scored = int(eligible.sum())

    validation = []
    problems_by_run = []
    for run in runs:
        rid = str(run.get("run_id"))
        problems, details = validate_run(run, fold=fold, plan_digest=plan_digest, patch=patch)
        for p in problems:
            problems_by_run.append(f"{rid}: {p}")
        entry = dict(
            run_id=rid, fold=run.get("config", {}).get("fold"),
            seed=run.get("config", {}).get("seed"),
            n_candidates=int(len(ref)), n_scored=n_scored, problems=list(problems),
        )
        entry.update(details)
        entry.setdefault("arm", run.get("arm"))
        validation.append(entry)
        p = probs_by_run.get(rid)
        if p is None:
            problems_by_run.append(f"{rid}: no predictions provided")
        elif len(p) != len(ref) or not np.isfinite(p).all():
            problems_by_run.append(f"{rid}: predictions missing or non-finite")
    if problems_by_run:
        raise LeakageError("; ".join(problems_by_run))

    results = []
    for run in runs:
        rid = str(run.get("run_id"))
        prob = np.asarray(probs_by_run[rid], dtype=float)[eligible]
        refv = ref[eligible]
        rulev = rule[eligible]
        thr = float(run.get("frozen_threshold", 0.5))
        cm_rule, cm_model, cm_both = score_arms(refv, rulev, prob, thr)
        arm_declared = run.get("arm") or _derive_arm(
            run.get("config") or {}, len((run.get("config") or {}).get("channel_indices") or []),
            ARM_NESTED, ARM_FIVE_CHANNEL, ARM_ROT90)
        results.append(OrderedDict([
            ("run_id", rid),
            ("fold", (run.get("config") or {}).get("fold")),
            ("seed", (run.get("config") or {}).get("seed")),
            ("arm", arm_declared),
            ("threshold", thr),
            ("n_scored", n_scored),
            ("arms", OrderedDict([
                ("rule_only", arm_metrics("rule_only", cm_rule)),
                ("model_only", arm_metrics("model_only", cm_model)),
                ("rule_model", arm_metrics("rule_model", cm_both)),
            ])),
            ("contribution", contribution_from_arms(cm_rule, cm_model, cm_both)),
            ("confusion_vectors", {"rule_only": cm_rule.tolist(),
                                   "model_only": cm_model.tolist(),
                                   "rule_model": cm_both.tolist()}),
        ]))

    common_counts = OrderedDict([
        ("n_candidates", int(len(ref))),
        ("n_common_reference", int(common.sum())),
        ("n_protocol_available", int(in_test.sum())),
        ("n_scored", n_scored),
        ("n_unknown_excluded", unknown_in_test),
        ("n_common_reference_outside_protocol", int((common & ~in_test).sum())),
    ])
    return OrderedDict([
        ("common", common_counts),
        ("runs", results),
        ("validation", validation),
        ("by_arm", aggregate_by_arm(results)),
    ])


def aggregate_by_arm(results: list[dict]) -> dict:
    """Mean / sd of every numeric contribution field, grouped by arm."""
    out = OrderedDict()
    arms = sorted({r["arm"] for r in results})
    for arm in arms:
        rows = [r["contribution"] for r in results if r["arm"] == arm]
        entry = OrderedDict([("arm", arm), ("n_runs", len(rows))])
        for key in rows[0]:
            if key == "n_scored":
                continue
            vals = [float(r[key]) for r in rows if r.get(key) is not None]
            entry[f"{key}_mean"] = round(float(np.mean(vals)), 4) if vals else None
            entry[f"{key}_sd"] = (round(float(np.std(vals, ddof=1)), 4)
                                  if len(vals) > 1 else None)
        out[arm] = entry
    return out


# ------------------------------------------------------------------------ CLI I/O
def read_candidates(path) -> dict:
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        rdr = csv.DictReader(fh)
        fields = set(rdr.fieldnames or [])
        missing = {"id", "x", "y", "rule_selected"} - fields
        if missing:
            raise ValueError(f"candidates CSV missing columns: {sorted(missing)}")
        rows = list(rdr)
    n = len(rows)
    ids = np.empty(n, dtype=np.int64)
    x = np.empty(n, dtype=float)
    y = np.empty(n, dtype=float)
    rule = np.zeros(n, dtype=bool)
    in_test = np.zeros(n, dtype=bool)
    has_in_test = "in_outer_test" in fields
    ref = np.full(n, -2, dtype=np.int8)   # -2 = not supplied
    has_ref = "reference_target" in fields
    subtype = np.full(n, "", dtype=object)
    for i, r in enumerate(rows):
        ids[i] = _as_int(r["id"], "id")
        x[i] = float(r["x"])
        y[i] = float(r["y"])
        rule[i] = _as_bool(r["rule_selected"], "rule_selected")
        if has_in_test:
            in_test[i] = _as_bool(r["in_outer_test"], "in_outer_test")
        if has_ref and str(r["reference_target"]).strip() != "":
            ref[i] = int(float(r["reference_target"]))
        if "subtype" in fields and r.get("subtype") is not None:
            subtype[i] = str(r["subtype"])
    return dict(id=ids, x=x, y=y, rule=rule, in_outer_test=in_test, has_in_test=has_in_test,
                reference=ref, has_reference=has_ref, subtype=subtype)


def read_predictions(path, cand_ids: np.ndarray, run_ids: list[str]) -> dict:
    id_to_pos = {int(cid): i for i, cid in enumerate(cand_ids)}
    n = len(cand_ids)
    probs = {str(r): np.full(n, np.nan, dtype=float) for r in run_ids}
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        rdr = csv.DictReader(fh)
        missing = {"run_id", "candidate_id", "probability"} - set(rdr.fieldnames or [])
        if missing:
            raise ValueError(f"predictions CSV missing columns: {sorted(missing)}")
        for row in rdr:
            rid = str(row["run_id"])
            if rid not in probs:
                continue
            cid = _as_int(row["candidate_id"], "candidate_id")
            if cid not in id_to_pos:
                raise ValueError(f"prediction for unknown candidate_id {cid}")
            probs[rid][id_to_pos[cid]] = float(row["probability"])
    for rid, arr in probs.items():
        if not np.isfinite(arr).all():
            missing_ids = [int(cid) for cid, v in zip(cand_ids, arr) if not np.isfinite(v)]
            raise ValueError(f"run {rid} is missing probabilities for candidates {missing_ids[:10]}")
    return probs


def load_geometry(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    for key in ("grid", "manifest", "positions", "plan"):
        if key not in doc:
            raise ValueError(f"geometry JSON missing key {key!r}")
    return doc["grid"], doc["manifest"], doc["positions"], doc["plan"]


def run_cli(args) -> int:
    out = Path(args.out)
    runs_doc = json.loads(Path(args.runs).read_text(encoding="utf-8-sig"))
    runs = runs_doc.get("runs") if isinstance(runs_doc, dict) else runs_doc
    if not isinstance(runs, list) or not runs:
        raise ValueError("runs JSON must be a non-empty list (or {'runs': [...]})")

    cand = read_candidates(args.candidates)
    if args.reference:
        if not (args.group_field and args.positive_value and args.negative_value):
            raise ValueError("--reference requires --group-field, --positive-value and "
                             "--negative-value")
        polys = read_geojson_polygons(args.reference)
        ref, subtype, _group, ref_meta = assign_exact_reference(
            polys, cand["x"], cand["y"], group_field=args.group_field,
            positive_value=args.positive_value, negative_value=args.negative_value,
            subtype_field=args.subtype_field)
    else:
        if not cand["has_reference"]:
            raise ValueError("candidates CSV needs reference_target or --reference GEOJSON")
        ref = cand["reference"]
        subtype = cand["subtype"]
        ref_meta = None

    geometry = None
    if args.geometry:
        grid, manifest, positions, plan = load_geometry(args.geometry)
        availability, in_test, role = protocol_availability(
            cand["x"], cand["y"], plan=plan, grid=grid, manifest=manifest,
            positions=positions, patch=args.patch, tile=args.tile)
        geometry = dict(
            availability=dict(Counter(availability.tolist())),
            role_counts=dict(Counter(ROLE_NAMES.get(int(r), "excluded") for r in role)),
            test_patches=len(positions),
        )
        avail_counts = geometry["availability"]
    else:
        if not cand["has_in_test"]:
            raise ValueError("candidates CSV needs in_outer_test column or --geometry JSON")
        in_test = cand["in_outer_test"]
        avail_counts = {
            "explicit_in_outer_test": int(in_test.sum()),
            "explicit_out_of_outer_test": int((~in_test).sum()),
        }

    probs = read_predictions(args.predictions, cand["id"], [str(r.get("run_id")) for r in runs])

    payload = dict(cand)
    payload["reference"] = ref
    payload["in_outer_test"] = in_test
    payload["subtype"] = subtype

    summary = score_runs(payload, probs, runs, patch=args.patch, fold=args.fold,
                         plan_digest=args.plan_digest)
    summary["common"]["availability"] = avail_counts
    summary["protocol"] = OrderedDict([
        ("patch", int(args.patch)),
        ("tile", int(args.tile)),
        ("fold", args.fold),
        ("plan_digest", args.plan_digest),
        ("no_map_gate", True),
        ("note", "exact reference is used for scoring only; arms never use it as a gate"),
    ])
    if ref_meta is not None:
        summary["reference_join"] = ref_meta
    if geometry is not None:
        summary["geometry_protocol"] = geometry
    summary["limitations"] = [
        "takes candidate probabilities as input; pixel-level recomputation of the full "
        "outer-test confusion matrix from raw tiles is not performed here",
        "unknown candidates (no exact reference) are excluded from every denominator",
        "one shared candidate mask is fixed before scoring; no per-run filtering",
    ]

    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", summary)
    arm_rows = []
    for r in summary["runs"]:
        row = OrderedDict([
            ("run_id", r["run_id"]), ("fold", r["fold"]), ("seed", r["seed"]),
            ("arm", r["arm"]), ("threshold", r["threshold"]), ("n_scored", r["n_scored"]),
        ])
        for arm_name, m in r["arms"].items():
            for k in ("dice", "dice_negative", "macro_dice", "accepted", "rejected",
                      "plantable_passed", "nonplantable_passed", "falsely_blocked",
                      "correctly_blocked", "nonplantable_recall_pct",
                      "plantable_retention_pct", "accept_precision_pct",
                      "balanced_accuracy_pct"):
                row[f"{arm_name}_{k}"] = m[k]
        for k, v in r["contribution"].items():
            if k != "n_scored":
                row[f"contrib_{k}"] = v
        arm_rows.append(row)
    write_csv(out / "arms.csv", arm_rows)
    write_csv(out / "aggregate.csv", list(summary["by_arm"].values()))
    print(f"scored {summary['common']['n_scored']} candidates across {len(summary['runs'])} runs")
    print(f"outputs: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--candidates", required=True, help="candidate CSV")
    p.add_argument("--predictions", required=True, help="long-form run_id,candidate_id,probability CSV")
    p.add_argument("--runs", required=True, help="run metadata JSON")
    p.add_argument("--out", required=True, help="fresh output directory")
    p.add_argument("--patch", type=int, default=DEFAULT_PATCH)
    p.add_argument("--tile", type=int, default=DEFAULT_TILE)
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--plan-digest", default=None)
    p.add_argument("--geometry", default=None,
                   help="JSON with grid, manifest, positions and role plan")
    p.add_argument("--reference", default=None, help="exact reference polygons (GeoJSON)")
    p.add_argument("--group-field", default=None)
    p.add_argument("--positive-value", default=None)
    p.add_argument("--negative-value", default=None)
    p.add_argument("--subtype-field", default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_cli(args)
    except (LeakageError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
