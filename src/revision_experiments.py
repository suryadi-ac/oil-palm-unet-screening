"""Preregistered revision experiments for the thesis — authorized local execution.

Scope: 3 rotating contiguous-zone spatial folds with inner validation and an
effective >= 80 m guard on each side of every role boundary; explicit shared
source-object accounting; streamed per-role class support; per-fold train-only
normalisation; preregistered 4-vs-5 channel grid; physical 90-degree
aspect-consistent rotation arm; threshold sweep frozen on inner validation and a
single outer-test scoring per run; bounded contextual RandomForest comparator.

Everything here is preregistered before the first fit, including the optimizer,
scheduler, checkpoint criterion, threshold grid and test policy.  Training is
refused unless an explicit authorization flag reaches the launcher.  Existing
baseline artefacts are read-only inputs; all new artefacts go to a fresh
namespace.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Data locations are never hard-coded.  Pass them explicitly or point the
# environment variables at your own copies; nothing here reads a fixed machine path.
DATA = Path(os.environ["THESIS_DATA_DIR"]) if os.environ.get("THESIS_DATA_DIR") else None
BASE = Path(os.environ["THESIS_BASE_DIR"]) if os.environ.get("THESIS_BASE_DIR") else None
NS_ROOT = Path(os.environ["THESIS_WORK_DIR"]) if os.environ.get("THESIS_WORK_DIR") else ROOT / "outputs" / "spatial_validation"
OUTDIR = NS_ROOT / "runs"
LEGACY_V1 = NS_ROOT / "legacy"


ROLE_TRAIN = 0
ROLE_VAL = 1
ROLE_TEST = 2
ROLE_EXCLUDED = -1
ROLE_NAMES = {ROLE_TRAIN: "train", ROLE_VAL: "val", ROLE_TEST: "test", ROLE_EXCLUDED: "excluded"}

CHANNELS = ["elevation", "slope_deg", "aspect_sin", "aspect_cos", "geometric_exposure_Estar"]
ASPECT_CHANNELS = (2, 3)
EXPOSURE_CHANNEL = 4

PREREG = {
    "purpose": "revision experiment: preregistered spatial 3-fold protocol, 4-vs-5 terrain channels, rot90 arm, RF comparator",
    "authorization": (
        "local execution only; rough data never leaves this machine. Training is refused unless the local "
        "operator passes an explicit authorisation flag"
    ),
    "folds": 3,
    "fold_design": "rotating contiguous easting zones; outer test = whole zone; inner validation = half of the zone adjacent to test; train = remaining retained ground",
    "guard_m_each_side": 80.0,
    "seeds": [42, 137, 2026],
    "channel_sets": {"C4": [0, 1, 2, 3], "C5": [0, 1, 2, 3, 4]},
    "epochs_max": 60,
    "patience": 12,
    "base_filters": 32,
    "patch": 128,
    "patch_stride": 128,
    "min_labeled_patch_fraction": 0.25,
    "max_patches_per_epoch": 4096,
    "batch": 16,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "optimizer": "AdamW",
    "scheduler": "ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6), stepped on inner-validation BCE",
    "scheduler_step_on": "inner-validation BCE (mean over labelled valid pixels), stepped once per epoch",
    "checkpoint_selection": (
        "lowest inner-validation BCE across epochs (ignore pixels); ties -> earliest epoch. "
        "last.pt is always kept; best.pt is the checkpoint used for threshold selection and outer scoring"
    ),
    "loss": "balanced BCE (negative weight = n_pos/n_neg of that fold's TRAIN role only, matching the historical balanced loss) + 0.5 * Dice(smooth=1)",
    "selection": "threshold sweep on inner-validation macro Dice only; outer-test evaluated once after the sweep is frozen",
    "threshold_grid": [round(0.10 + 0.05 * i, 2) for i in range(17)],
    "threshold_selection": (
        "maximise macro Dice = mean(positive Dice, negative Dice) on the inner-validation role only, over the "
        "fixed grid 0.10..0.90 step 0.05; ties -> threshold closest to 0.5, then the lower threshold"
    ),
    "test_policy": (
        "outer test is scored exactly once per run, after the threshold is frozen from inner validation; "
        "no threshold, epoch, arm or channel set is chosen using test pixels"
    ),
    "augmentation": "optional 90-degree rotation arm (k=1..3) with aspect re-rotation; preregistered as a separate arm, not a winner picked after seeing test",
    "augmentation_arm": {
        "channel_set": "C4",
        "transform": "random k in {1,2,3} per training patch; features and labels rotated with the same k; validation/test never augmented",
        "runs": "3 folds x 3 seeds = 9 additional runs alongside the 18 core runs",
        "orientation_claim": "the arm tests orientation sensitivity, not a new sensor modality",
    },
    "arm_selection": "none; the rot90 arm is reported descriptively as paired fold/seed deltas and is never chosen by test score",
    "normalization": "per fold, from that fold's TRAIN-role valid labelled pixels only; the retained baseline's single train-zone normalization is not reused across folds",
    "comparators": {
        "rules": "slope threshold + E* train-percentile (reported, not selected)",
        "logistic": "per-pixel 5-channel logistic regression, train role only (historical baseline comparator, not rerun here)",
        "rf_context": "RandomForest on per-pixel channels + multi-scale masked neighbourhood means, same folds",
    },
    "rf": {
        "estimator": "RandomForestClassifier",
        "params": {
            "n_estimators": 200,
            "max_depth": 20,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "n_jobs": 8,
            "random_state": 42,
        },
        "features": "own 5 normalized channels + masked neighbourhood means at 2.5 m, 7.5 m, 22.5 m (5/15/45 px) = 25 features",
        "sample": "class-stratified pixel sample per fold TRAIN role, 100k positives + 100k negatives (bounded 200k)",
        "prevalence_weights": "sample weights restore the fold's TRAIN class prevalence: w_pos = p/0.5, w_neg = (1-p)/0.5",
        "validation_sample": "class-stratified 100k + 100k from inner-validation patches",
        "test_sample": "class-stratified 100k + 100k from outer-test patches, scored once at the frozen threshold",
        "threshold_selection": "same fixed grid and macro-Dice rule as the U-Net arm, on inner validation only",
        "fits": "one fit per fold (3 total), not per seed",
    },
    "claims": "internal spatial-zone diagnostic on one surveyed site; not unseen-object, not external transfer, not field or engineering approval",
}



# --------------------------------------------------------------------------- io
def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    )
    tmp.replace(path)


def refuse_existing(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"refusing to overwrite existing namespace: {path}")
    return path


def utc_now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_digest(plan):
    """Digest of the fold geometry that a position/checkpoint claims to belong to."""
    core = dict(
        fold=int(plan["fold"]),
        segments=[[float(s), int(r)] for s, r in plan["segments"]],
        boundaries=[[float(b["x"]), b["west"], b["east"]] for b in plan["boundaries"]],
        guard_m=float(plan["guard_m"]),
        xmin=float(plan["xmin"]),
        xmax=float(plan["xmax"]),
        n_columns=int(plan["n_columns"]),
        res=float(plan["res"]),
    )
    return sha256_text(canonical_json(core))


# Typed position manifests: every patch carries the fold, role and plan it was derived from.
POSITION_KEYS = ("tile", "row", "col", "fold", "role", "plan_digest")


def tag_positions(triples, fold, role, digest):
    """Attach typed provenance to (tile, row, col) tuples."""
    out = []
    for t in triples:
        if isinstance(t, dict):
            tile, row, col = t["tile"], t["row"], t["col"]
        else:
            tile, row, col = t
        out.append(
            dict(tile=int(tile), row=int(row), col=int(col), fold=int(fold), role=int(role), plan_digest=str(digest))
        )
    return out


def assert_positions(positions, fold, role, plan_digest, label="positions"):
    """Fail closed if a position is untagged or claims another fold/role/plan."""
    if not isinstance(positions, (list, tuple)) or not positions:
        raise ValueError(f"{label}: empty or non-list position manifest")
    for i, p in enumerate(positions):
        if not isinstance(p, dict):
            raise ValueError(f"{label}[{i}]: expected a typed position dict, got {type(p).__name__}")
        missing = [k for k in POSITION_KEYS if k not in p]
        if missing:
            raise ValueError(f"{label}[{i}]: missing provenance keys {missing}")
        if int(p["fold"]) != int(fold):
            raise ValueError(f"{label}[{i}]: fold {p['fold']} != expected {fold}")
        if int(p["role"]) != int(role):
            raise ValueError(f"{label}[{i}]: role {ROLE_NAMES.get(int(p['role']), p['role'])} != expected {ROLE_NAMES[role]}")
        if str(p["plan_digest"]) != str(plan_digest):
            raise ValueError(f"{label}[{i}]: plan digest mismatch (position {p['plan_digest'][:12]}... != {str(plan_digest)[:12]}...)")
    return True


def _position_key(p):
    return (int(p["tile"]), int(p["row"]), int(p["col"]))


def positions_overlap(a, b):
    return set(map(_position_key, a)) & set(map(_position_key, b))


def assert_disjoint(role_positions):
    """Train/val/test patch identities must not overlap."""
    names = list(role_positions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = positions_overlap(role_positions[a], role_positions[b])
            if common:
                raise ValueError(f"{a} and {b} share {len(common)} patch identities, e.g. {sorted(common)[:3]}")


def source_full_hashes(tile_dir, manifest, extra_json=()):
    """Full SHA-256 of every retained tile array and of the baseline documents."""
    tile_dir = Path(tile_dir)
    arrays = {}
    agg = hashlib.sha256()
    for it in manifest:
        d = tile_dir / it["name"]
        for name in ("y.npy", "v.npy", "f.npy", "bid.npy", "split.npy"):
            p = d / name
            if not p.exists():
                continue
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            rel = f"{it['name']}/{name}"
            arrays[rel] = h.hexdigest()
            agg.update(rel.encode())
            agg.update(h.digest())
    docs = {}
    for p in extra_json:
        p = Path(p)
        if p.exists():
            docs[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(
        scope="full content SHA-256 of every retained array and baseline JSON document",
        tile_array_count=len(arrays),
        tile_array_names=sorted({k.split("/")[1] for k in arrays}),
        tile_arrays=arrays,
        documents=docs,
        aggregate_sha256=agg.hexdigest(),
    )


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return path
    fields = list(fieldnames or rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)
    return path



# ------------------------------------------------------------------ split parts
def zones_from_profile(profile, x0, res, quantiles=(1 / 3, 2 / 3)):
    """Cut easting positions at support-weighted quantiles (not geometric thirds)."""
    profile = np.asarray(profile, dtype="float64")
    if profile.ndim != 1 or profile.size < 3:
        raise ValueError("profile must be a 1-D per-column support profile")
    total = profile.sum()
    if total <= 0:
        raise ValueError("profile has no support")
    xs = x0 + (np.arange(profile.size) + 0.5) * res
    cum = np.cumsum(profile) / total
    cuts = [float(xs[np.searchsorted(cum, q)]) for q in quantiles]
    if not cuts[0] < cuts[1]:
        raise ValueError(f"degenerate cuts {cuts}")
    return cuts


def _zone_support(profile, x0, res, cuts):
    xs = x0 + (np.arange(profile.size) + 0.5) * res
    edges = [float(xs[0])] + list(cuts) + [float(xs[-1] + res)]
    return [float(profile[(xs >= edges[i]) & (xs < edges[i + 1])].sum()) for i in range(3)], edges


def _median_x(profile, x0, res, lo, hi):
    xs = x0 + (np.arange(profile.size) + 0.5) * res
    m = (xs >= lo) & (xs < hi)
    w = np.asarray(profile[m], dtype="float64")
    if w.sum() <= 0:
        raise ValueError("cannot place inner-validation split: empty zone")
    cum = np.cumsum(w) / w.sum()
    return float(xs[m][np.searchsorted(cum, 0.5)])


def fold_plans(cuts, profile, x0, res, guard_m=80.0):
    """Three folds; test zone rotates, validation is the half of the adjacent zone that touches test."""
    cuts = [float(c) for c in cuts]
    support, edges = _zone_support(profile, x0, res, cuts)
    plans = []
    for fold in range(3):
        test = fold
        if test == 0:
            adj = 1
        elif test == 2:
            adj = 1
        else:
            adj = 0 if support[0] >= support[2] else 2
        other = ({0, 1, 2} - {test, adj}).pop()
        med = _median_x(profile, x0, res, edges[adj], edges[adj + 1])
        raw = []
        for zone in range(3):
            lo, hi = edges[zone], edges[zone + 1]
            if zone == test:
                raw.append((lo, ROLE_TEST))
            elif zone == adj:
                if adj < test:            # validation half touches test on its east side
                    raw.append((lo, ROLE_TRAIN))
                    raw.append((med, ROLE_VAL))
                else:                     # validation half touches test on its west side
                    raw.append((lo, ROLE_VAL))
                    raw.append((med, ROLE_TRAIN))
            else:
                raw.append((lo, ROLE_TRAIN))
        raw.sort(key=lambda s: s[0])
        merged = []
        for start, role in raw:
            if merged and merged[-1][1] == role:
                continue
            merged.append([start, role])
        segments = [(start, role) for start, role in merged]
        boundaries = []
        for i in range(len(segments) - 1):
            if segments[i][1] != segments[i + 1][1]:
                boundaries.append(
                    dict(x=float(segments[i + 1][0]), west=ROLE_NAMES[segments[i][1]], east=ROLE_NAMES[segments[i + 1][1]])
                )
        plan = dict(
            fold=fold,
            test_zone=test,
            val_zone=adj,
            train_zones=sorted({z for z in range(3) if z != test}),
            segments=segments,
            boundaries=boundaries,
            guard_m=float(guard_m),
            xmin=float(edges[0]),
            xmax=float(edges[-1]),
            n_columns=int(profile.size),
            res=float(res),
            zone_support=support,
            note="roles are vertical easting bands; every role boundary carries the guard on both sides",
        )
        plans.append(plan)
    return plans


def role_at(plan, x):
    x = np.asarray(x, dtype="float64")
    roles = np.full(x.shape, ROLE_EXCLUDED, dtype="int8")
    segs = plan["segments"]
    for i, (start, role) in enumerate(segs):
        end = segs[i + 1][0] if i + 1 < len(segs) else np.inf
        roles[(x >= start) & (x < end)] = role
    g = plan["guard_m"]
    for b in plan["boundaries"]:
        roles[np.abs(x - b["x"]) < g] = ROLE_EXCLUDED
    return roles


def plan_x(plan):
    """Column-centre eastings of the plan's grid (column 0 centre = plan['xmin'])."""
    return plan["xmin"] + np.arange(plan["n_columns"]) * plan["res"]


def _runs(plan, x):
    roles = role_at(plan, x)
    runs = []
    start = 0
    for i in range(1, len(roles) + 1):
        if i == len(roles) or roles[i] != roles[start]:
            if roles[start] != ROLE_EXCLUDED:
                runs.append(dict(role=int(roles[start]), lo=float(x[start]), hi=float(x[i - 1])))
            start = i
    return runs


def retained_span(plan, role, x=None):
    """Overall retained (min, max) easting for one role, after guard insets."""
    if x is None:
        x = plan_x(plan)
    runs = [r for r in _runs(plan, np.asarray(x, dtype="float64")) if r["role"] == role]
    if not runs:
        return None
    return (min(r["lo"] for r in runs), max(r["hi"] for r in runs))


def guard_audit(plan, x=None):
    """Empirical clearance between retained pixels and every role boundary."""
    if x is None:
        x = plan_x(plan)
    x = np.asarray(x, dtype="float64")
    roles = role_at(plan, x)
    kept = roles != ROLE_EXCLUDED
    if not kept.any():
        raise ValueError("no retained pixels for this fold plan")
    clear = min(float(np.min(np.abs(x[kept] - b["x"]))) for b in plan["boundaries"]) if plan["boundaries"] else float("inf")
    runs = _runs(plan, x)
    inv = {v: k for k, v in ROLE_NAMES.items()}
    pairwise = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ra = [r for r in runs if r["role"] == inv[a]]
        rb = [r for r in runs if r["role"] == inv[b]]
        if not ra or not rb:
            pairwise[f"{a}-{b}"] = None
            continue
        gaps = [max(0.0, max(p["lo"] - q["hi"], q["lo"] - p["hi"])) for p in ra for q in rb]
        pairwise[f"{a}-{b}"] = float(min(gaps))
    return dict(fold=plan["fold"], min_clearance_m=clear, pairwise_min_m=pairwise, guard_m=plan["guard_m"])


# ------------------------------------------------------- source-object accounting
def _retained_runs(plan):
    return _runs(plan, plan_x(plan))


def classify_source_objects(plan, land, y_range):
    """Classify reference objects by which retained role domains they still overlap.

    Objects that survive the guard in more than one role are reported as shared:
    the fold cannot claim unseen-object generalisation from them.
    """
    from shapely.geometry import box

    runs = _retained_runs(plan)
    merged = {}
    presence = {}
    class_counts = {}
    for run in runs:
        role = ROLE_NAMES[run["role"]]
        dom = box(run["lo"], y_range[0], run["hi"], y_range[1])
        for geom, props in land:
            if geom.intersects(dom) and geom.intersection(dom).area > 0:
                oid = props.get("OBJECTID", props.get("id"))
                merged.setdefault(role, {})[oid] = props.get("LANDUSE_GR")
                presence.setdefault(oid, set()).add(role)
    per_role = {
        role: dict(
            objects=sorted(entries),
            class_counts={k: sum(1 for v in entries.values() if v == k) for k in sorted(set(entries.values()))},
        )
        for role, entries in merged.items()
    }
    shared = sorted(oid for oid, roles in presence.items() if len(roles) > 1)
    uniq = {}
    for oid, roles in presence.items():
        cls = next(props.get("LANDUSE_GR") for geom, props in land if props.get("OBJECTID", props.get("id")) == oid)
        uniq[oid] = cls
    for oid, cls in uniq.items():
        class_counts[cls] = class_counts.get(cls, 0) + 1
    return dict(
        fold=plan["fold"],
        test_zone=plan["test_zone"],
        val_zone=plan["val_zone"],
        per_role=per_role,
        shared_object_ids=shared,
        shared_by_class={c: sum(1 for o in shared if uniq[o] == c) for c in sorted(set(uniq.values()))},
        class_counts=class_counts,
        independent_objects=len(shared) == 0,
        note=(
            "objects are reference land-use polygons; 'present' means geometric overlap with the retained "
            "(guard-inset) role domain, not counted supervision"
        ),
    )


# ------------------------------------------------------------ streamed preflight
def _tile_roles(plan, grid, col, width):
    x0, res = grid["transform"][2], grid["transform"][0]
    return role_at(plan, x0 + (col + np.arange(width) + 0.5) * res)


def patch_positions(roles_cols, y, v, patch=128, min_labeled_fraction=0.25):
    """Patch windows whose full width lies in one role and that keep enough labelled pixels."""
    roles_cols = np.asarray(roles_cols)
    h, w = y.shape
    out = []
    for c in range(0, w - patch + 1, patch):
        role = int(roles_cols[c])
        if role == ROLE_EXCLUDED or not np.all(roles_cols[c : c + patch] == role):
            continue
        for r in range(0, h - patch + 1, patch):
            ys = y[r : r + patch, c : c + patch]
            vs = v[r : r + patch, c : c + patch]
            lab = int(np.count_nonzero(vs & (ys >= 0)))
            if lab >= min_labeled_fraction * patch * patch:
                out.append((role, (r, c)))
    return out


def negative_class_weight(hist):
    """Negative-pixel BCE weight from TRAIN counts, historical semantics.

    ``hist`` is the per-role ``[negative, positive]`` count pair.
    The historical balanced loss uses ``hist[0, 1] / hist[0, 0]``, i.e.
    n_pos / n_neg.  The weight multiplies negative pixels, so a positive-majority
    fold yields a weight above one.  Inverting this ratio silently trains the
    opposite rebalancing and is the defect this function prevents.
    """
    neg, pos = int(hist[0]), int(hist[1])
    if neg <= 0:
        return None
    return float(pos / neg)


def stream_support(plans, tile_dir, manifest, grid, patch=128, min_labeled_fraction=0.25):
    """Count retained class support and patch inventory per fold/role without loading the whole site."""
    tile_dir = Path(tile_dir)
    folds = []
    all_blockers = []
    for plan in plans:
        hist = {r: np.zeros(2, dtype="int64") for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST)}
        patches = {r: 0 for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST)}
        for it in manifest:
            h, w = int(it["height"]), int(it["width"])
            y = np.load(tile_dir / it["name"] / "y.npy", mmap_mode="r")[:h, :w]
            v = np.load(tile_dir / it["name"] / "v.npy", mmap_mode="r")[:h, :w]
            roles = _tile_roles(plan, grid, it["col"], w)
            labelled = np.asarray(v) & (np.asarray(y) >= 0)
            for role in hist:
                cols = roles == role
                if not cols.any():
                    continue
                m = labelled[:, cols]
                hist[role] += np.bincount(np.asarray(y)[:, cols][m], minlength=2) if m.any() else 0
                if h >= patch:
                    for role2, (r0, c0) in patch_positions(roles, np.asarray(y), np.asarray(v), patch, min_labeled_fraction):
                        if role2 == role:
                            patches[role] += 1
        missing = [ROLE_NAMES[r] for r in hist if hist[r].min() == 0]
        blockers = []
        for r in hist:
            if hist[r].sum() == 0:
                blockers.append(dict(fold=plan["fold"], role=ROLE_NAMES[r], reason="no_retained_pixels"))
            elif hist[r].min() == 0:
                blockers.append(dict(fold=plan["fold"], role=ROLE_NAMES[r], reason="class_missing"))
            if patches[r] == 0:
                blockers.append(dict(fold=plan["fold"], role=ROLE_NAMES[r], reason="no_eligible_patch"))
        folds.append(
            dict(
                fold=plan["fold"],
                hist={ROLE_NAMES[r]: [int(x) for x in hist[r]] for r in hist},
                patches={ROLE_NAMES[r]: patches[r] for r in patches},
                negative_weight=negative_class_weight(hist[ROLE_TRAIN]),
                negative_weight_formula="n_pos / n_neg (train role only)",
                negative_weight_reference="balanced loss, n_pos / n_neg",
            )
        )
        all_blockers.extend(blockers)
    return dict(
        folds=folds,
        starvation=dict(
            any=bool(all_blockers),
            roles_missing_class=sorted({b["role"] for b in all_blockers if b["reason"] == "class_missing"}),
        ),
        blockers=all_blockers,
        patch=patch,
        note="counts come from the retained baseline tiles; stale split.npy is never used",
    )


def train_normalization(plans, tile_dir, manifest, grid, channels=None):
    """Per-fold normalization from that fold's TRAIN-role labelled pixels only."""
    tile_dir = Path(tile_dir)
    channels = CHANNELS if channels is None else channels
    c = len(channels)
    acc = [dict(sum=np.zeros(c), sq=np.zeros(c), n=0) for _ in plans]
    for i, plan in enumerate(plans):
        for it in manifest:
            h, w = int(it["height"]), int(it["width"])
            y = np.asarray(np.load(tile_dir / it["name"] / "y.npy", mmap_mode="r")[:h, :w])
            v = np.asarray(np.load(tile_dir / it["name"] / "v.npy", mmap_mode="r")[:h, :w])
            cols = np.flatnonzero(_tile_roles(plan, grid, it["col"], w) == ROLE_TRAIN)
            if cols.size == 0:
                continue
            f = np.load(tile_dir / it["name"] / "f.npy", mmap_mode="r")[:c, :h, :w][:, :, cols]
            keep = v[:, cols] & (y[:, cols] >= 0)
            if not keep.any():
                continue
            vals = np.asarray(f)[:, keep].astype("float64")  # (C, n)
            acc[i]["sum"] += vals.sum(1)
            acc[i]["sq"] += (vals * vals).sum(1)
            acc[i]["n"] += int(vals.shape[1])
    out = []
    for i, plan in enumerate(plans):
        n = acc[i]["n"]
        if n == 0:
            out.append(
                dict(
                    fold=plan["fold"],
                    mean=None,
                    std=None,
                    pixels=0,
                    channels=channels,
                    state="no_train_role_pixels",
                    source="fold train-role labelled pixels only",
                    historical_normalization_reused=False,
                )
            )
            continue
        mean = acc[i]["sum"] / n
        var = np.maximum(acc[i]["sq"] / n - mean * mean, 1e-6)
        out.append(
            dict(
                fold=plan["fold"],
                mean=mean.tolist(),
                std=np.sqrt(var).tolist(),
                pixels=n,
                channels=channels,
                state="computed",
                source="fold train-role labelled pixels only",
                historical_normalization_reused=False,
            )
        )
    return dict(folds=out, note="computed independently per fold; baseline normalization is not reused")


# --------------------------------------------------------------- scoring pieces
def confusion(target, pred):
    return np.bincount(2 * target.astype("int64") + pred.astype("int64"), minlength=4).reshape(2, 2)


def scores_from_cm(cm):
    tn, fp, fn, tp = (int(v) for v in np.asarray(cm).ravel())
    n = tn + fp + fn + tp
    dice_pos = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    dice_neg = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else None
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return dict(
        n=n,
        confusion_matrix=[[tn, fp], [fn, tp]],
        precision=tp / (tp + fp) if tp + fp else None,
        recall=sensitivity,
        sensitivity=sensitivity,
        specificity=specificity,
        balanced_accuracy=(sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None,
        dice=dice_pos,
        dice_negative=None if dice_neg is None else float(dice_neg),
        macro_dice=None if dice_pos is None or dice_neg is None else float((dice_pos + dice_neg) / 2),
        iou=tp / (tp + fp + fn) if tp + fp + fn else None,
        accuracy=(tn + tp) / n if n else None,
    )



def threshold_sweep(prob, target, mask, grid=None, tie="closest_to_0.5"):
    grid = PREREG["threshold_grid"] if grid is None else list(grid)
    prob = np.asarray(prob, dtype="float64")
    target = np.asarray(target)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any() or target[mask].min() == target[mask].max():
        return dict(rows=[], best=None, selection="inner-validation macro Dice", reason="single-class or empty support")
    rows = []
    for t in grid:
        cm = confusion(target[mask], prob[mask] >= t)
        rows.append(dict(threshold=float(t), **scores_from_cm(cm)))
    scored = [r for r in rows if r["macro_dice"] is not None]
    if not scored:
        return dict(rows=rows, best=None, selection="inner-validation macro Dice", reason="undefined macro Dice")
    best = _select_row(scored, tie)
    return dict(
        rows=rows,
        best=best,
        selection="inner-validation macro Dice (mean of positive and negative Dice)",
        tie_break=tie,
        grid=grid,
    )


def _select_row(rows, tie="closest_to_0.5"):
    """Highest macro Dice; ties prefer the threshold nearest 0.5, preregistered in advance."""
    if tie == "closest_to_0.5":
        return max(rows, key=lambda r: (r["macro_dice"], -abs(r["threshold"] - 0.5), -r["threshold"]))
    return max(rows, key=lambda r: r["macro_dice"])


def _prob_stream(model, positions, manifest, tile_dir, mean, std, channels, patch, device, batch=8):
    """Yield (prob, target, mask) per patch without holding the fold's pixels in memory."""
    import torch
    from torch.utils.data import DataLoader

    ds = make_tiles_dataset(positions, manifest, tile_dir, mean, std, channels, patch)
    loader = DataLoader(ds, batch_size=batch, shuffle=False)
    model = model.to(device).eval()
    with torch.inference_mode():
        for x, y, m in loader:
            p = torch.sigmoid(model(x.to(device))).squeeze(1).float().cpu().numpy()
            yield p, y.squeeze(1).numpy(), m.squeeze(1).numpy().astype(bool)


def _cm_stream(model, positions, manifest, tile_dir, mean, std, channels, patch, device, thresholds, batch=8):
    cms = {float(t): np.zeros((2, 2), dtype="int64") for t in thresholds}
    for p, y, m in _prob_stream(model, positions, manifest, tile_dir, mean, std, channels, patch, device, batch):
        keep = m & (y >= 0)
        if not keep.any():
            continue
        for t in cms:
            cms[t] = cms[t] + confusion(y[keep], (p[keep] >= t).astype("int64"))
    return cms


def sweep_threshold(
    model, positions, manifest, tile_dir, mean, std, channels, patch=128, device="cpu", grid=None,
    tie="closest_to_0.5", batch=8, expect_fold=None, plan_digest=None,
):
    """Threshold selection on INNER VALIDATION positions only; the test role is refused."""
    if expect_fold is None or plan_digest is None:
        raise ValueError("sweep_threshold requires expect_fold and plan_digest provenance")
    assert_positions(positions, fold=expect_fold, role=ROLE_VAL, plan_digest=plan_digest, label="inner-validation")
    grid = PREREG["threshold_grid"] if grid is None else list(grid)
    cms = _cm_stream(model, positions, manifest, tile_dir, mean, std, channels, patch, device, grid, batch)
    rows = [dict(threshold=float(t), **scores_from_cm(cms[t])) for t in grid]
    scored = [r for r in rows if r["macro_dice"] is not None]
    out = dict(
        rows=rows,
        role="val",
        fold=int(expect_fold),
        plan_digest=str(plan_digest),
        selection="inner-validation macro Dice (mean of positive and negative Dice)",
        tie_break=tie,
        grid=[float(t) for t in grid],
        pixels=sum(int(cm.sum()) for cm in cms.values()) // max(len(cms), 1),
    )
    if not scored:
        out.update(best=None, reason="single-class or empty inner-validation support")
        return out
    out["best"] = _select_row(scored, tie)
    return out


def score_test(
    model, positions, manifest, tile_dir, mean, std, channels, patch=128, device="cpu",
    threshold=None, batch=8, expect_fold=None, plan_digest=None,
):
    """Score the outer test role once at the frozen threshold; no selection happens here."""
    if threshold is None:
        raise ValueError("score_test requires a threshold frozen on inner validation")
    if expect_fold is None or plan_digest is None:
        raise ValueError("score_test requires expect_fold and plan_digest provenance")
    assert_positions(positions, fold=expect_fold, role=ROLE_TEST, plan_digest=plan_digest, label="outer-test")
    cms = _cm_stream(model, positions, manifest, tile_dir, mean, std, channels, patch, device, [threshold], batch)
    cm = cms[float(threshold)]
    return dict(
        threshold=float(threshold),
        role="test",
        fold=int(expect_fold),
        plan_digest=str(plan_digest),
        metrics=scores_from_cm(cm),
        pixels=int(cm.sum()),
        note="single application; threshold was frozen on inner validation and not tuned on these pixels",
    )



# --------------------------------------------------- physical 90-degree rotation
EXPOSURE_ROTATION_CAVEAT = (
    "E* sums eight horizon directions (0..315 deg, 45 deg steps) and its incidence term is built from the same "
    "gradient, so a quarter-turn maps that direction set onto itself: the exposure channel is azimuth-invariant "
    "under 90 deg rotation. Rotation augmentation therefore adds no new E* variety; it can only re-express "
    "slope/elevation/aspect. This is stated in advance and is not a channel-selection result."
)


def rotate90_features(f, k):
    """Rotate a (C,H,W) terrain stack with y-ascending rows; aspect sin/cos are components, not angles."""
    k = int(k) % 4
    if k == 0:
        return np.array(f, copy=True)
    out = np.rot90(np.asarray(f), k, axes=(1, 2)).copy()
    s = out[2].copy()
    c = out[3].copy()
    for _ in range(k):
        s, c = c, -s
    out[2] = s
    out[3] = c
    return out


def rotate90_labels(y, v, k):
    """Target and validity masks follow the same quarter-turn as the feature stack."""
    return dict(y=np.rot90(np.asarray(y), int(k) % 4).copy(), v=np.rot90(np.asarray(v), int(k) % 4).copy())


def rotation_fixture_report(n=256, distances=(1, 2, 4, 8, 16, 32), resolution=0.5):
    """Round-trip check: rotate the features vs recompute them from rotated elevation."""
    from .terrain import terrain_features

    yy, xx = np.mgrid[0:n, 0:n]
    z = (0.9 * xx + 0.35 * yy + 6 * np.sin(xx / 9.0) * np.cos(yy / 13.0)).astype("float32")
    obs = np.ones(z.shape, bool)
    f, v = terrain_features(z, obs, resolution, list(distances))
    rows = []
    for k in (1, 2, 3):
        f_ref, v_ref = terrain_features(np.rot90(z, k), np.rot90(obs, k), resolution, list(distances))
        got = rotate90_features(f, k)
        both = v & v_ref
        rows.append(
            dict(
                k=k,
                compared_pixels=int(both.sum()),
                max_abs_diff={CHANNELS[c]: float(np.abs(got[c][both] - f_ref[c][both]).max()) for c in range(5)},
            )
        )
    return dict(
        fixture="synthetic asymmetric surface, y-ascending rows, 0.5 m",
        convention="aspect stored as (sin, cos) of atan2(-dz/dx, -dz/dy); compass bearing of downslope",
        checked=rows,
        exposure_invariant_by_construction=True,
        caveat=EXPOSURE_ROTATION_CAVEAT,
    )


# ------------------------------------------------------------------- run grid
def build_run_grid():
    """18 core runs (C4/C5 x 3 seeds x 3 folds) + 9 preregistered C4 rot90 runs."""
    runs = []
    for plan_fold in range(PREREG["folds"]):
        for seed in PREREG["seeds"]:
            for name, idx in PREREG["channel_sets"].items():
                runs.append(
                    dict(
                        run_id=f"fold{plan_fold}_seed{seed}_{name}",
                        fold=plan_fold,
                        seed=seed,
                        channels=name,
                        channel_indices=list(idx),
                        augmentation="none",
                        epochs_max=PREREG["epochs_max"],
                        patience=PREREG["patience"],
                        loss=PREREG["loss"],
                        threshold_grid=PREREG["threshold_grid"],
                        selection=PREREG["selection"],
                        status="proposed_not_launched",
                    )
                )
    for plan_fold in range(PREREG["folds"]):
        for seed in PREREG["seeds"]:
            runs.append(
                dict(
                    run_id=f"fold{plan_fold}_seed{seed}_C4_rot90",
                    fold=plan_fold,
                    seed=seed,
                    channels="C4",
                    channel_indices=list(PREREG["channel_sets"]["C4"]),
                    augmentation="rot90",
                    epochs_max=PREREG["epochs_max"],
                    patience=PREREG["patience"],
                    loss=PREREG["loss"],
                    threshold_grid=PREREG["threshold_grid"],
                    selection=PREREG["selection"],
                    arm="rotation_augmentation",
                    status="proposed_not_launched",
                )
            )
    return runs



# --------------------------------------------------------------- readiness gate
READINESS_STATES = {
    "completed": "executed in this preflight with recorded evidence",
    "implemented_unverified": "code exists and is unit tested, not yet executed on survey data",
    "designed_not_executed": "specification + tested helper only; no run",
    "unimplemented": "requested capability is absent",
    "blocked": "data or support condition prevents execution",
    "not_run": "dependent step not reached because no training was authorised",
}

READINESS_ITEMS = [
    ("protocol_draft", "draft", "preregistered 3-fold / 4-vs-5 channel protocol", "data"),
    ("preregistration", "draft", "seeds, budgets, loss, threshold sweep and selection rule frozen before any run", "data"),
    ("fold_split", "executable", "rotating contiguous zones with inner validation", "data"),
    ("fold_guard_audit", "executable", "measured effective guard >= 80 m each side", "data"),
    ("shared_object_audit", "executable", "source-object overlap across roles", "data"),
    ("class_support", "executable", "streamed per-role class support and starvation blockers", "data"),
    ("negative_class_weight", "executable", "negative-pixel BCE weight = n_pos/n_neg from each fold's TRAIN role only", "data"),
    ("patch_inventory", "executable", "eligible 128 px patches per role", "data"),
    ("normalization_train_only", "executable", "per-fold train-role normalisation", "data"),
    ("threshold_sweep", "executable", "inner-validation macro Dice threshold selection", "pipeline"),
    ("rotation_augmentation", "executable", "aspect-consistent 90 deg rotation, optional arm", "data"),
    ("random_forest_context", "comparator", "RF on own channels + multi-scale neighbourhood means", "pipeline"),
    ("role_provenance", "executable", "positions tagged with fold/role/plan digest and asserted in train/score", "pipeline"),
    ("gpu_training_loop", "executable", "fold-aware dataset and balanced-loss loop", "pipeline"),
    ("eighteen_run_grid", "proposal", "projected folds x seeds x channel sets = 18 runs", "pipeline"),
    ("outer_test_confirmation", "blocked_by_authorisation", "test scoring only after each fold's sweep is frozen", "pipeline"),
]


# The pipeline stage that turns checkpoints into the paper's numbers is not wired
# yet.  These three blockers are independent of data readiness; they are the
# launch-safety verdict from the independent quality review (C1, C2, RF gap).
PIPELINE_BLOCKERS = [
    dict(
        id="threshold_outer_test_wiring",
        items=["threshold_sweep", "outer_test_confirmation"],
        reason=(
            "threshold sweep and outer-test scoring are unit tested but have no launcher caller; "
            "a launch would produce checkpoints without a frozen threshold, test metrics or per-run evaluation"
        ),
    ),
    dict(
        id="role_provenance_missing",
        items=["role_provenance"],
        reason=(
            "positions are bare [tile,row,col] triples; fold/role/plan provenance is neither asserted "
            "nor persisted in the checkpoint, so a run cannot be tied to its claimed fold geometry"
        ),
    ),
    dict(
        id="random_forest_missing",
        items=["random_forest_context"],
        reason=(
            "the preregistered RandomForest comparator is absent (no sampler, no fit and no scikit-learn "
            "in the project interpreter); the comparison cannot run"
        ),
    ),
]


def readiness_manifest(evidence, blocks_launch, pipeline_ready=False, authorized=False):
    items = []
    block_reasons = []
    for item_id, kind, desc, stage in READINESS_ITEMS:
        ev = dict(evidence.get(item_id, {}))
        state = ev.pop("state", _default_state(item_id))
        blocks = state in {"blocked", "unimplemented"}
        if stage == "pipeline" and not pipeline_ready:
            blocks = True
        if blocks and state == "blocked":
            block_reasons.append(f"{item_id}: {ev.get('reason', 'blocked')}")
        items.append(
            dict(id=item_id, kind=kind, description=desc, stage=stage, state=state, evidence=ev, blocks_launch=blocks)
        )
    data_ready = all(not i["blocks_launch"] for i in items if i["stage"] == "data")
    pipeline_blockers = [] if pipeline_ready else [dict(b) for b in PIPELINE_BLOCKERS]
    manifest_blocks = bool(blocks_launch or not data_ready or pipeline_blockers)
    if pipeline_blockers:
        block_reasons.extend(f"{b['id']}: {b['reason']}" for b in pipeline_blockers)
    if pipeline_ready:
        status = "ready_authorized_local" if authorized else "ready_pending_authorization"
    else:
        status = "blocked_pipeline_incomplete"
    return dict(
        items=items,
        data_ready=data_ready,
        pipeline_ready=bool(pipeline_ready),
        readiness_scope="pipeline_closed_local_execution" if pipeline_ready else "preflight_only",
        blocks_launch=manifest_blocks,
        blockers=pipeline_blockers,
        block_reasons=block_reasons,
        authorization_required=True,
        authorization_recorded=PREREG["authorization"],
        launch_status=status,
        launch_note=(
            "the evaluation stage (threshold freeze + single outer-test scoring), typed role/fold/plan "
            "provenance and the contextual RandomForest comparator are wired; training still needs the "
            "explicit two-flag launcher (--run-training --authorize-local)"
        ),
        states=READINESS_STATES,
        note="draft protocol items are separated from executable items; no item implies training occurred",
    )


def _default_state(item_id):
    if item_id in {"protocol_draft", "preregistration"}:
        return "designed_not_executed"
    if item_id == "random_forest_context":
        return "designed_not_executed"
    if item_id in {"eighteen_run_grid"}:
        return "not_run"
    if item_id in {"outer_test_confirmation"}:
        return "not_run"
    return "implemented_unverified"


class LaunchRefused(RuntimeError):
    pass


def assert_launch_allowed(manifest, explicit_flag):
    if not explicit_flag:
        raise LaunchRefused(
            "dry-run default: no training launched. Pass --run-training only after reviewing the readiness manifest."
        )
    if manifest.get("blocks_launch"):
        reasons = manifest.get("block_reasons") or [
            f"{i['id']}={i['state']}" for i in manifest["items"] if i["blocks_launch"]
        ]
        raise LaunchRefused("launch blocked by readiness: " + "; ".join(reasons))
    return True


# ------------------------------------------------------------ RF comparator spec
RF_DESIGN = {
    "status": "implemented",
    "estimator": "RandomForestClassifier",
    "params": dict(PREREG["rf"]["params"]),
    "features": PREREG["rf"]["features"],
    "sample": PREREG["rf"]["sample"],
    "prevalence_weights": PREREG["rf"]["prevalence_weights"],
    "selection": "same fixed 0.10..0.90 threshold grid, macro Dice on inner validation only",
    "purpose": "tests whether a non-spatial learner without a learned encoder can match the U-Net on the same folds",
    "fits": PREREG["rf"]["fits"],
}


def rf_context_features(f, v, radii_px=(5, 15, 45)):
    """Per-pixel feature matrix: own channels + masked window means at several radii.

    Returns ``(features, names, support)``.  ``support`` keeps unsupported pixels
    explicit so a neighbourhood mean is never silently computed from partial
    coverage without the caller being able to mask it.
    """
    from scipy import ndimage as ndi

    f = np.asarray(f, dtype="float32")
    v = np.asarray(v, dtype="float32")
    c, h, w = f.shape
    own = f.reshape(c, -1).T
    names = [f"{CHANNELS[i]}_own" for i in range(c)]
    blocks = [own]
    num = f * v[None]
    den = v
    for r in radii_px:
        size = 2 * int(r) + 1
        sums = np.stack([ndi.uniform_filter(num[i], size=size, mode="nearest") for i in range(c)])
        cnt = ndi.uniform_filter(den, size=size, mode="nearest")
        mean = np.where(cnt > 0, sums / np.maximum(cnt, 1e-6), 0.0)
        blocks.append(mean.reshape(c, -1).T)
        names += [f"{CHANNELS[i]}_mean_r{r}" for i in range(c)]
    feats = np.concatenate(blocks, axis=1).astype("float32")
    support = (np.asarray(v) > 0)
    return feats, names, support


def prevalence_weights(y, prevalence_pos):
    """Sample weights that restore the population class prior after stratified sampling.

    The training sample is deliberately 50/50, so each class represents twice or
    half its population share; dividing by the sampling share restores the prior.
    """
    y = np.asarray(y).astype("int64")
    p = float(prevalence_pos)
    if not 0 <= p <= 1:
        raise ValueError(f"prevalence_pos must be in [0,1], got {p}")
    w_pos = p / 0.5
    w_neg = (1.0 - p) / 0.5
    return np.where(y == 1, w_pos, w_neg).astype("float64")


def collect_rf_samples(
    positions, manifest, tile_dir, patch=128, radii_px=(5, 15, 45),
    n_per_class=100_000, seed=42, channel_indices=(0, 1, 2, 3, 4),
    mean=None, std=None, prevalence_pos=None, max_patches=None,
):
    """Bounded class-stratified pixel sample from tagged patches of one role.

    Context features are computed per patch before sampling, so a sampled pixel
    keeps its real neighbourhood context.  Sampling is capped at
    ``n_per_class`` per class regardless of how many patches are available.
    """
    if n_per_class <= 0:
        raise ValueError("n_per_class must be positive")
    tile_dir = Path(tile_dir)
    channels = list(channel_indices)
    mean = np.zeros(len(CHANNELS), dtype="float32") if mean is None else np.asarray(mean, dtype="float32")
    std = np.ones(len(CHANNELS), dtype="float32") if std is None else np.asarray(std, dtype="float32")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(positions))
    if max_patches is not None:
        order = order[: int(max_patches)]
    pos_X, neg_X = [], []
    n_pos = n_neg = 0
    seen_pos = seen_neg = 0
    names = None
    mm = {}
    for idx in order:
        if n_pos >= n_per_class and n_neg >= n_per_class:
            break
        p = positions[int(idx)]
        path = tile_dir / manifest[int(p["tile"])]["name"]
        key = str(path)
        if key not in mm:
            mm[key] = (
                np.load(path / "y.npy", mmap_mode="r"),
                np.load(path / "v.npy", mmap_mode="r"),
                np.load(path / "f.npy", mmap_mode="r"),
            )
        y_mm, v_mm, f_mm = mm[key]
        r0, c0 = int(p["row"]), int(p["col"])
        y = np.asarray(y_mm[r0:r0 + patch, c0:c0 + patch])
        v = np.asarray(v_mm[r0:r0 + patch, c0:c0 + patch])
        f = np.asarray(f_mm[:, r0:r0 + patch, c0:c0 + patch])[channels]
        f = (f - mean[channels, None, None]) / std[channels, None, None]
        X, names, support = rf_context_features(f, v, radii_px)
        m = support.reshape(-1) & (y.reshape(-1) >= 0)
        if not m.any():
            continue
        lab = y.reshape(-1)[m]
        Xm = X[m]
        seen_pos += int((lab == 1).sum())
        seen_neg += int((lab == 0).sum())
        if (lab == 1).any() and n_pos < n_per_class:
            take = min(int((lab == 1).sum()), n_per_class - n_pos)
            sel = rng.choice(np.flatnonzero(lab == 1), size=take, replace=False)
            pos_X.append(Xm[sel])
            n_pos += take
        if (lab == 0).any() and n_neg < n_per_class:
            take = min(int((lab == 0).sum()), n_per_class - n_neg)
            sel = rng.choice(np.flatnonzero(lab == 0), size=take, replace=False)
            neg_X.append(Xm[sel])
            n_neg += take
    if not pos_X or not neg_X:
        raise ValueError(f"RF sample lacks a class: got {n_pos} positive and {n_neg} negative pixels")
    X = np.concatenate(pos_X + neg_X, axis=0)
    y = np.concatenate([np.ones(n_pos, dtype="int8"), np.zeros(n_neg, dtype="int8")])
    p = float(seen_pos / max(seen_pos + seen_neg, 1)) if prevalence_pos is None else float(prevalence_pos)
    w = prevalence_weights(y, p)
    # The sample is exactly 50/50, so the population prevalence is recoverable
    # from the restored positive weight; keep it alongside the matrices.
    collect_rf_samples.last_sample = dict(
        names=names, n_pos=int(n_pos), n_neg=int(n_neg), patches_used=len(mm),
        n_per_class=int(n_per_class), seed=int(seed), prevalence_pos=p,
        radii_px=list(radii_px), channel_indices=channels,
    )
    return X, y, w


def _rf_predict_proba(model, positions, manifest, tile_dir, patch, radii_px, mean, std,
                      channel_indices, max_patches=None, seed=7, max_pixels_per_patch=300):
    """Bounded predictive pass over patches; returns concatenated y and probabilities.

    Every requested patch is visited, but at most ``max_pixels_per_patch`` valid
    pixels are drawn uniformly from each patch.  Uniform subsampling preserves the
    patch's class prevalence in expectation and keeps the evaluation matrix small.
    """
    rng = np.random.default_rng(int(seed))
    tile_dir = Path(tile_dir)
    order = rng.permutation(len(positions))
    if max_patches is not None:
        order = order[: int(max_patches)]
    ys, ps = [], []
    mm = {}
    channels = list(channel_indices)
    mean = np.asarray(mean, dtype="float32")
    std = np.asarray(std, dtype="float32")
    for idx in order:
        p = positions[int(idx)]
        path = tile_dir / manifest[int(p["tile"])]["name"]
        key = str(path)
        if key not in mm:
            mm[key] = (
                np.load(path / "y.npy", mmap_mode="r"),
                np.load(path / "v.npy", mmap_mode="r"),
                np.load(path / "f.npy", mmap_mode="r"),
            )
        y_mm, v_mm, f_mm = mm[key]
        r0, c0 = int(p["row"]), int(p["col"])
        y = np.asarray(y_mm[r0:r0 + patch, c0:c0 + patch])
        v = np.asarray(v_mm[r0:r0 + patch, c0:c0 + patch])
        f = np.asarray(f_mm[:, r0:r0 + patch, c0:c0 + patch])[channels]
        f = (f - mean[channels, None, None]) / std[channels, None, None]
        X, _, support = rf_context_features(f, v, radii_px)
        keep = np.flatnonzero(support.reshape(-1) & (y.reshape(-1) >= 0))
        if keep.size == 0:
            continue
        if max_pixels_per_patch is not None and keep.size > int(max_pixels_per_patch):
            keep = np.sort(rng.choice(keep, size=int(max_pixels_per_patch), replace=False))
        ys.append(y.reshape(-1)[keep])
        ps.append(model.predict_proba(X[keep])[:, 1].astype("float32"))
    if not ys:
        raise ValueError("RF evaluation sample is empty")
    return np.concatenate(ys), np.concatenate(ps)


def train_random_forest_fold(
    fold, positions_train, positions_val, positions_test, manifest, tile_dir, mean, std,
    out_dir, plan_digest, n_per_class=100_000, authorized=False, seed=42,
    radii_px=(5, 15, 45), prevalence_pos=None, max_patches=None, max_eval_patches=None,
):
    """Fit one bounded contextual RF for a fold and score its outer test once."""
    if not authorized:
        raise LaunchRefused("train_random_forest_fold is gated: no fit without explicit authorisation")
    assert_positions(positions_train, fold=fold, role=ROLE_TRAIN, plan_digest=plan_digest, label="rf-train")
    assert_positions(positions_val, fold=fold, role=ROLE_VAL, plan_digest=plan_digest, label="rf-val")
    assert_positions(positions_test, fold=fold, role=ROLE_TEST, plan_digest=plan_digest, label="rf-test")
    assert_disjoint(dict(train=positions_train, val=positions_val, test=positions_test))
    from joblib import dump
    from sklearn.ensemble import RandomForestClassifier

    out = Path(out_dir) / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=False)
    started = utc_now()
    X, y, w = collect_rf_samples(
        positions_train, manifest, tile_dir, patch=PREREG["patch"], radii_px=radii_px,
        n_per_class=n_per_class, seed=seed, mean=mean, std=std,
        prevalence_pos=prevalence_pos, max_patches=max_patches,
    )
    sample_info = dict(collect_rf_samples.last_sample)
    sample_info["pixels"] = int(len(y))
    sample_info["prevalence_pos"] = float(0.5 * w[y == 1].mean()) if prevalence_pos is None else float(prevalence_pos)
    weight_means = dict(mean_pos=float(w[y == 1].mean()), mean_neg=float(w[y == 0].mean()))
    clf = RandomForestClassifier(**RF_DESIGN["params"])
    clf.fit(X, y, sample_weight=w)
    del X, y, w
    yv, pv = _rf_predict_proba(
        clf, positions_val, manifest, tile_dir, PREREG["patch"], radii_px, mean, std,
        sample_info["channel_indices"], max_patches=max_eval_patches, seed=seed + 1,
    )
    sweep = threshold_sweep(pv, yv, np.ones_like(yv, dtype=bool), grid=PREREG["threshold_grid"])
    if sweep.get("best") is None:
        raise ValueError(f"RF fold {fold}: inner-validation macro Dice undefined")
    frozen = float(sweep["best"]["threshold"])
    yt, pt = _rf_predict_proba(
        clf, positions_test, manifest, tile_dir, PREREG["patch"], radii_px, mean, std,
        sample_info["channel_indices"], max_patches=max_eval_patches, seed=seed + 2,
    )
    test_cm = confusion(yt, (pt >= frozen).astype("int64"))
    test = dict(threshold=frozen, metrics=scores_from_cm(test_cm), pixels=int(test_cm.sum()),
                note="single application; threshold frozen on inner validation")
    dump(clf, out / "model.joblib", compress=3)
    imp = sorted(
        (dict(feature=n, importance=float(v)) for n, v in zip(sample_info["names"], clf.feature_importances_)),
        key=lambda r: -r["importance"],
    )
    write_csv(out / "feature_importance.csv", imp)
    rows = [dict(split="val", threshold=r["threshold"], **{k: r[k] for k in (
        "n", "dice", "dice_negative", "macro_dice", "iou", "precision", "recall", "specificity",
        "balanced_accuracy", "accuracy")}, tn=r["confusion_matrix"][0][0], fp=r["confusion_matrix"][0][1],
        fn=r["confusion_matrix"][1][0], tp=r["confusion_matrix"][1][1]) for r in sweep["rows"]]
    rows.append(dict(split="test", threshold=frozen, **{k: test["metrics"][k] for k in (
        "n", "dice", "dice_negative", "macro_dice", "iou", "precision", "recall", "specificity",
        "balanced_accuracy", "accuracy")}, tn=test_cm[0, 0], fp=test_cm[0, 1],
        fn=test_cm[1, 0], tp=test_cm[1, 1]))
    write_csv(out / "metrics.csv", rows)
    doc = dict(
        fold=int(fold), plan_digest=str(plan_digest), started_utc=started, finished_utc=utc_now(),
        design=RF_DESIGN, sample=sample_info, sample_weights=dict(
            formula="w_pos=p/0.5, w_neg=(1-p)/0.5", prevalence_pos=sample_info["prevalence_pos"],
            **weight_means,
        ),
        threshold_selection=dict(
            grid=PREREG["threshold_grid"], rows=sweep["rows"], best=sweep["best"],
            frozen_threshold=frozen, role="val", selection=sweep["selection"],
            val_pixels=int(len(yv)), val_positives=int(yv.sum()),
        ),
        test=test,
        provenance=dict(
            fold=int(fold), plan_digest=str(plan_digest), roles_asserted=["train", "val", "test"],
            disjoint_roles=True, sample_from=[ROLE_NAMES[r] for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST)],
        ),
    )
    write_json(out / "evaluation.json", doc)
    return dict(
        fold=int(fold), threshold=frozen, test=scores_from_cm(test_cm),
        sample=sample_info, path=str(out),
    )



# ------------------------------------------------------------- fold-aware runner
def build_positions(plan, tile_dir, manifest, grid, role, patch=128, min_labeled_fraction=0.25):
    """Typed patch positions for one role of one fold; derived from the plan, never split.npy."""
    tile_dir = Path(tile_dir)
    digest = plan_digest(plan)
    out = []
    for i, it in enumerate(manifest):
        h, w = int(it["height"]), int(it["width"])
        y = np.asarray(np.load(tile_dir / it["name"] / "y.npy", mmap_mode="r")[:h, :w])
        v = np.asarray(np.load(tile_dir / it["name"] / "v.npy", mmap_mode="r")[:h, :w])
        roles = _tile_roles(plan, grid, it["col"], w)
        for r0, (rr, cc) in patch_positions(roles, y, v, patch, min_labeled_fraction):
            if r0 == role:
                out.append(
                    dict(tile=int(i), row=int(rr), col=int(cc), fold=int(plan["fold"]),
                         role=int(role), plan_digest=digest)
                )
    return out



def balanced_loss(z, y, m, negative_weight):
    """Negative-class weighted BCE plus the historical 0.5 * Dice term."""
    import torch

    z = z.float()
    y = y.float()
    m = m.float()
    weights = torch.where(y > 0.5, torch.ones_like(y), torch.full_like(y, float(negative_weight))) * m
    bce = (
        torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * weights
    ).sum() / weights.sum().clamp_min(1)
    p = z.sigmoid() * m
    t = y * m
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + 0.5 * dice


def make_tiles_dataset(positions, manifest, tile_dir, mean, std, channel_indices, patch, augment=False, seed=0):
    """Lazy torch Dataset over typed positions; mmaps are opened once per tile."""
    import torch
    from torch.utils.data import Dataset

    tile_dir = Path(tile_dir)
    mean = np.asarray(mean, dtype="float32")[:, None, None]
    std = np.asarray(std, dtype="float32")[:, None, None]
    channels = list(channel_indices)
    rng = np.random.default_rng(seed)
    cache = {}

    def arrays(k):
        path = tile_dir / manifest[k]["name"]
        key = str(path)
        if key not in cache:
            cache[key] = (
                np.load(path / "y.npy", mmap_mode="r"),
                np.load(path / "v.npy", mmap_mode="r"),
                np.load(path / "f.npy", mmap_mode="r"),
            )
        return cache[key]

    class FoldTiles(Dataset):
        def __len__(self):
            return len(positions)

        def __getitem__(self, i):
            p = positions[i]
            k, r, c = int(p["tile"]), int(p["row"]), int(p["col"])
            y_mm, v_mm, f_mm = arrays(k)
            y = np.asarray(y_mm[r : r + patch, c : c + patch])
            v = np.asarray(v_mm[r : r + patch, c : c + patch])
            # Read the window before selecting channels: touching f[:, ...] first
            # decodes the whole 512x512 tile on every sample.
            f = np.asarray(f_mm[:, r : r + patch, c : c + patch])[channels]
            if augment:
                kk = int(rng.integers(1, 4))
                f = rotate90_features(f, kk)
                rot = rotate90_labels(y, v, kk)
                y, v = rot["y"], rot["v"]
            x = np.where(v[None], (f - mean[channels]) / std[channels], 0).astype("float32")
            m = v & (y >= 0)
            return (
                torch.from_numpy(x),
                torch.from_numpy(np.maximum(y, 0)[None].astype("float32")),
                torch.from_numpy(m[None].astype("float32")),
            )

    return FoldTiles()



def _validate(model, loader, device):
    import torch

    model.eval()
    total = 0.0
    n = 0
    cm = np.zeros((2, 2), dtype="int64")
    with torch.inference_mode():
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                z = model(x).float()
            total += float((torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * m).sum())
            n += int(m.sum())
            mask = m.cpu().numpy().astype(bool)
            cm += confusion(y.cpu().numpy()[mask], z.sigmoid().cpu().numpy()[mask] >= 0.5)
    return total / max(n, 1), scores_from_cm(cm)


def load_checkpoint_model(path, device="cpu"):
    """Rebuild the exact U-Net recorded in a checkpoint and return it with its config."""
    import torch

    from .model import UNet

    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = UNet(len(cfg["channel_indices"]), int(cfg["base_filters"]), 0.1).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def evaluate_checkpoint(
    checkpoint_path, run, positions_val, positions_test, manifest, tile_dir, out_dir,
    plan_digest, device="cpu", batch=8, patch=None,
):
    """C1 closure: sweep thresholds on inner validation, freeze, score outer test once."""
    model, ck = load_checkpoint_model(checkpoint_path, device=device)
    cfg = ck["config"]
    patch = int(cfg.get("patch", PREREG["patch"]) if patch is None else patch)
    channels = list(cfg["channel_indices"])
    mean = np.asarray(ck["normalization"]["mean"], dtype="float32")
    std = np.asarray(ck["normalization"]["std"], dtype="float32")
    fold = int(run["fold"])
    sweep = sweep_threshold(
        model, positions_val, manifest, tile_dir, mean, std, channels,
        patch=patch, device=device, grid=PREREG["threshold_grid"], batch=batch,
        expect_fold=fold, plan_digest=plan_digest,
    )
    if sweep.get("best") is None:
        raise ValueError(f"{run['run_id']}: inner-validation macro Dice undefined; cannot freeze a threshold")
    frozen = float(sweep["best"]["threshold"])
    test = score_test(
        model, positions_test, manifest, tile_dir, mean, std, channels,
        patch=patch, device=device, threshold=frozen, batch=batch,
        expect_fold=fold, plan_digest=plan_digest,
    )
    doc = dict(
        run_id=run["run_id"], fold=fold, seed=int(run["seed"]), channels=run["channels"],
        channel_indices=channels, augmentation=run.get("augmentation", "none"),
        plan_digest=str(plan_digest),
        provenance=dict(
            fold=fold, plan_digest=str(plan_digest), roles_asserted=["val", "test"],
            val_role=ROLE_VAL, test_role=ROLE_TEST,
            disjoint_val_test=not bool(positions_overlap(positions_val, positions_test)),
            validation_patches=len(positions_val), test_patches=len(positions_test),
        ),
        checkpoint=dict(
            path=str(checkpoint_path), epoch=int(ck["epoch"]), val_bce=float(ck["val_bce"]),
            selection=PREREG["checkpoint_selection"],
        ),
        threshold_selection=dict(
            role="val", grid=PREREG["threshold_grid"], rows=sweep["rows"],
            best=sweep["best"], frozen_threshold=frozen, selection=sweep["selection"],
            tie_break=sweep.get("tie_break"), pixels=sweep.get("pixels"),
            note="selection used inner-validation pixels only; test was not loaded",
        ),
        test=test,
        evaluation_policy=PREREG["test_policy"],
    )
    write_json(out_dir / "evaluation.json", doc)
    rows = []
    for r in sweep["rows"]:
        rows.append(dict(split="val", threshold=r["threshold"], **{k: r[k] for k in (
            "n", "dice", "dice_negative", "macro_dice", "iou", "precision", "recall", "sensitivity",
            "specificity", "balanced_accuracy", "accuracy")},
            tn=r["confusion_matrix"][0][0], fp=r["confusion_matrix"][0][1],
            fn=r["confusion_matrix"][1][0], tp=r["confusion_matrix"][1][1]))
    m = test["metrics"]
    rows.append(dict(split="test", threshold=frozen, **{k: m[k] for k in (
        "n", "dice", "dice_negative", "macro_dice", "iou", "precision", "recall", "sensitivity",
        "specificity", "balanced_accuracy", "accuracy")},
        tn=m["confusion_matrix"][0][0], fp=m["confusion_matrix"][0][1],
        fn=m["confusion_matrix"][1][0], tp=m["confusion_matrix"][1][1]))
    write_csv(out_dir / "metrics.csv", rows)
    write_csv(out_dir / "thresholds.csv", [dict(
        threshold=r["threshold"], macro_dice=r["macro_dice"], dice=r["dice"],
        dice_negative=r["dice_negative"], balanced_accuracy=r["balanced_accuracy"],
        specificity=r["specificity"], selected=bool(r["threshold"] == frozen),
    ) for r in sweep["rows"]])
    return doc


def train_one_run(
    run,
    positions_train,
    positions_val,
    positions_test,
    manifest,
    tile_dir,
    mean,
    std,
    out_dir,
    authorized=False,
    device=None,
    patch=128,
    batch=16,
    epochs=None,
    patience=None,
    base_filters=32,
    lr=1e-4,
    max_patches=4096,
    plan_digest=None,
    source_hash=None,
    evaluate=True,
):
    """One preregistered run: train, freeze a validation threshold, score test once."""
    if not authorized:
        raise LaunchRefused("train_one_run is gated: no launch without explicit authorisation")
    if "negative_weight" not in run or run["negative_weight"] is None:
        raise ValueError(
            "run lacks negative_weight; derive it with stream_support (n_pos/n_neg of the TRAIN role), never default it"
        )
    negative_weight = float(run["negative_weight"])
    if not math.isfinite(negative_weight) or negative_weight <= 0:
        raise ValueError(f"negative_weight must be finite and positive, got {negative_weight!r}")
    digest = str(plan_digest if plan_digest is not None else run.get("plan_digest", ""))
    if not digest:
        raise ValueError("train_one_run requires a plan_digest (C2 provenance)")
    fold = int(run["fold"])
    # Provenance is asserted before any directory or GPU allocation is touched.
    assert_positions(positions_train, fold=fold, role=ROLE_TRAIN, plan_digest=digest, label="train")
    assert_positions(positions_val, fold=fold, role=ROLE_VAL, plan_digest=digest, label="val")
    assert_positions(positions_test, fold=fold, role=ROLE_TEST, plan_digest=digest, label="test")
    assert_disjoint(dict(train=positions_train, val=positions_val, test=positions_test))

    import random
    import time

    import torch
    from torch.utils.data import DataLoader

    from .model import UNet

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = str(device)
    epochs = int(run.get("epochs_max", PREREG["epochs_max"]) if epochs is None else epochs)
    patience = int(run.get("patience", PREREG["patience"]) if patience is None else patience)
    seed = int(run["seed"])
    channels = list(run["channel_indices"])
    weights = np.asarray(mean, dtype="float32")
    stdv = np.asarray(std, dtype="float32")
    fold_dir = Path(out_dir) / str(run["run_id"])
    fold_dir.mkdir(parents=True, exist_ok=False)
    pos = list(positions_train)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(8)
    model = UNet(len(channels), base_filters, 0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=PREREG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5, min_lr=1e-6)
    val_loader = DataLoader(
        make_tiles_dataset(positions_val, manifest, tile_dir, weights, stdv, channels, patch),
        batch_size=min(batch * 2, max(1, len(positions_val))),
    )
    best = float("inf")
    best_epoch = None
    bad = 0
    history = []
    started = time.time()
    started_utc = utc_now()
    for epoch in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng(seed + epoch)
        idx = rng.permutation(len(pos))[: min(max_patches, len(pos))]
        loader = DataLoader(
            make_tiles_dataset([pos[i] for i in idx], manifest, tile_dir, weights, stdv, channels, patch,
                               augment=run.get("augmentation", "none") == "rot90", seed=seed * 1000 + epoch),
            batch_size=batch,
        )
        total = 0.0
        steps = 0
        lr_used = opt.param_groups[0]["lr"]
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = balanced_loss(model(x), y, m, negative_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            steps += 1
        val_bce, val_metrics = _validate(model, val_loader, device)
        sched.step(val_bce)
        history.append(
            dict(
                epoch=epoch,
                train_stochastic_loss=total / max(steps, 1),
                val_bce=val_bce,
                val_metrics=val_metrics,
                learning_rate_used=lr_used,
                seconds=time.time() - started,
                patches=len(idx),
            )
        )
        write_json(fold_dir / "history.json", history)
        write_csv(
            fold_dir / "history.csv",
            [dict(epoch=h["epoch"], train_stochastic_loss=h["train_stochastic_loss"],
                  val_bce=h["val_bce"], val_dice=h["val_metrics"]["dice"],
                  val_dice_negative=h["val_metrics"]["dice_negative"],
                  val_macro_dice=h["val_metrics"]["macro_dice"],
                  val_balanced_accuracy=h["val_metrics"]["balanced_accuracy"],
                  learning_rate_used=h["learning_rate_used"], seconds=h["seconds"],
                  patches=h["patches"]) for h in history],
        )
        ckpt = dict(
            model=model.state_dict(),
            seed=seed,
            epoch=epoch,
            val_bce=val_bce,
            normalization=dict(mean=list(map(float, weights)), std=list(map(float, stdv))),
            config=dict(run, patch=patch, batch=batch, base_filters=base_filters, device=device,
                        plan_digest=digest, source_hash=source_hash),
            provenance=dict(fold=fold, plan_digest=digest, role=ROLE_NAMES[ROLE_TRAIN],
                            positions_train=len(positions_train), positions_val=len(positions_val),
                            positions_test=len(positions_test), disjoint_roles=True),
        )
        torch.save(ckpt, fold_dir / "last.pt")
        if val_bce < best:
            best = val_bce
            best_epoch = epoch
            bad = 0
            torch.save(ckpt, fold_dir / "best.pt")
        else:
            bad += 1
        if bad >= patience:
            break
    summary = dict(
        run_id=run["run_id"],
        fold=fold,
        seed=seed,
        channels=run["channels"],
        augmentation=run.get("augmentation", "none"),
        epochs=len(history),
        stop="patience" if bad >= patience else "epoch_cap",
        best_val_bce=best,
        best_epoch=best_epoch,
        checkpoint_selection=dict(
            criterion="lowest inner-validation BCE", best_epoch=best_epoch, best_val_bce=best,
            checkpoint_path=str(fold_dir / "best.pt"), last_checkpoint_path=str(fold_dir / "last.pt"),
        ),
        plan_digest=digest,
        source_hash=source_hash,
        started_utc=started_utc,
        finished_utc=utc_now(),
        command_line=" ".join(sys.argv),
        python=sys.version.split()[0],
        platform=platform.platform(),
        device=device,
        gpu=(torch.cuda.get_device_name(0) if device == "cuda" else None),
        seconds=time.time() - started,
    )
    if evaluate:
        ev = evaluate_checkpoint(
            fold_dir / "best.pt", run, positions_val, positions_test, manifest, tile_dir,
            fold_dir, digest, device=device, batch=8, patch=patch,
        )
        summary["evaluation"] = dict(
            path=str(fold_dir / "evaluation.json"),
            frozen_threshold=ev["threshold_selection"]["frozen_threshold"],
            test=ev["test"]["metrics"],
        )
    write_json(fold_dir / "TRAIN_DONE.json", summary)
    return summary



# ------------------------------------------------------------------- preflight
BASELINE_FILES = [
    "manifest.json",
    "protocol.json",
    "support.json",
    "normalization.json",
    "split_frozen.json",
    "grid.json",
    "source.json",
]


def fingerprint(dir_path, extra_glob="tiles/*/*.npy"):
    import hashlib

    dir_path = Path(dir_path)
    out = {}
    for name in BASELINE_FILES:
        p = dir_path / name
        if p.exists():
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    files = sorted(dir_path.glob(extra_glob))
    out["_tile_array_count"] = len(files)
    if files:
        agg = hashlib.sha256()
        for p in files:
            st = p.stat()
            agg.update(f"{p.relative_to(dir_path)}:{st.st_size}:{st.st_mtime_ns}".encode())
        out["_tile_array_mtime_fingerprint"] = agg.hexdigest()
    return out


def read_zip_layer(zip_path, suffix):
    """Read a shapefile layer straight out of the reference ZIP (read-only)."""
    import io
    import zipfile

    import shapefile as pyshp
    from shapely.geometry import shape

    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(suffix))
        stem = name[:-4]
        reader = pyshp.Reader(
            shp=io.BytesIO(z.read(name)),
            shx=io.BytesIO(z.read(stem + ".shx")),
            dbf=io.BytesIO(z.read(stem + ".dbf")),
            encodingErrors="replace",
        )
        keys = [f[0] for f in reader.fields[1:]]
        return [(shape(s.shape.__geo_interface__), dict(zip(keys, s.record))) for s in reader.iterShapeRecords()]


def column_profile(manifest, tile_dir, n_columns):
    prof = np.zeros(int(n_columns), dtype="int64")
    for it in manifest:
        h, w = int(it["height"]), int(it["width"])
        v = np.asarray(np.load(Path(tile_dir) / it["name"] / "v.npy", mmap_mode="r")[:h, :w])
        prof[int(it["col"]) : int(it["col"]) + w] += v.sum(0)
    return prof


def _grid_columns(grid, manifest):
    if grid.get("width"):
        return int(grid["width"])
    return max(int(it["col"]) + int(it["width"]) for it in manifest)


def _grid_y_range(grid, manifest):
    top = float(grid["transform"][5])
    res = float(grid["transform"][4])
    bottom = min(top - (int(it["row"]) + int(it["height"])) * abs(res) for it in manifest)
    return (bottom, top)


def preflight(
    out_dir=OUTDIR,
    tile_dir=None,
    manifest=None,
    grid=None,
    land=None,
    profile=None,
    write=True,
    guard_m=None,
    patch=None,
    baseline_dir=None,
    data_dir=None,
    landuse_zip=None,
    landuse_layer=None,
    pipeline_verified=False,
    full_hashes=False,
    authorized=False,
):
    """Read-only preflight over the retained baseline tiles; never launches training."""
    import time

    baseline_dir = BASE if baseline_dir is None else Path(baseline_dir)
    if baseline_dir is None:
        raise ValueError("preflight needs baseline_dir (argument or THESIS_BASE_DIR environment variable)")

    tile_dir = baseline_dir / "tiles" if tile_dir is None else Path(tile_dir)
    manifest = json.loads((baseline_dir / "manifest.json").read_text()) if manifest is None else manifest
    grid = json.loads((baseline_dir / "grid.json").read_text()) if grid is None else grid
    guard_m = PREREG["guard_m_each_side"] if guard_m is None else float(guard_m)
    patch = PREREG["patch"] if patch is None else int(patch)
    res = float(grid["transform"][0])
    x0 = float(grid["transform"][2])

    before = fingerprint(baseline_dir)
    source_hash_before = source_full_hashes(tile_dir, manifest) if full_hashes else None
    if write:
        out = Path(out_dir)
        refuse_existing(out)
        out.mkdir(parents=True, exist_ok=True)

    n_cols = _grid_columns(grid, manifest)
    if profile is None:
        profile = column_profile(manifest, tile_dir, n_cols)
    cuts = zones_from_profile(profile, x0, res)
    plans = fold_plans(cuts, profile, x0, res, guard_m=guard_m)
    guard_rows = [guard_audit(p, plan_x(p)) for p in plans]
    guard_ok = all(
        g["min_clearance_m"] + 1e-9 >= guard_m
        and all(v is not None and v + 1e-9 >= 2 * guard_m for v in g["pairwise_min_m"].values())
        for g in guard_rows
    )

    if land is None:
        if landuse_zip is None or landuse_layer is None:
            raise ValueError(
                "no reference polygons supplied: pass land=[(shapely_geom, props), ...] or set landuse_zip and landuse_layer"
            )
        land = read_zip_layer(Path(landuse_zip), landuse_layer)
    y_range = _grid_y_range(grid, manifest)
    objects = [classify_source_objects(p, land, y_range) for p in plans]

    support = stream_support(plans, tile_dir, manifest, grid, patch=patch)
    positions = {}
    for plan in plans:
        positions[plan["fold"]] = {
            role: build_positions(plan, tile_dir, manifest, grid, role, patch=patch)
            for role in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST)
        }
    norms = train_normalization(plans, tile_dir, manifest, grid)
    fixture = rotation_fixture_report()

    runs = build_run_grid()
    blocker_rows = list(support["blockers"])
    patch_ok = all(
        len(positions[f][r]) > 0 for f in positions for r in (ROLE_TRAIN, ROLE_VAL)
    )
    if not patch_ok:
        blocker_rows.append(dict(fold=None, role=None, reason="train_or_val_patch_absent"))
    norm_ok = all(n["pixels"] > 0 for n in norms["folds"])
    if not norm_ok:
        blocker_rows.append(dict(fold=None, role="train", reason="normalization_has_no_train_pixels"))
    sklearn_present = bool(__import__("importlib").util.find_spec("sklearn"))

    states = {
        "protocol_draft": ("completed", dict(document="protokol_draf.json")),
        "preregistration": ("completed", dict(frozen_before_runs=True, seeds=PREREG["seeds"])),
        "fold_split": ("completed", dict(cuts_x=cuts, zones=3, folds=3)),
        "fold_guard_audit": (
            "completed" if guard_ok else "blocked",
            dict(guard_m=guard_m, min_clearance_m=[g["min_clearance_m"] for g in guard_rows],
                 reason=None if guard_ok else "measured clearance below guard"),
        ),
        "shared_object_audit": (
            "completed",
            dict(shared_objects={o["fold"]: len(o["shared_object_ids"]) for o in objects}),
        ),
        "class_support": (
            "completed" if not support["blockers"] else "blocked",
            dict(folds=support["folds"], blockers=support["blockers"],
                 reason=None if not support["blockers"] else "; ".join(
                     f"fold{b['fold']}:{b['role']}:{b['reason']}" for b in support["blockers"][:4])),
        ),
        "negative_class_weight": (
            "completed" if all(f["negative_weight"] is not None for f in support["folds"]) else "blocked",
            dict(
                formula="n_pos / n_neg (train role only)",
                reference="balanced loss, n_pos / n_neg",
                values={f["fold"]: f["negative_weight"] for f in support["folds"]},
                reason=None if all(f["negative_weight"] is not None for f in support["folds"]) else "a fold has no negative train pixels",
            ),
        ),
        "patch_inventory": (
            "completed" if patch_ok else "blocked",
            dict(counts={f: {ROLE_NAMES[r]: len(positions[f][r]) for r in positions[f]} for f in positions},
                 reason=None if patch_ok else "a fold has no train or validation patches"),
        ),
        "normalization_train_only": (
            "completed" if norm_ok else "blocked",
            dict(pixels={n["fold"]: n["pixels"] for n in norms["folds"]},
                 reason=None if norm_ok else "a fold has no train-role pixels"),
        ),
        "threshold_sweep": (
            "completed" if pipeline_verified else "implemented_unverified",
            dict(
                grid=PREREG["threshold_grid"],
                wired_to_launcher=bool(pipeline_verified),
                caller="evaluate_checkpoint" if pipeline_verified else None,
                selection="inner-validation macro Dice only",
                note=(
                    "per-run evaluation freezes the threshold from inner-validation pixels and writes "
                    "evaluation.json + thresholds.csv; the test role is not loaded during selection"
                ) if pipeline_verified else "unit tested but no launcher caller",
            ),
        ),
        "rotation_augmentation": (
            "implemented_unverified",
            dict(
                fixture_max_abs_diff=fixture["checked"],
                optional_arm=True,
                wired_to_launcher=bool(pipeline_verified),
                projected_runs=9,
                site_runs=0,
                note="aspect-consistent transform is fixture-verified and the C4 rot90 arm is in the 27-run grid; execution on survey data is recorded separately",
            ),
        ),
        "random_forest_context": (
            "completed" if (sklearn_present and pipeline_verified) else (
                "implemented_unverified" if sklearn_present else "unimplemented"
            ),
            dict(
                sklearn_available=sklearn_present,
                fitted=False,
                wired_to_launcher=bool(pipeline_verified),
                estimator="RandomForestClassifier",
                params=PREREG["rf"]["params"],
                sample=PREREG["rf"]["sample"],
                note="one bounded fit per fold on the fold's TRAIN role; same inner-validation threshold rule; test scored once",
            ),
        ),
        "role_provenance": (
            "completed",
            dict(
                positions_shape="[tile,row,col] + fold + role + plan_digest",
                plan_digest_recorded=True,
                role_asserted=True,
                digests={p["fold"]: plan_digest(p) for p in plans},
                asserted_at=["train_one_run", "sweep_threshold", "score_test", "train_random_forest_fold"],
                note="typed positions are asserted at every use site and persisted in checkpoints/evaluation.json",
            ),
        ),
        "gpu_training_loop": ("implemented_unverified", dict(cpu_unit_step=True, site_runs=0)),
        "eighteen_run_grid": (
            "not_run",
            dict(projected_runs=len(runs), composed_of="18 core + 9 rot90", launched=0 if not pipeline_verified else None),
        ),
        "outer_test_confirmation": (
            "completed" if pipeline_verified else "implemented_unverified",
            dict(
                functions=["evaluate_checkpoint", "sweep_threshold", "score_test"],
                wired_to_launcher=bool(pipeline_verified),
                threshold_frozen_before_test=True,
                note="each run scores its outer test exactly once at the frozen inner-validation threshold; no threshold is chosen on test pixels",
            ),
        ),
    }
    readiness = readiness_manifest(
        evidence={k: dict(v[1], state=v[0]) for k, v in states.items()},
        blocks_launch=bool(blocker_rows) or not guard_ok,
        pipeline_ready=bool(pipeline_verified),
        authorized=bool(authorized),
    )
    if blocker_rows:
        readiness["block_reasons"].extend(
            f"fold{b['fold']}:{b['role']}:{b['reason']}" for b in blocker_rows[:8]
        )

    after = fingerprint(baseline_dir)
    fingerprints_unchanged = before == after
    if not fingerprints_unchanged:
        raise RuntimeError("baseline artefacts changed during preflight")
    if source_hash_before is not None:
        source_hash_after = source_full_hashes(tile_dir, manifest)
        if source_hash_after["aggregate_sha256"] != source_hash_before["aggregate_sha256"]:
            raise RuntimeError("retained tile arrays changed during preflight (full SHA-256 mismatch)")

    digests = {p["fold"]: plan_digest(p) for p in plans}
    result = dict(
        cuts_x=cuts,
        folds=[
            dict(
                fold=p["fold"],
                test_zone=p["test_zone"],
                val_zone=p["val_zone"],
                segments=[[float(s), ROLE_NAMES[r]] for s, r in p["segments"]],
                boundaries=p["boundaries"],
                retained_span_m={ROLE_NAMES[r]: retained_span(p, r) for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST)},
            )
            for p in plans
        ],
        guards=guard_rows,
        objects=objects,
        support=support,
        positions={f: {ROLE_NAMES[r]: len(v) for r, v in d.items()} for f, d in positions.items()},
        normalization=norms,
        fixture=fixture,
        runs=runs,
        readiness=readiness,
        blockers=blocker_rows,
        fingerprints=dict(before=before, after=after, unchanged=fingerprints_unchanged),
        source_hash=source_hash_before,
        plan_digests=digests,
        pipeline_verified=bool(pipeline_verified),
        support_ha={f: {ROLE_NAMES[r]: round(sum(support["folds"][f]["hist"][ROLE_NAMES[r]]) * res * res / 10000, 2)
                        for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST)} for f in range(3)},
        _positions=positions,
        _plans=plans,
        _x=plan_x(plans[0]),
        _res=res,
    )

    if write:
        _write_documents(out, result, plans, manifest, grid, support, norms, fixture, runs, readiness, before,
                         tile_dir=tile_dir, baseline_dir=baseline_dir)
    return result


def _write_documents(out, result, plans, manifest, grid, support, norms, fixture, runs, readiness, fingerprint_before,
                     tile_dir=None, baseline_dir=None):
    out = Path(out)
    draft = dict(
        status="draft_not_approved",
        purpose=PREREG["purpose"],
        authorization=PREREG["authorization"],
        preregistered=dict(
            folds=PREREG["folds"],
            fold_design=PREREG["fold_design"],
            guard_m_each_side=PREREG["guard_m_each_side"],
            seeds=PREREG["seeds"],
            channel_sets={k: [CHANNELS[i] for i in v] for k, v in PREREG["channel_sets"].items()},
            epochs_max=PREREG["epochs_max"],
            patience=PREREG["patience"],
            loss=PREREG["loss"],
            negative_weight_formula="n_pos / n_neg from the fold's TRAIN role only",
            negative_weight_reference="balanced loss, n_pos / n_neg (historical semantics)",
            selection=PREREG["selection"],
            threshold_grid=PREREG["threshold_grid"],
            normalization=PREREG["normalization"],
            augmentation=PREREG["augmentation"],
            comparators=PREREG["comparators"],
        ),
        target="LANDUSE_GR binary reviewed land-use reference; NOT field microsite suitability",
        claims=PREREG["claims"],
        differences_from_retained_baseline=[
            "3 rotating contiguous zones with inner validation instead of one west-east split",
            "guard audited per role boundary (>= 80 m each side, pairwise >= 160 m)",
            "per-fold train-role normalisation instead of reusing the retained baseline's single train-zone normalisation",
            "threshold chosen on inner validation macro Dice instead of fixed 0.5",
            "4-channel (no E*) versus 5-channel preregistered ablation",
            "90-degree rotation offered as an optional arm, aspect-consistent, never selected after test",
            "RandomForest context comparator designed with the same folds",
        ],
    )
    steps = [
        dict(id=i["id"], kind=i["kind"], state=i["state"], blocks_launch=i["blocks_launch"], evidence=i["evidence"])
        for i in readiness["items"]
    ]
    exec_plan = dict(
        training_launched=False,
        authorized=readiness["launch_status"] == "ready_authorized_local",
        preflight_only=not result.get("pipeline_verified", False),
        pipeline_verified=bool(result.get("pipeline_verified", False)),
        launch_status=readiness["launch_status"],
        launch_requirement="close the pipeline blockers, then an explicit --run-training and a separate quality review",
        data_ready=readiness["data_ready"],
        data_support_ready=readiness["data_ready"],
        pipeline_ready=readiness["pipeline_ready"],
        blocks_launch=readiness["blocks_launch"],
        blockers=readiness["blockers"],
        block_reasons=readiness["block_reasons"],
        run_count_projected=len(runs),
        runs_status="proposed_not_launched",
        steps=steps,
        output_files=[
            "protokol_draf.json",
            "rencana_eksekusi.json",
            "lipatan_spasial.json",
            "guard_terukur.json",
            "objek_sumber.json",
            "dukungan_kelas_per_peran.json",
            "normalisasi_train_only.json",
            "augmentasi_rotasi90.json",
            "pembanding_rf.json",
            "grid_27_run.json",
            "prasregistrasi_lengkap.json",
            "posisi_patch.json",
            "konteks_eksekusi.json",
            "sidik_jari_sumber.json",
            "kesiapan.json",
            "sidik_jari_baseline.json",
            "status_peluncuran.json",
        ],
        note="a step marked implemented_unverified is unit tested but has not been executed on survey data",
    )
    write_json(out / "protokol_draf.json", draft)
    write_json(out / "rencana_eksekusi.json", exec_plan)
    write_json(
        out / "status_peluncuran.json",
        dict(
            authorized=readiness["launch_status"] == "ready_authorized_local",
            training_launched=False,
            status=readiness["launch_status"],
            preflight_only=not result.get("pipeline_verified", False),
            pipeline_verified=bool(result.get("pipeline_verified", False)),
            data_ready=readiness["data_ready"],
            pipeline_ready=readiness["pipeline_ready"],
            blocks_launch=readiness["blocks_launch"],
            blockers=readiness["blockers"],
            block_reasons=readiness["block_reasons"],
            authorization=PREREG["authorization"],
            requirement="explicit two-flag launch: --run-training --authorize-local; no other path reaches training",
        ),
    )
    write_json(
        out / "lipatan_spasial.json",
        dict(
            method=PREREG["fold_design"],
            cuts_x=result["cuts_x"],
            guard_m_each_side=PREREG["guard_m_each_side"],
            folds=result["folds"],
            retained_hectares=result["support_ha"],
            note="roles are easting bands over the retained baseline tiles; stale split.npy is not used",
        ),
    )
    write_json(out / "guard_terukur.json", dict(guard_m_required=PREREG["guard_m_each_side"], folds=result["guards"]))
    write_json(
        out / "objek_sumber.json",
        dict(
            folds=result["objects"],
            summary=dict(
                independent_objects=all(o["independent_objects"] for o in result["objects"]),
                statement=(
                    "reference objects are shared between roles; several plantable polygons cross fold "
                    "boundaries and some non-plantable polygons span the whole site, so this protocol "
                    "cannot claim unseen-object generalisation"
                ),
            ),
        ),
    )
    write_json(out / "dukungan_kelas_per_peran.json", dict(support=support, positions=result["positions"],
                                                          blockers=result["blockers"]))
    write_json(out / "normalisasi_train_only.json", norms)
    write_json(out / "augmentasi_rotasi90.json", dict(
        fixture=fixture, arm=PREREG["augmentation_arm"],
        applies_to="C4 arm only, 3 folds x 3 seeds = 9 runs", part_of_grid=True,
        grid_runs=[r["run_id"] for r in runs if r.get("augmentation") == "rot90"],
        arm_selection=PREREG["arm_selection"],
    ))
    write_json(out / "pembanding_rf.json", dict(
        design=RF_DESIGN, sklearn_available=bool(__import__("importlib").util.find_spec("sklearn")),
        execution="one bounded fit per fold by the launcher; evaluation writes evaluation.json per fold",
    ))
    write_json(
        out / "grid_27_run.json",
        dict(
            projected_runs=len(runs),
            status="proposed_not_launched",
            composition="3 folds x 3 seeds x 2 channel sets (C4, C5) = 18 core; + 3 folds x 3 seeds C4 rot90 = 9",
            runs=runs,
            arm_selection=PREREG["arm_selection"],
            cost_note="epochs capped at 60 with patience 12; max 4096 train patches per epoch",
        ),
    )
    write_json(
        out / "prasregistrasi_lengkap.json",
        dict(
            prereg=PREREG,
            derived=dict(
                negative_weight={f["fold"]: f["negative_weight"] for f in support["folds"]},
                plan_digests=result["plan_digests"],
                normalization_pixels={n["fold"]: n["pixels"] for n in norms["folds"]},
                run_count=len(runs),
                run_ids=[r["run_id"] for r in runs],
            ),
            frozen_before_execution=True,
            source_hash=(result.get("source_hash") or {}).get("aggregate_sha256"),
        ),
    )
    write_json(
        out / "posisi_patch.json",
        dict(
            note="typed positions: tile,row,col,fold,role,plan_digest; derived from each fold's plan, never split.npy",
            folds={f: {ROLE_NAMES[r]: v for r, v in d.items()} for f, d in result["_positions"].items()},
        ),
    )
    write_json(
        out / "konteks_eksekusi.json",
        dict(
            plans=plans,
            plan_digests=result["plan_digests"],
            positions={str(f): {str(r): v for r, v in d.items()} for f, d in result["_positions"].items()},
            normalization=norms,
            support=support,
            manifest=manifest,
            grid=grid,
            tile_dir=str(tile_dir) if tile_dir else None,
            source_hash=result.get("source_hash"),
            readiness=readiness,
        ),
    )
    write_json(
        out / "sidik_jari_sumber.json",
        result.get("source_hash") or dict(
            computed=False,
            reason="full SHA-256 pass not requested for this preflight; run the launcher to record it",
        ),
    )
    write_json(out / "kesiapan.json", readiness)
    write_json(
        out / "sidik_jari_baseline.json",
        dict(baseline_dir=str(baseline_dir) if baseline_dir else None, before=fingerprint_before, after=result["fingerprints"]["after"],
             unchanged=result["fingerprints"]["unchanged"]),
    )
    ready = readiness["launch_status"] == "ready_authorized_local"
    lines = [
        "# Kesiapan eksperimen revisi lokal (preflight pipeline tertutup, pelatihan dijalankan peluncur)",
        "",
        f"Status: protokol **draf beku**, {len(runs)} run terdaftar (18 inti + 9 rot90); preflight ini tidak melatih.",
        "",
        (
            "Peluncuran: **ready_authorized_local** — evaluasi (freeze ambang di validasi dalam + satu kali skor uji luar), "
            "provenance peran/lipatan, dan pembanding RandomForest sudah tersambung; pelatihan hanya lewat "
            "`--run-training --authorize-local` dan dicatat di `jejak_peluncuran.json`."
        ) if ready else (
            "Peluncuran: **blocked_pipeline_incomplete** — pipeline evaluasi/provenance belum tertutup; "
            "pelatihan ditolak sebelum preflight/CUDA."
        ),
        "",
        "## Yang benar-benar selesai",
        f"- Lipatan: 3 zona easting dengan cut {result['cuts_x'][0]:.1f} / {result['cuts_x'][1]:.1f}.",
        f"- Guard terukur per sisi: {min(g['min_clearance_m'] for g in result['guards']):.2f} m (wajib >= 80 m).",
        f"- Patch layak per peran: {result['positions']}.",
        f"- Normalisasi train-only per lipatan: piksel {[n['pixels'] for n in norms['folds']]}.",
        "- Rotasi 90 derajat: aspect diputar sebagai vektor; E* invarian azimut (caveat tercatat).",
        f"- Sidik jari artefak baseline tidak berubah: {result['fingerprints']['unchanged']}.",
        "",
        "## Dukungan kelas per peran (piksel berlabel, bukan hektar)",
        "",
        "| lipatan | peran | negatif | positif | frac positif | bobot negatif (n_pos/n_neg) |",
        "|---|---|---|---|---|---|",
    ]
    for f in range(3):
        w = support["folds"][f]["negative_weight"]
        w_txt = "—" if w is None else f"{w:.4f}"
        for role in ("train", "val", "test"):
            neg, pos = support["folds"][f]["hist"][role]
            frac = pos / max(neg + pos, 1)
            lines.append(f"| {f} | {role} | {neg:,} | {pos:,} | {frac:.3f} | {w_txt if role == 'train' else '—'} |")
    lines += [
        "",
        "## Yang belum",
    ]
    for item in readiness["items"]:
        if item["state"] == "completed":
            continue
        reason = item["evidence"].get("reason") if isinstance(item["evidence"], dict) else None
        lines.append(f"- `{item['id']}`: {item['state']} — {item['description']}"
                     + (f" (alasan: {reason})" if reason else ""))
    lines += [
        "",
        "## Batas klaim",
        "- Objek referensi dipakai bersama antar peran; beberapa poligon referensi melintasi batas lipatan sehingga generalisasi objek tak terlihat tidak dapat diklaim.",
        "- Hasil lipatan ini hanya berlaku untuk situs yang dianalisis dan tidak boleh digeneralisasi ke situs lain.",
        "- Angka Dice/loss belum ada karena belum ada pelatihan; jangan mengutip angka apa pun dari folder ini sebagai hasil.",
    ]
    if readiness["blocks_launch"]:
        lines += ["", "## Penghalang"] + [f"- {r}" for r in (readiness["block_reasons"] or ["lihat kesiapan.json"])]
    (out / "RINGKASAN.md").write_text("\n".join(lines) + "\n")
