#!/usr/bin/env python3
"""Paired RF vs U-Net audit on the exact same pixels (no retraining).

Why: the RF evaluation samples 300 random pixels per test patch, whereas the
U-Net is scored on every valid pixel.  The two scores are therefore not
comparable.  This script:

1. replays the RF sample draw exactly (seed=44, 300 pixels per patch, same
   permutation order) and checks the replicated RF metrics against the stored
   evaluation.json;
2. scores every U-Net checkpoint on the same pixel set, using each run's frozen
   threshold (nothing is retuned);
3. computes RF on all valid pixels per fold to separate the subsampling effect
   from the model effect;
4. gives a patch-cluster bootstrap confidence interval for the macro-Dice
   difference (RF minus U-Net).

Reads a spatial-validation experiment namespace (see scripts/spatial_validation.py).
No existing artefact is rewritten: results go to a separate --out directory.
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import torch

import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.revision_experiments import (
    CHANNELS,
    load_checkpoint_model,
    rf_context_features,
)

torch.set_num_threads(8)

PATCH = 128
MAX_PX = 300
BOOT = 500
BOOT_SEED = 20261208


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def cm_of(y, p, thr):
    pred = (p >= thr)
    tp = int(np.count_nonzero(pred & (y == 1)))
    fp = int(np.count_nonzero(pred & (y == 0)))
    fn = int(np.count_nonzero(~pred & (y == 1)))
    tn = int(np.count_nonzero(~pred & (y == 0)))
    return np.array([[tn, fp], [fn, tp]], dtype="int64")


def scores(cm):
    tn, fp, fn, tp = (float(cm[0, 0]), float(cm[0, 1]), float(cm[1, 0]), float(cm[1, 1]))
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    d1 = 2 * tp / (2 * tp + fp + fn) if tp else float("nan")
    d0 = 2 * tn / (2 * tn + fp + fn) if tn else float("nan")
    iou = tp / (tp + fp + fn) if tp else float("nan")
    return dict(n=int(n), tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, specificity=spec,
                dice=d1, dice_negative=d0, macro_dice=(d1 + d0) / 2, iou=iou,
                balanced_accuracy=(rec + spec) / 2, accuracy=(tp + tn) / n if n else float("nan"))


def per_patch_cm(y, p, thr, patch_id):
    """Confusion counts per patch, so a cluster bootstrap is just summing rows."""
    pid = np.asarray(patch_id)
    pred = np.asarray(p) >= thr
    yy = np.asarray(y)
    n = int(pid.max()) + 1
    out = np.zeros((n, 4), dtype="int64")
    np.add.at(out, (pid, np.full(pid.size, 0)), (pred & (yy == 1)).astype("int64"))
    np.add.at(out, (pid, np.full(pid.size, 1)), (pred & (yy == 0)).astype("int64"))
    np.add.at(out, (pid, np.full(pid.size, 2)), (~pred & (yy == 1)).astype("int64"))
    np.add.at(out, (pid, np.full(pid.size, 3)), (~pred & (yy == 0)).astype("int64"))
    return out  # columns: tp, fp, fn, tn


def macro_from_counts(c):
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    d1 = np.where((2 * tp + fp + fn) > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    d0 = np.where((2 * tn + fp + fn) > 0, 2 * tn / np.maximum(2 * tn + fp + fn, 1), np.nan)
    return (d1 + d0) / 2.0


def boot_ci(c_rf, c_un, reps=BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = c_rf.shape[0]
    idx = rng.integers(0, n, size=(reps, n))
    a = macro_from_counts(c_rf[idx].sum(axis=1))
    b = macro_from_counts(c_un[idx].sum(axis=1))
    diffs = a - b
    return dict(mean=float(np.nanmean(diffs)), lo=float(np.nanquantile(diffs, 0.025)),
                hi=float(np.nanquantile(diffs, 0.975)), reps=reps, cluster="patch")


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", required=True, type=Path,
                    help="spatial-validation namespace holding konteks_eksekusi.json, runs/, rf/")
    ap.add_argument("--out", required=True, type=Path, help="directory for audit_paired_rf_unet.{json,csv}")
    args = ap.parse_args(argv)
    EXP = args.experiment.resolve()
    OUT = args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = jload(EXP / "konteks_eksekusi.json")
    manifest = ctx["manifest"]
    tile_dir = Path(ctx["tile_dir"])
    folds_norm = {int(f["fold"]): f for f in ctx["normalization"]["folds"]}
    summary = jload(EXP / "metrik_gabungan.json")
    runs = [r for r in summary["runs"]]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paired_rows, fold_docs = [], []

    folds = [int(x) for x in os.environ.get("AUDIT_FOLDS", "0,1,2").split(",")]
    max_patches = int(os.environ.get("AUDIT_MAX_PATCHES", "0")) or None
    for fold in folds:
        pos = ctx["positions"][str(fold)]
        test_positions = pos["2"] if isinstance(pos, dict) else pos[2]
        if max_patches:
            test_positions = test_positions[:max_patches]
        mean5 = np.asarray(folds_norm[fold]["mean"], dtype="float32")
        std5 = np.asarray(folds_norm[fold]["std"], dtype="float32")

        # models and frozen thresholds for this fold
        fold_runs = []
        for r in runs:
            if int(r["fold"]) != fold:
                continue
            ck_path = EXP / "runs" / r["run_id"] / "best.pt"
            model, ck = load_checkpoint_model(ck_path, device=device)
            ch = list(ck["config"]["channel_indices"])
            m_ck = np.asarray(ck["normalization"]["mean"], dtype="float32")
            s_ck = np.asarray(ck["normalization"]["std"], dtype="float32")
            ev = jload(EXP / "runs" / r["run_id"] / "evaluation.json")
            fold_runs.append(dict(run_id=r["run_id"], model=model, channels=ch,
                                  mean=m_ck, std=s_ck,
                                  thr=float(ev["threshold_selection"]["frozen_threshold"]),
                                  stored=ev["test"]["metrics"]))
            model.eval()

        import joblib
        rf_dir = EXP / "rf" / f"fold{fold}"
        clf = joblib.load(rf_dir / "model.joblib")
        rf_ev = jload(rf_dir / "evaluation.json")
        rf_thr = float(rf_ev["threshold_selection"]["frozen_threshold"])

        # replicate the RF sample draw exactly (seed+2 = 44), and collect positions
        rng = np.random.default_rng(44)
        order = rng.permutation(len(test_positions))
        sample_idx = np.full((len(test_positions), MAX_PX), -1, dtype="int32")
        sample_cnt = np.zeros(len(test_positions), dtype="int32")
        for idx in order:
            p = test_positions[int(idx)]
            path = tile_dir / manifest[int(p["tile"])]["name"]
            y = np.load(path / "y.npy", mmap_mode="r")
            v = np.load(path / "v.npy", mmap_mode="r")
            r0, c0 = int(p["row"]), int(p["col"])
            yy = np.asarray(y[r0:r0 + PATCH, c0:c0 + PATCH])
            vv = np.asarray(v[r0:r0 + PATCH, c0:c0 + PATCH])
            support = vv > 0
            keep = np.flatnonzero(support.reshape(-1) & (yy.reshape(-1) >= 0))
            if keep.size == 0:
                continue
            sel = np.sort(rng.choice(keep, MAX_PX, replace=False)) if keep.size > MAX_PX else keep
            sample_idx[int(idx), :sel.size] = sel
            sample_cnt[int(idx)] = sel.size

        # per-patch pass: one feature load per patch, all models of this fold
        y_s, rf_s, un_s, pid_s = [], [], [], []
        rf_full = np.zeros((2, 2), dtype="int64")
        file_cache = {}
        for idx, p in enumerate(test_positions):
            if sample_cnt[idx] == 0:
                continue
            path = tile_dir / manifest[int(p["tile"])]["name"]
            key = str(path)
            if key not in file_cache:
                file_cache = {key: (np.load(path / "y.npy", mmap_mode="r"),
                                    np.load(path / "v.npy", mmap_mode="r"),
                                    np.load(path / "f.npy", mmap_mode="r"))}
                for k2 in list(file_cache):
                    if k2 != key:
                        file_cache.pop(k2)
            y_mm, v_mm, f_mm = file_cache[key]
            r0, c0 = int(p["row"]), int(p["col"])
            y = np.asarray(y_mm[r0:r0 + PATCH, c0:c0 + PATCH])
            v = np.asarray(v_mm[r0:r0 + PATCH, c0:c0 + PATCH])
            f5 = np.asarray(f_mm[:, r0:r0 + PATCH, c0:c0 + PATCH]).astype("float32")
            valid = (v > 0) & (y >= 0)

            # RF: 20 features, 5-channel fold normalization (as in collection)
            fn5 = (f5 - mean5[:, None, None]) / std5[:, None, None]
            X, _, support = rf_context_features(fn5, v)
            m = support.reshape(-1) & (y.reshape(-1) >= 0)
            prob_rf = np.zeros(y.size, dtype="float32")
            prob_rf[m] = clf.predict_proba(X[m])[:, 1]
            rf_full += cm_of(y.reshape(-1)[m], prob_rf[m], rf_thr)

            sel = sample_idx[idx, :sample_cnt[idx]]
            y_s.append(y.reshape(-1)[sel].astype("int8"))
            rf_s.append(prob_rf[sel])
            pid_s.append(np.full(sel.size, idx, dtype="int32"))

            # U-Net on the SAME pixels
            with torch.no_grad():
                for fr in fold_runs:
                    ch = fr["channels"]
                    x = (f5[ch] - fr["mean"][:, None, None]) / fr["std"][:, None, None]
                    logit = fr["model"](torch.from_numpy(x).unsqueeze(0).to(device))
                    pr = torch.sigmoid(logit)[0, 0].cpu().numpy().reshape(-1)
                    fr.setdefault("prob", []).append(pr[sel].astype("float32"))

        y_s = np.concatenate(y_s)
        rf_s = np.concatenate(rf_s)
        pid_s = np.concatenate(pid_s)
        rf_sampled = scores(cm_of(y_s, rf_s, rf_thr))
        rf_all = scores(rf_full)

        # verify replication against the stored RF evaluation
        stored = rf_ev["test"]["metrics"]
        rep_ok = (int(stored["n"]) == rf_sampled["n"]
                  and abs(float(stored["macro_dice"]) - rf_sampled["macro_dice"]) < 1e-9
                  and abs(float(stored["dice"]) - rf_sampled["dice"]) < 1e-9)

        per_run = []
        c_rf = per_patch_cm(y_s, rf_s, rf_thr, pid_s)
        for fr in fold_runs:
            pr = np.concatenate(fr["prob"])
            sc = scores(cm_of(y_s, pr, fr["thr"]))
            ci = boot_ci(c_rf, per_patch_cm(y_s, pr, fr["thr"], pid_s))
            per_run.append(dict(run_id=fr["run_id"], threshold=fr["thr"], matched=sc,
                                stored_full=dict(n=fr["stored"]["n"], dice=fr["stored"]["dice"],
                                                 dice_negative=fr["stored"]["dice_negative"],
                                                 macro_dice=fr["stored"]["macro_dice"],
                                                 specificity=fr["stored"]["specificity"]),
                                rf_minus_unet=dict(matched_macro_dice_diff=rf_sampled["macro_dice"] - sc["macro_dice"],
                                                   ci95=ci)))
            paired_rows.append(dict(fold=fold, run_id=fr["run_id"], threshold=fr["thr"],
                                    rf_macro_dice=rf_sampled["macro_dice"],
                                    unet_macro_dice_matched=sc["macro_dice"],
                                    unet_macro_dice_full=fr["stored"]["macro_dice"],
                                    unet_macro_dice_delta_sampling=sc["macro_dice"] - fr["stored"]["macro_dice"],
                                    diff=rf_sampled["macro_dice"] - sc["macro_dice"],
                                    ci_lo=ci["lo"], ci_hi=ci["hi"],
                                    rf_specificity=rf_sampled["specificity"],
                                    unet_specificity=sc["specificity"]))
        best = max(fold_runs, key=lambda fr: fr["stored"]["macro_dice"])
        bpr = np.concatenate(best["prob"])
        bci = boot_ci(c_rf, per_patch_cm(y_s, bpr, best["thr"], pid_s))

        fold_docs.append(dict(
            fold=fold, n_test_patches=int(len(test_positions)),
            n_sampled_pixels=int(y_s.size), n_full_pixels=int(rf_all["n"]),
            rf_frozen_threshold=rf_thr, rf_sample_replication_ok=bool(rep_ok),
            rf_sampled=rf_sampled, rf_full_pixels=rf_all,
            unet_matched=per_run,
            best_unet_run=dict(run_id=best["run_id"], threshold=best["thr"],
                               matched=scores(cm_of(y_s, bpr, best["thr"])),
                               rf_minus_best=dict(diff=rf_sampled["macro_dice"] - scores(cm_of(y_s, bpr, best["thr"]))["macro_dice"],
                                                  ci95=bci)),
        ))
        print(f"fold{fold}: RF sampled macro={rf_sampled['macro_dice']:.4f} "
              f"(full-px {rf_all['macro_dice']:.4f}), replikasi={rep_ok}, "
              f"U-Net matched {min(p['matched']['macro_dice'] for p in per_run):.4f}-"
              f"{max(p['matched']['macro_dice'] for p in per_run):.4f}", flush=True)

    # aggregate: mean over runs of matched difference, and full-vs-matched sampling effect
    diffs = [p["diff"] for p in paired_rows]
    sums = [p["unet_macro_dice_delta_sampling"] for p in paired_rows]
    agg = dict(n_pairs=len(paired_rows),
               matched_diff_mean=float(np.mean(diffs)), matched_diff_min=float(np.min(diffs)),
               matched_diff_max=float(np.max(diffs)),
               sampling_delta_mean=float(np.mean(sums)), sampling_delta_min=float(np.min(sums)),
               sampling_delta_max=float(np.max(sums)),
               rf_full_mean_macro=float(np.mean([f["rf_full_pixels"]["macro_dice"] for f in fold_docs])),
               rf_sampled_mean_macro=float(np.mean([f["rf_sampled"]["macro_dice"] for f in fold_docs])),
               unet_matched_mean_macro=float(np.mean([p["unet_macro_dice_matched"] for p in paired_rows])),
               unet_full_mean_macro=float(np.mean([p["unet_macro_dice_full"] for p in paired_rows])))

    doc = dict(
        judul="Score-domain audit of RF vs U-Net on identical pixels",
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        device=device, patch=PATCH, max_px_per_patch=MAX_PX, bootstrap=dict(reps=BOOT, seed=BOOT_SEED, cluster="patch"),
        sumber=dict(experiment_namespace=str(EXP), tile_dir=str(tile_dir),
                    rf_models=[str(EXP / f"rf/fold{k}/model.joblib") for k in (0, 1, 2)]),
        catatan="No threshold was retuned; each run's frozen threshold is used as is.",
        aggregate=agg, folds=fold_docs,
    )
    (OUT / "audit_paired_rf_unet.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    with (OUT / "audit_paired_rf_unet.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired_rows[0]))
        w.writeheader()
        w.writerows(paired_rows)
    print(json.dumps(agg, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
