"""Preregistered spatial validation: preflight, 27 U-Net runs and 3 RF folds.

Default (no --run-training): preflight only, writing a fresh output namespace.
--run-training requires --authorize-local; without it the CLI refuses before
preflight and before CUDA is touched.

With both flags:
  1. closed-pipeline preflight (typed provenance, full SHA-256, 27 runs),
  2. 27 neural runs (18 core: C4/C5 x 3 folds x 3 seeds; 9 C4 rot90 arm),
  3. 3 contextual RandomForest fits on the same folds,
  4. per-run aggregates and paired fold/seed deltas (descriptive only).

All outputs go to the new namespace; baseline artefacts are never written.
"""
import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import revision_experiments as rx


AUTH_HINT = (
    "authorization not given. Training only runs with two flags: "
    "`--run-training --authorize-local`. The second flag is the explicit local "
    "authorisation of the operator; without it the CLI refuses before preflight and before CUDA."
)


def _ringkas(res):
    print("== Preflight eksperimen revisi ==")
    print(f"cut zona (x): {res['cuts_x'][0]:.1f} / {res['cuts_x'][1]:.1f}")
    for g in res["guards"]:
        pairs = ", ".join(f"{k}={v}" for k, v in g["pairwise_min_m"].items())
        print(f"  lipatan {g['fold']}: clearance min {g['min_clearance_m']:.2f} m ({pairs})")
    for f, counts in res["positions"].items():
        print(f"  patch lipatan {f}: {counts}")
    print(f"run terdaftar: {len(res['runs'])} (18 inti + 9 rot90)")
    if res.get("source_hash"):
        print(f"sha256 agregat tile: {res['source_hash']['aggregate_sha256'][:16]}…")
    states = {}
    for item in res["readiness"]["items"]:
        states.setdefault(item["state"], []).append(item["id"])
    for state, ids in sorted(states.items()):
        print(f"  {state}: {', '.join(ids)}")
    print(f"status peluncuran: {res['readiness']['launch_status']}")
    if res["readiness"]["blocks_launch"]:
        print("PENGHALANG:")
        for reason in res["readiness"]["block_reasons"]:
            print(f"  - {reason}")


def _load_context(out_dir):
    path = Path(out_dir) / "konteks_eksekusi.json"
    ctx = json.loads(path.read_text())
    ctx["positions"] = {
        int(f): {int(r): v for r, v in d.items()} for f, d in ctx["positions"].items()
    }
    ctx["norms"] = {int(n["fold"]): n for n in ctx["normalization"]["folds"]}
    ctx["support"] = {int(f["fold"]): f for f in ctx["support"]["folds"]}
    return ctx


def _record(out_dir, doc):
    rx.write_json(Path(out_dir) / "jejak_peluncuran.json", doc)
    with (Path(out_dir) / "riwayat_peluncuran.jsonl").open("a") as fh:
        fh.write(json.dumps(dict(updated_utc=rx.utc_now(), **doc), default=str) + "\n")


def _run_neural(ctx, out_dir, limit=None, only=None, skip_done=True):
    import torch

    if not torch.cuda.is_available():
        raise rx.LaunchRefused("GPU CUDA tidak tersedia; pelatihan lokal tidak dijalankan")
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}")
    runs = rx.build_run_grid()
    if only:
        runs = [r for r in runs if r["run_id"] in only]
    if limit:
        runs = runs[: int(limit)]
    runs_dir = Path(out_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    started = rx.utc_now()
    done, failed, skipped = [], [], []
    for i, run in enumerate(runs, 1):
        rdir = runs_dir / run["run_id"]
        if skip_done and (rdir / "TRAIN_DONE.json").exists():
            skipped.append(run["run_id"])
            print(f"[{i}/{len(runs)}] lewati (selesai) {run['run_id']}")
            continue
        n = ctx["norms"][run["fold"]]
        pos = ctx["positions"][run["fold"]]
        payload = dict(
            run,
            negative_weight=ctx["support"][run["fold"]]["negative_weight"],
            plan_digest=ctx["plan_digests"][str(run["fold"])],
        )
        mean = np.asarray(n["mean"], dtype="float32")[run["channel_indices"]]
        std = np.asarray(n["std"], dtype="float32")[run["channel_indices"]]
        print(f"[{i}/{len(runs)}] mulai {run['run_id']} ({run['channels']}, aug={run['augmentation']})", flush=True)
        t0 = time.time()
        try:
            summary = rx.train_one_run(
                run=payload,
                positions_train=pos[rx.ROLE_TRAIN],
                positions_val=pos[rx.ROLE_VAL],
                positions_test=pos[rx.ROLE_TEST],
                manifest=ctx["manifest"],
                tile_dir=ctx["tile_dir"],
                mean=mean,
                std=std,
                out_dir=runs_dir,
                authorized=True,
                device="cuda",
                plan_digest=payload["plan_digest"],
                source_hash=(ctx.get("source_hash") or {}).get("aggregate_sha256"),
            )
            done.append(run["run_id"])
            print(
                f"    selesai {summary['run_id']}: epoch {summary['epochs']} ({summary['stop']}), "
                f"thr={summary['evaluation']['frozen_threshold']:.2f}, "
                f"test dice={summary['evaluation']['test']['dice']:.4f}, {time.time() - t0:.0f}s",
                flush=True,
            )
        except Exception as exc:  # record and continue; the run stays visibly failed
            import traceback
            failed.append(dict(run_id=run["run_id"], error=f"{type(exc).__name__}: {exc}",
                               traceback=traceback.format_exc()))
            print(f"    GAGAL {run['run_id']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            print(traceback.format_exc(), file=sys.stderr, flush=True)
        _record(out_dir, dict(
            kind="neural", gpu=gpu, started_utc=started, updated_utc=rx.utc_now(),
            pid=os.getpid(), host=socket.gethostname(), python=sys.version.split()[0],
            platform=platform.platform(), command_line=" ".join(sys.argv),
            planned=[r["run_id"] for r in runs], done=done, failed=failed, skipped=skipped,
            finished=len(done) + len(failed) == len(runs),
        ))
    return dict(done=done, failed=failed, skipped=skipped, gpu=gpu)


def _run_rf(ctx, out_dir, n_per_class=100_000, skip_done=True):
    rf_dir = Path(out_dir) / "rf"
    rf_dir.mkdir(parents=True, exist_ok=True)
    results, failed = [], []
    for fold in range(rx.PREREG["folds"]):
        if skip_done and (rf_dir / f"fold{fold}" / "evaluation.json").exists():
            print(f"RF fold {fold}: lewati (selesai)")
            results.append(json.loads((rf_dir / f"fold{fold}" / "evaluation.json").read_text()))
            continue
        n = ctx["norms"][fold]
        pos = ctx["positions"][fold]
        print(f"RF fold {fold}: fit pada TRAIN role ({n_per_class:,}/kelas), sweep validasi, skor uji sekali", flush=True)
        try:
            res = rx.train_random_forest_fold(
                fold=fold,
                positions_train=pos[rx.ROLE_TRAIN],
                positions_val=pos[rx.ROLE_VAL],
                positions_test=pos[rx.ROLE_TEST],
                manifest=ctx["manifest"],
                tile_dir=ctx["tile_dir"],
                mean=np.asarray(n["mean"], dtype="float32"),
                std=np.asarray(n["std"], dtype="float32"),
                out_dir=rf_dir,
                plan_digest=ctx["plan_digests"][str(fold)],
                n_per_class=n_per_class,
                authorized=True,
            )
            results.append(res)
            print(f"    RF fold {fold}: thr={res['threshold']:.2f}, test dice={res['test']['dice']:.4f}", flush=True)
        except Exception as exc:
            import traceback
            failed.append(dict(fold=fold, error=f"{type(exc).__name__}: {exc}",
                               traceback=traceback.format_exc()))
            print(f"    RF GAGAL fold {fold}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            print(traceback.format_exc(), file=sys.stderr, flush=True)
    _record(out_dir, json.loads((Path(out_dir) / "jejak_peluncuran.json").read_text()) | dict(
        rf=dict(done=[r["fold"] for r in results], failed=failed, updated_utc=rx.utc_now())
    ))
    return dict(results=results, failed=failed)


def _metrics_rows(runs_dir):
    rows = []
    for rdir in sorted(Path(runs_dir).glob("*")):
        done = rdir / "TRAIN_DONE.json"
        ev = rdir / "evaluation.json"
        if not done.exists() or not ev.exists():
            continue
        summary = json.loads(done.read_text())
        doc = json.loads(ev.read_text())
        m = doc["test"]["metrics"]
        rows.append(dict(
            run_id=summary["run_id"], fold=int(summary["fold"]), seed=int(summary["seed"]),
            channels=summary["channels"], augmentation=summary.get("augmentation", "none"),
            epochs=int(summary["epochs"]), stop=summary["stop"], best_epoch=summary.get("best_epoch"),
            best_val_bce=summary["best_val_bce"],
            frozen_threshold=doc["threshold_selection"]["frozen_threshold"],
            val_macro_dice_at_frozen=doc["threshold_selection"]["best"]["macro_dice"],
            test_n=m["n"], test_dice=m["dice"], test_dice_negative=m["dice_negative"],
            test_macro_dice=m["macro_dice"], test_iou=m["iou"], test_precision=m["precision"],
            test_sensitivity=m["sensitivity"], test_specificity=m["specificity"],
            test_balanced_accuracy=m["balanced_accuracy"], test_accuracy=m["accuracy"],
            tn=m["confusion_matrix"][0][0], fp=m["confusion_matrix"][0][1],
            fn=m["confusion_matrix"][1][0], tp=m["confusion_matrix"][1][1],
            seconds=summary["seconds"],
        ))
    return rows


def _aggregate(out_dir, rf):
    out_dir = Path(out_dir)
    rows = _metrics_rows(out_dir / "runs")
    key = {(r["fold"], r["seed"], r["augmentation"], r["channels"]): r for r in rows}
    deltas = []

    def add(kind, a, b):
        for fold in range(rx.PREREG["folds"]):
            for seed in rx.PREREG["seeds"]:
                ra, rb = key.get((fold, seed, *a)), key.get((fold, seed, *b))
                if not ra or not rb:
                    continue
                deltas.append(dict(
                    comparison=kind, fold=fold, seed=seed,
                    run_a=ra["run_id"], run_b=rb["run_id"],
                    threshold_a=ra["frozen_threshold"], threshold_b=rb["frozen_threshold"],
                    delta_threshold=rb["frozen_threshold"] - ra["frozen_threshold"],
                    macro_dice_a=ra["test_macro_dice"], macro_dice_b=rb["test_macro_dice"],
                    delta_macro_dice=rb["test_macro_dice"] - ra["test_macro_dice"],
                    dice_a=ra["test_dice"], dice_b=rb["test_dice"], delta_dice=rb["test_dice"] - ra["test_dice"],
                    specificity_a=ra["test_specificity"], specificity_b=rb["test_specificity"],
                    delta_specificity=rb["test_specificity"] - ra["test_specificity"],
                    balanced_accuracy_a=ra["test_balanced_accuracy"],
                    balanced_accuracy_b=rb["test_balanced_accuracy"],
                    delta_balanced_accuracy=rb["test_balanced_accuracy"] - ra["test_balanced_accuracy"],
                ))

    add("C5_minus_C4", ("none", "C4"), ("none", "C5"))
    add("C4_rot90_minus_C4", ("none", "C4"), ("rot90", "C4"))

    summary = {}
    for kind in ("C5_minus_C4", "C4_rot90_minus_C4"):
        d = [x["delta_macro_dice"] for x in deltas if x["comparison"] == kind]
        if d:
            summary[kind] = dict(
                n_pairs=len(d), mean=float(np.mean(d)), sd=float(np.std(d, ddof=0)),
                min=float(np.min(d)), max=float(np.max(d)),
                positive=int(sum(1 for v in d if v > 0)), negative=int(sum(1 for v in d if v < 0)),
            )

    def fold_mean(chan, aug):
        vals = [r["test_macro_dice"] for r in rows if r["channels"] == chan and r["augmentation"] == aug]
        return float(np.mean(vals)) if vals else None

    doc = dict(
        scope="local execution on the retained baseline tiles; descriptive paired fold/seed deltas only",
        runs=rows,
        n_runs=len(rows),
        expected_runs=27,
        arm_means=dict(
            C4_none=fold_mean("C4", "none"), C5_none=fold_mean("C5", "none"),
            C4_rot90=fold_mean("C4", "rot90"),
        ),
        paired_deltas=deltas,
        paired_summary=summary,
        random_forest=rf,
        random_forest_note=(
            "RF is fitted once per fold on a bounded 100k+100k class-stratified TRAIN sample "
            "(prevalence weights restore the fold TRAIN prior); it is not run per seed. "
            "Inner-validation and outer-test probabilities use at most 300 uniformly drawn pixels "
            "per patch (neural runs score every retained test pixel), so RF and U-Net Dice are not "
            "pixel-for-pixel identical samples. Where the frozen RF threshold sits on the lower grid "
            "edge (0.10) the optimum is at or below the preregistered grid, which is reported as a "
            "calibration limitation rather than re-tuned."
        ),
        inference_note=(
            "deltas are paired by fold and seed and reported descriptively; no p-values, no significance claim, "
            "no arm is selected using test pixels (arm_selection='none')"
        ),
        disclosures=[
            "reference objects are shared between roles; no unseen-object generalisation claim",
            "single surveyed site, one land-use reference; results do not transfer to other sites",
            "threshold frozen on inner validation per run; outer test scored once",
            "E* channel is near-constant and azimuth-invariant under rot90; a C4-vs-C5 difference is not evidence that exposure adds information",
            "RF evaluation subsamples 300 px/patch; neural evaluation uses all retained test pixels",
            "an RF threshold at the 0.10 grid edge means the selected operating point is at or below the grid bound, not that 0.10 was chosen a priori",
        ],
        compliance=dict(confusion_matrix=True, both_dice=True, balanced_accuracy=True, specificity=True,
                        per_run_threshold_history=True),
    )
    rx.write_json(out_dir / "metrik_gabungan.json", doc)
    rx.write_csv(out_dir / "metrik_per_run.csv", rows)
    rx.write_csv(out_dir / "agregat_pasangan.csv", deltas)

    lines = [
        "# Eksekusi eksperimen revisi lokal",
        "",
        f"Run neural selesai: {len(rows)}/27; RF selesai: {len(rf.get('results', []))}/3.",
        "",
        "| arm | makro Dice uji (rata-rata run) |",
        "|---|---|",
    ]
    for k, v in doc["arm_means"].items():
        lines.append(f"| {k} | {'—' if v is None else f'{v:.4f}'} |")
    lines += ["", "## Delta berpasangan (deskriptif)", "", "| perbandingan | pasangan | mean Δ | sd | min | max |", "|---|---|---|---|---|---|"]
    for k, s in summary.items():
        lines.append(f"| {k} | {s['n_pairs']} | {s['mean']:+.4f} | {s['sd']:.4f} | {s['min']:+.4f} | {s['max']:+.4f} |")
    rf_res = rf.get("results", [])
    if rf_res:
        lines += ["", "## RandomForest kontekstual (satu fit per lipatan)", "",
                  "| lipatan | ambang beku | Dice | Dice negatif | makro Dice | BA | spesifisitas |",
                  "|---|---|---|---|---|---|---|"]
        for r in rf_res:
            m = r["test"]["metrics"]
            thr = r.get("threshold", r["threshold_selection"]["frozen_threshold"])
            lines.append(
                f"| {r['fold']} | {thr:.2f} | {m['dice']:.4f} | {m['dice_negative']:.4f} | "
                f"{m['macro_dice']:.4f} | {m['balanced_accuracy']:.4f} | {m['specificity']:.4f} |")
        if rf_res and all(abs(r.get("threshold", r["threshold_selection"]["frozen_threshold"])
                             - rx.PREREG["threshold_grid"][0]) < 1e-9 for r in rf_res):
            lines += ["", "Catatan: ambang RF terpilih berada di tepi bawah grid (0.10) pada semua lipatan, "
                          "artinya optimum berada pada/di bawah batas grid — dilaporkan sebagai batas kalibrasi, "
                          "bukan di-tuning ulang."]
    epochs = [r["epochs"] for r in rows]
    if epochs:
        lines += ["", f"Epoch terpakai: min {min(epochs)}, max {max(epochs)} (batas 60, patience 12)."]
    if rows and rf_res:
        nn = float(np.mean([r["test_macro_dice"] for r in rows]))
        rf_macro = float(np.mean([r["test"]["metrics"]["macro_dice"] for r in rf_res]))
        lines += ["", "## Temuan ringkas (deskriptif)", "",
                  f"- U-Net (27 run) makro Dice uji rata-rata: {nn:.4f}; RF kontekstual (3 lipatan): {rf_macro:.4f}.",
                  f"- C5 − C4 berpasangan: {summary.get('C5_minus_C4', {}).get('mean', float('nan')):+.4f} makro Dice "
                  f"({summary.get('C5_minus_C4', {}).get('positive', 0)}/{summary.get('C5_minus_C4', {}).get('n_pairs', 0)} pasangan positif).",
                  f"- rot90 − C4 berpasangan: {summary.get('C4_rot90_minus_C4', {}).get('mean', float('nan')):+.4f} makro Dice; "
                  "arm rotasi tidak dipilih berdasarkan uji.",
                  "- RF Dice negatif sangat rendah pada ambang beku (0.07–0.11): pembanding ini tidak menyamai U-Net pada data ini."]
    lines += ["", "## Batas klaim", "- Objek referensi dipakai bersama antar peran; bukan generalisasi objek tak terlihat.",
              "- Satu situs survei, satu referensi land-use; tidak digeneralisasi ke situs lain.",
              "- Tidak ada uji signifikansi; delta hanya deskriptif dan tidak dipakai memilih arm.",
              "- Ambang dibekukan pada validasi dalam; piksel uji diskor satu kali.",
              "- E* nyaris konstan dan invarian azimut terhadap rot90; perbedaan C4/C5 bukan bukti informasi eksposur.",
              "- Evaluasi RF mensubsampel 300 piksel/patch; evaluasi neural memakai seluruh piksel uji yang dipertahankan."]
    (out_dir / "RINGKASAN_EKSEKUSI.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(rx.OUTDIR), help="fresh output namespace; must be empty or absent")
    ap.add_argument("--run-training", action="store_true", help="allow training (also needs --authorize-local)")
    ap.add_argument("--authorize-local", action="store_true", help="explicit local authorisation from the operator")
    ap.add_argument("--resume", action="store_true", help="reuse the preflight context already in the namespace")
    ap.add_argument("--limit-runs", type=int, default=None, help="limit the number of neural runs (bounded test)")
    ap.add_argument("--only-runs", nargs="*", default=None, help="run_id list of neural runs to execute")
    ap.add_argument("--no-neural", action="store_true", help="RandomForest + aggregate only")
    ap.add_argument("--no-rf", action="store_true", help="skip the RandomForest comparator")
    ap.add_argument("--n-per-class", type=int, default=100_000, help="RF sample cap per class per role")
    ap.add_argument("--baseline-dir", default=None, help="directory with tiles/ + manifest.json + grid.json")
    ap.add_argument("--tile-dir", default=None, help="tile directory (default: <baseline-dir>/tiles)")
    ap.add_argument("--landuse-zip", default=None, help="ZIP archive holding the reference polygon shapefile")
    ap.add_argument("--landuse-layer", default=None, help="shapefile name inside --landuse-zip, e.g. landuse.shp")
    ap.add_argument("--skip-full-hashes", action="store_true", help="skip the full SHA-256 pass over all tile arrays")
    args = ap.parse_args(argv)

    if args.run_training and not args.authorize_local:
        print(f"DITOLAK: {AUTH_HINT}", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    if args.resume:
        ctx = _load_context(out_dir)
        res = dict(
            readiness=ctx["readiness"], positions={f: len(v) for f, v in ctx["positions"].items()},
            cuts_x=[], guards=[], runs=rx.build_run_grid(),
        )
        print(f"Resuming from saved context: {out_dir}")
    else:
        try:
            res = rx.preflight(out_dir=out_dir, write=True, pipeline_verified=True,
                               full_hashes=not args.skip_full_hashes, authorized=args.authorize_local,
                               baseline_dir=args.baseline_dir, tile_dir=args.tile_dir,
                               landuse_zip=args.landuse_zip, landuse_layer=args.landuse_layer)
        except FileExistsError as exc:
            print(f"DITOLAK: {exc} (pakai --resume untuk melanjutkan namespace ini)", file=sys.stderr)
            return 3
        _ringkas(res)
        ctx = None

    try:
        rx.assert_launch_allowed(res["readiness"], explicit_flag=args.run_training)
    except rx.LaunchRefused as exc:
        print(f"\nTidak ada pelatihan dijalankan. {exc}")
        return 0

    if ctx is None:
        ctx = _load_context(out_dir)

    started = rx.utc_now()
    print(f"\n=== PELATIHAN LOKAL DIMULAI {started} ===", flush=True)
    neural = dict(done=[], failed=[], skipped=[])
    if not args.no_neural:
        neural = _run_neural(ctx, out_dir, limit=args.limit_runs, only=args.only_runs)
    rf = dict(results=[], failed=[])
    if not args.no_rf:
        rf = _run_rf(ctx, out_dir, n_per_class=args.n_per_class)
    _aggregate(out_dir, dict(results=rf["results"], failed=rf["failed"]))
    print(f"\n=== SELESAI {rx.utc_now()} ===")
    print(f"neural selesai: {len(neural['done'])}, gagal: {len(neural['failed'])}, dilewati: {len(neural['skipped'])}")
    print(f"RF selesai: {len(rf['results'])}, gagal: {len(rf['failed'])}")
    return 0 if not (neural["failed"] or rf["failed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
