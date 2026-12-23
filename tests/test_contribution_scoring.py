"""Tests for scripts/contribution_scoring.py (paired no-map candidate contribution).

The synthetic fixtures are tiny and generic: no private paths, block names,
coordinates or map data.  Scientific behaviours covered:
- arm confusion metrics and contribution decomposition,
- exact reference join (smallest-area priority, conflicts, unknown group),
- role lookup with guard band and patch-level protocol availability,
- strict checkpoint metadata checks (fold / plan digest / patch / train-only
  normalisation / frozen threshold / declared arm),
- CLI scoring with one fixed common mask across runs and unknown candidates
  excluded from the denominator.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "contribution_scoring.py"

from scripts import contribution_scoring as cs  # noqa: E402


# --------------------------------------------------------------------- unit tests
def test_arm_metrics_and_contribution_math():
    # reference: 1 = plantable. cm = [tn, fp, fn, tp].
    cm_rule = np.array([1, 1, 1, 1], dtype=np.int64)
    cm_model = np.array([2, 0, 0, 2], dtype=np.int64)
    cm_both = np.array([2, 0, 1, 1], dtype=np.int64)

    r = cs.arm_metrics("rule_only", cm_rule)
    assert r["n_scored"] == 4
    assert r["accepted"] == 2 and r["rejected"] == 2
    assert r["plantable_passed"] == 1 and r["nonplantable_passed"] == 1
    assert abs(r["dice"] - 2 * 1 / (2 * 1 + 1 + 1)) < 1e-12
    assert abs(r["dice_negative"] - 2 * 1 / (2 * 1 + 1 + 1)) < 1e-12
    assert abs(r["balanced_accuracy_pct"] - 50.0) < 1e-9

    m = cs.arm_metrics("model_only", cm_model)
    assert m["dice"] == 1.0 and m["dice_negative"] == 1.0

    c = cs.contribution_from_arms(cm_rule, cm_model, cm_both)
    assert c["n_scored"] == 4
    assert c["n_nonplantable_reference"] == 2
    assert c["n_plantable_reference"] == 2
    assert c["rule_pass_n"] == 2
    assert c["rule_pass_nonplantable"] == 1
    assert c["model_extra_blocked_nonplantable"] == 1
    assert c["model_extra_blocked_plantable"] == 0
    assert c["nonplantable_blocked_by_rule_and_model"] == 2
    assert c["nonplantable_blocked_by_model_only"] == 1
    assert c["nonplantable_blocked_by_rule_only"] == 0
    assert c["nonplantable_passed_by_rule_and_model"] == 0
    assert c["model_extra_blocked_nonplantable_pct_of_rule_pass_nonplantable"] == 100.0


def test_assign_exact_reference_priority_conflict_and_unknown():
    from shapely.geometry import Polygon, box

    bowtie = Polygon([(30, 0), (32, 2), (32, 0), (30, 2)])  # invalid, must be repaired
    assert not bowtie.is_valid
    polys = [
        # large positive polygon
        (box(0, 0, 10, 10), {"grp": "yes", "sub": "A"}),
        # smaller positive polygon wins the subtype label
        (box(2, 2, 4, 4), {"grp": "yes", "sub": "B"}),
        # negative polygon overlapping the large positive one -> conflict
        (box(8, 8, 12, 12), {"grp": "no", "sub": "C"}),
        # polygon with an unknown group -> skipped entirely
        (box(20, 0, 22, 2), {"grp": "other", "sub": "D"}),
        # invalid geometry is repaired, not dropped
        (bowtie, {"grp": "yes", "sub": "E"}),
    ]
    x = np.array([1.0, 3.0, 9.0, 21.0], dtype=float)
    y = np.array([1.0, 3.0, 9.0, 1.0], dtype=float)
    ref, sub, grp, meta = cs.assign_exact_reference(
        polys, x, y, group_field="grp", positive_value="yes", negative_value="no",
        subtype_field="sub",
    )
    assert ref.tolist() == [1, 1, -1, -1]
    assert sub.tolist() == ["A", "B", "CONFLICT", "NO_POLYGON"]
    assert meta["n_unknown"] == 1       # 21.0: unknown group was skipped
    assert meta["n_conflict"] == 1
    assert meta["n_polygons_used"] == 4
    assert meta["n_polygons_repaired"] == 1
    assert meta["n_polygons_unknown_group_skipped"] == 1


def test_role_at_applies_guard_band_and_segments():
    plan = {
        "segments": [[0.0, 0], [100.0, 2]],
        "guard_m": 10.0,
        "boundaries": [{"x": 100.0}],
    }
    x = np.array([1.0, 50.0, 85.0, 95.0, 105.0, 115.0])
    assert cs.role_at(plan, x).tolist() == [0, 0, 0, -1, -1, 2]


def test_patch_availability_categories():
    manifest = [{"row": 0, "col": 0, "height": 10, "width": 24, "name": "t0"}]
    positions = [[0, 0, 8]]  # tile index, patch row, patch col
    plan = {"segments": [[0.0, 0], [8.0, 2]], "guard_m": 1.0,
            "boundaries": [{"x": 8.0}]}
    # res 1.0, origin (0, 100): col=floor(x), row=floor(100-y)
    x = np.array([12.5, 12.5, 3.5, 20.5, 3.5])
    y = np.array([97.5, 91.5, 97.5, 97.5, 91.5])
    avail, in_test, role = cs.protocol_availability(
        x, y, plan=plan, grid={"transform": [1.0, 0.0, 0.0, 0.0, -1.0, 100.0]},
        manifest=manifest, positions=positions, patch=8, tile=32,
    )
    assert in_test.tolist() == [True, False, False, False, False]
    assert avail.tolist() == [
        "retained_outer_test_patch",
        "test_role_pixel_but_no_full_patch",
        "outside_outer_test_role",
        "test_role_patch_not_retained",
        "no_full_patch",
    ]
    assert role.tolist() == [2, 2, 0, 2, 0]


# ------------------------------------------------------------- metadata / leakage
def _base_run(run_id="r0", fold=0, digest="dig-0", seed=0, thr=0.5, grid=(0.3, 0.5, 0.7)):
    return {
        "run_id": run_id,
        "arm": "C4_none",
        "frozen_threshold": thr,
        "threshold_grid": list(grid),
        "config": {
            "fold": fold, "plan_digest": digest, "patch": 128,
            "channel_indices": [0, 1, 2, 3], "seed": seed, "augmentation": "none",
        },
        "normalization": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
        "evaluation": {
            "threshold_selection": {"frozen_threshold": thr, "grid": list(grid)},
            "test": {"metrics": {
                "n": 20, "confusion_matrix": [[8, 2], [2, 8]],
                "dice": 0.8, "dice_negative": 0.8, "macro_dice": 0.8,
                "specificity": 0.8, "balanced_accuracy": 0.8,
            }},
        },
        "train_done": {"evaluation": {"frozen_threshold": thr}},
    }


def test_validate_run_accepts_consistent_metadata():
    problems, details = cs.validate_run(_base_run(), fold=0, plan_digest="dig-0", patch=128)
    assert problems == []
    assert details["stored_ok"] is True
    assert details["threshold"] == 0.5


def test_validate_run_flags_each_leakage_route():
    run = _base_run(fold=1, digest="other", thr=0.55, grid=(0.3, 0.5, 0.7))
    run["config"]["patch"] = 64
    run["config"]["channel_indices"] = [0, 1]
    run["normalization"] = {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 0.0, 1.0, 1.0]}
    run["arm"] = "C5_none"
    run["evaluation"]["threshold_selection"]["frozen_threshold"] = 0.5
    problems, _ = cs.validate_run(run, fold=0, plan_digest="dig-0", patch=128)
    text = " | ".join(problems)
    assert "fold" in text and "plan_digest" in text and "patch" in text
    assert "channel_indices" in text and "std" in text
    assert "threshold" in text and "grid" in text
    assert "arm" in text
    assert not problems == []


def test_validate_run_flags_inconsistent_stored_artefact():
    run = _base_run()
    run["evaluation"]["test"]["metrics"].update({"n": 21, "dice": 0.5})
    problems, details = cs.validate_run(run, fold=0, plan_digest="dig-0", patch=128)
    text = " | ".join(problems)
    assert "stored" in text
    assert details["stored_ok"] is False


# ------------------------------------------------------------------ CLI end-to-end
CANDIDATE_HEADER = ["id", "x", "y", "rule_selected", "in_outer_test", "reference_target"]
CANDIDATES = [
    [1, 10.0, 10.0, 1, 1, 1],
    [2, 10.0, 20.0, 0, 1, 1],
    [3, 10.0, 30.0, 1, 1, 0],
    [4, 10.0, 40.0, 0, 1, 0],
    [5, 10.0, 50.0, 1, 0, 1],
    [6, 10.0, 60.0, 0, 1, -1],
]
PROBS = {
    # threshold 0.5 run: model is perfect on the four scored candidates
    "r0": {1: 0.9, 2: 0.6, 3: 0.3, 4: 0.2, 5: 0.9, 6: 0.1},
    # threshold 0.7 run: accepts only candidate 1
    "r1": {1: 0.8, 2: 0.65, 3: 0.4, 4: 0.1, 5: 0.5, 6: 0.2},
}


def _write_cli_inputs(tmp: Path):
    with (tmp / "candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CANDIDATE_HEADER)
        w.writerows(CANDIDATES)
    with (tmp / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "candidate_id", "probability"])
        for run_id, d in PROBS.items():
            for cid, p in d.items():
                w.writerow([run_id, cid, p])
    runs = [_base_run("r0", seed=0, thr=0.5, grid=(0.3, 0.5, 0.7)),
            _base_run("r1", seed=1, thr=0.7, grid=(0.5, 0.7, 0.9))]
    (tmp / "runs.json").write_text(json.dumps(runs), encoding="utf-8")


def test_cli_scores_common_mask_and_contribution(tmp_path):
    _write_cli_inputs(tmp_path)
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT),
         "--candidates", str(tmp_path / "candidates.csv"),
         "--predictions", str(tmp_path / "predictions.csv"),
         "--runs", str(tmp_path / "runs.json"),
         "--out", str(out), "--fold", "0", "--plan-digest", "dig-0", "--patch", "128"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    common = summary["common"]
    assert common["n_candidates"] == 6
    assert common["n_common_reference"] == 5          # candidate 6 unknown
    assert common["n_protocol_available"] == 5        # candidate 5 outside outer test
    assert common["n_scored"] == 4
    assert common["n_unknown_excluded"] == 1

    by_id = {r["run_id"]: r for r in summary["runs"]}
    assert set(by_id) == {"r0", "r1"}
    for r in by_id.values():
        assert r["arms"]["rule_only"]["n_scored"] == 4
        assert r["arms"]["model_only"]["n_scored"] == 4
        assert r["arms"]["rule_model"]["n_scored"] == 4

    r0 = by_id["r0"]
    assert r0["threshold"] == 0.5
    assert r0["arms"]["rule_only"]["dice"] == pytest.approx(0.5)
    assert r0["arms"]["model_only"]["dice"] == pytest.approx(1.0)
    assert r0["contribution"]["model_extra_blocked_nonplantable"] == 1
    assert r0["contribution"]["model_extra_blocked_plantable"] == 0
    assert r0["contribution"]["nonplantable_passed_by_rule_and_model"] == 0

    r1 = by_id["r1"]
    assert r1["threshold"] == 0.7
    assert r1["arms"]["model_only"]["tp"] == 1
    assert r1["arms"]["model_only"]["fn"] == 1
    assert r1["contribution"]["model_extra_blocked_nonplantable"] == 1

    assert (out / "arms.csv").exists() and (out / "aggregate.csv").exists()
    agg = summary["by_arm"]
    assert agg["C4_none"]["n_runs"] == 2
    assert agg["C4_none"]["model_extra_blocked_nonplantable_mean"] == pytest.approx(1.0)


def test_cli_refuses_threshold_outside_grid(tmp_path):
    _write_cli_inputs(tmp_path)
    runs = json.loads((tmp_path / "runs.json").read_text(encoding="utf-8"))
    runs[0]["frozen_threshold"] = 0.55
    runs[0]["evaluation"]["threshold_selection"]["frozen_threshold"] = 0.55
    runs[0]["train_done"]["evaluation"]["frozen_threshold"] = 0.55
    (tmp_path / "runs.json").write_text(json.dumps(runs), encoding="utf-8")
    out = tmp_path / "out_bad"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT),
         "--candidates", str(tmp_path / "candidates.csv"),
         "--predictions", str(tmp_path / "predictions.csv"),
         "--runs", str(tmp_path / "runs.json"),
         "--out", str(out), "--fold", "0", "--plan-digest", "dig-0", "--patch", "128"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "grid" in (proc.stderr + proc.stdout)
    assert not out.exists()


def test_cli_geometry_protocol_availability(tmp_path):
    with (tmp_path / "cand_geo.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "x", "y", "rule_selected", "reference_target"])
        w.writerows([
            [1, 12.5, 97.5, 1, 1],   # retained test patch (role test)
            [2, 12.5, 90.5, 1, 1],   # test role but partial patch
            [3, 3.5, 97.5, 0, 1],    # train role, full patch not retained
            [4, 20.5, 97.5, 1, 1],   # test role, full patch not retained
        ])
    with (tmp_path / "pred_geo.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "candidate_id", "probability"])
        for cid, p in [(1, 0.9), (2, 0.1), (3, 0.9), (4, 0.9)]:
            w.writerow(["r0", cid, p])
    geom = {
        "grid": {"transform": [1.0, 0.0, 0.0, 0.0, -1.0, 100.0]},
        "manifest": [{"row": 0, "col": 0, "height": 10, "width": 24, "name": "t0"}],
        "positions": [[0, 0, 8]],
        "plan": {"segments": [[0.0, 0], [8.0, 2]], "guard_m": 1.0,
                 "boundaries": [{"x": 8.0}]},
    }
    (tmp_path / "geom.json").write_text(json.dumps(geom), encoding="utf-8")
    run = _base_run("r0")
    run["config"]["patch"] = 8
    (tmp_path / "runs_geo.json").write_text(json.dumps([run]), encoding="utf-8")
    out = tmp_path / "out_geo"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT),
         "--candidates", str(tmp_path / "cand_geo.csv"),
         "--predictions", str(tmp_path / "pred_geo.csv"),
         "--runs", str(tmp_path / "runs_geo.json"),
         "--geometry", str(tmp_path / "geom.json"),
         "--out", str(out), "--fold", "0", "--plan-digest", "dig-0",
         "--patch", "8", "--tile", "32"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["common"]["n_scored"] == 1
    assert summary["common"]["n_protocol_available"] == 1
    assert summary["common"]["availability"] == {
        "retained_outer_test_patch": 1,
        "test_role_pixel_but_no_full_patch": 1,
        "outside_outer_test_role": 1,
        "test_role_patch_not_retained": 1,
    }
    assert summary["geometry_protocol"]["role_counts"] == {"test": 3, "train": 1}
    assert summary["runs"][0]["arms"]["model_only"]["tp"] == 1


def test_cli_reference_geojson_join_replaces_column(tmp_path):
    from shapely.geometry import box, mapping

    _write_cli_inputs(tmp_path)
    # reference_target column is removed; the join must reproduce: ids 1,2,5,6 -> 1; 3,4 -> 0
    with (tmp_path / "candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CANDIDATE_HEADER[:5])
        w.writerows([r[:5] for r in CANDIDATES])
    feats = [
        {"type": "Feature", "properties": {"grp": "yes", "sub": "P"},
         "geometry": mapping(box(0, 0, 100, 25))},
        {"type": "Feature", "properties": {"grp": "no", "sub": "N"},
         "geometry": mapping(box(0, 25, 100, 45))},
        {"type": "Feature", "properties": {"grp": "yes", "sub": "P2"},
         "geometry": mapping(box(0, 45, 100, 55))},
    ]
    (tmp_path / "ref.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    out = tmp_path / "out_ref"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT),
         "--candidates", str(tmp_path / "candidates.csv"),
         "--predictions", str(tmp_path / "predictions.csv"),
         "--runs", str(tmp_path / "runs.json"),
         "--reference", str(tmp_path / "ref.geojson"),
         "--group-field", "grp", "--positive-value", "yes", "--negative-value", "no",
         "--subtype-field", "sub",
         "--out", str(out), "--fold", "0", "--plan-digest", "dig-0", "--patch", "128"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["common"]["n_scored"] == 4
    assert summary["common"]["n_common_reference"] == 5
