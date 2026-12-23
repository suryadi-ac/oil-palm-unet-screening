"""Synthetic end-to-end smoke test of the classic pipeline.

Runs in a throw-away workspace: a synthetic LAS cloud -> DTM/terrain features ->
rule-imitation split -> two tiny U-Net seeds -> calibration/evaluation ->
candidate diagnostics -> report -> deliverable ZIP.  It is a code-path check,
never a scientific result: every array is synthetic.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_las(path):
    import laspy

    n = 256
    rr, cc = np.indices((n, n))
    x = cc.ravel() + 0.5
    y = rr.ravel() + 0.5
    z = 10 + 6 * np.sin(x / 8) + 4 * np.sin(y / 11) + 0.04 * y
    h = laspy.LasHeader(point_format=3, version="1.4")
    h.scales = [0.001, 0.001, 0.001]
    las = laspy.LasData(h)
    las.x = x
    las.y = y
    las.z = z
    las.classification = np.full(len(x), 2, dtype="u1")
    las.return_number = np.ones(len(x), dtype="u1")
    las.number_of_returns = np.ones(len(x), dtype="u1")
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(path)


def _env():
    import os

    return {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}


class PipelineSmokeTest(unittest.TestCase):
    def test_synthetic_las_to_deliverable_zip(self):
        from src.common import coords, load_json

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _synthetic_las(ws / "input/SYNTHETIC_TEST_ONLY.las")
            cfg = load_json(ROOT / "configs/default.example.json")
            cfg.update(
                run_name="SYNTHETIC_SMOKE_ONLY",
                input_file="input/SYNTHETIC_TEST_ONLY.las",
                resolution=1.0,
                smoothing_sigma_pixels=0.5,
                horizon_distances=[1, 2],
                guard_each_side_units=12.0,
                patch_size=32,
                stride=16,
                base_filters=4,
                batch_size=4,
                inference_batch_size=16,
                epochs=2,
                patience=2,
                seeds=[11, 22],
                cpu_threads=2,
                require_cuda=False,
                allow_cpu_for_test=True,
                minimum_labeled_pixels_per_split=64,
            )
            conf = ws / "config.json"
            conf.write_text(json.dumps(cfg, indent=2))
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_pipeline.py"), "all",
                 "--config", "config.json", "--workspace", str(ws)],
                cwd=ROOT, check=True, capture_output=True, text=True,
                env=_env(),
            )
            out = ws / "outputs/SYNTHETIC_SMOKE_ONLY"
            d = np.load(out / "dataset.npz")
            meta = load_json(out / "split_protocol.json")
            e = load_json(out / "evaluation.json")
            self.assertGreater(e["ensemble_calibrated"]["test"]["n"], 0)
            self.assertEqual(e["baselines"]["rule"]["test"]["dice"], 1)
            for sid, rect in enumerate(meta["rectangles_rc_exclusive"], 1):
                for r, c in coords(rect, cfg["patch_size"], cfg["stride"]):
                    self.assertTrue(np.all(d["split"][r:r + 32, c:c + 32] == sid))
            cal = e["ensemble_calibration"]
            self.assertLessEqual(cal["validation_nll_after"], cal["validation_nll_before"] + 1e-8)
            import pandas as pd

            cand = pd.read_csv(out / "candidates_all.csv")
            self.assertTrue(
                (cand.passes_all == (cand.passes_edge & cand.passes_access & cand.passes_ground)).all()
            )
            review = pd.read_csv(out / "review_candidates_BLANK.csv")
            self.assertTrue(review.reviewer.isna().all())
            self.assertTrue((ws / "deliverables/RESULT_SYNTHETIC_SMOKE_ONLY.zip").is_file())
            # The immutable-run gate refuses a changed config on an existing run_name.
            bad = ws / "bad.json"
            bad.write_text(json.dumps(cfg | {"learning_rate": 0.002}))
            r = subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_pipeline.py"), "train",
                 "--config", "bad.json", "--workspace", str(ws)],
                cwd=ROOT, capture_output=True, text=True,
                env=_env(),
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("run_name BARU", r.stderr)


if __name__ == "__main__":
    unittest.main()
