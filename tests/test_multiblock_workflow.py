"""Synthetic workflow tests for the multi-block baseline and balanced loss port.

These tests never run real training.  They build a small synthetic DTM with
generic block/land-use GeoJSON attributes, run ``scripts/multiblock.py prepare``,
and drive the existing ``scripts/spatial_validation.py`` preflight over the
resulting baseline (including the normalised reference-polygon ZIP).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _env():
    return {
        **os.environ,
        "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }


def _run(args, **kwargs):
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=_env(),
        **kwargs,
    )


def _write_synthetic_inputs(root):
    """Create a synthetic DTM and generic-schema block/land-use GeoJSON files."""
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box, mapping

    root = Path(root)
    width, height = 2048, 128
    res = 2.0
    x0, top = 500000.0, 9000000.0
    transform = from_origin(x0, top, res, res)
    xs = x0 + (np.arange(width) + 0.5) * res
    ys = top - (np.arange(height) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    z = 100.0 + 0.01 * (X - x0) + 3.0 * np.sin((Y - top) / 40.0) + 2.0 * np.cos((X - x0) / 150.0)
    dtm = root / "dtm.tif"
    with rasterio.open(
        dtm, "w", driver="GTiff", width=width, height=height, count=1,
        dtype="float32", crs="EPSG:32633", transform=transform, nodata=-9999.0,
    ) as dst:
        dst.write(z.astype("float32"), 1)

    x1 = x0 + width * res
    step = (x1 - x0) / 6
    block_features = [
        {
            "type": "Feature",
            "properties": {"block_code": f"B{i}", "note": "synthetic"},
            "geometry": mapping(box(x0 + i * step, top - height * res, x0 + (i + 1) * step, top)),
        }
        for i in range(6)
    ]
    blocks = root / "blocks.geojson"
    blocks.write_text(json.dumps({"type": "FeatureCollection", "features": block_features}))

    mid = top - height * res / 2.0
    land_features = []
    for i, (ylo, yhi, value) in enumerate(
        [(mid, top, "plantable"), (top - height * res, mid, "not_plantable")]
    ):
        land_features.append(
            {
                "type": "Feature",
                "properties": {"parcel_id": i, "crop_class": value},
                "geometry": mapping(box(x0, ylo, x1, yhi)),
            }
        )
    land = root / "landuse.geojson"
    land.write_text(json.dumps({"type": "FeatureCollection", "features": land_features}))
    return dict(dtm=dtm, blocks=blocks, landuse=land, resolution=res, width=width, height=height)


class MultiblockSyntheticWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.inputs = _write_synthetic_inputs(cls.root)
        cls.baseline = cls.root / "baseline"
        cls.prepare_proc = _run(
            [
                "scripts/multiblock.py", "prepare",
                "--out", str(cls.baseline),
                "--dtm", str(cls.inputs["dtm"]),
                "--blocks", str(cls.inputs["blocks"]),
                "--landuse", str(cls.inputs["landuse"]),
                "--block-id-field", "block_code",
                "--class-field", "crop_class",
                "--positive-values", "plantable",
                "--negative-values", "not_plantable",
                "--split-quantiles", "0.33", "0.67",
            ]
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prepare_cli_builds_generic_spatial_validation_baseline(self):
        self.assertEqual(self.prepare_proc.returncode, 0, self.prepare_proc.stderr)
        out = self.baseline
        for name in (
            "tiles", "manifest.json", "patches.json", "normalization.json",
            "split_frozen.json", "grid.json", "support.json", "protocol.json",
            "source.json", "reference_polygons.zip",
        ):
            self.assertTrue((out / name).exists(), name)

        protocol = json.loads((out / "protocol.json").read_text())
        schema = protocol["schema"]
        self.assertEqual(schema["class_field"], "crop_class")
        self.assertEqual(schema["positive_values"], ["plantable"])
        self.assertEqual(schema["negative_values"], ["not_plantable"])
        self.assertEqual(schema["block_id_field"], "block_code")
        self.assertEqual(schema["reference_layer"], "reference_landuse.shp")

        split = json.loads((out / "split_frozen.json").read_text())
        self.assertEqual(len(split["cuts_x"]), 2)
        self.assertEqual(split["block_records"], 6)
        self.assertEqual({b["id"] for b in split["blocks"]}, {f"B{i}" for i in range(6)})
        self.assertTrue(all(b["dtm_valid_cells"] > 0 for b in split["blocks"]))

        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(len(manifest), 4)
        for item in manifest:
            self.assertEqual(set(("name", "row", "col", "height", "width")) - set(item), set())
            folder = out / "tiles" / item["name"]
            f = np.load(folder / "f.npy")
            v = np.load(folder / "v.npy")
            y = np.load(folder / "y.npy")
            sp = np.load(folder / "split.npy")
            bid = np.load(folder / "bid.npy")
            self.assertEqual(f.shape, (5, 512, 512))
            self.assertEqual(f.dtype, np.float32)
            self.assertEqual(v.dtype, bool)
            self.assertEqual(y.dtype, np.int8)
            self.assertEqual(sp.dtype, np.int8)
            self.assertEqual(bid.dtype, np.uint16)
            h, w = item["height"], item["width"]
            self.assertFalse(v[h:].any())
            self.assertFalse(v[:, w:].any())
            self.assertEqual(int(v[:h, :w].sum()), item["valid"])
            self.assertTrue(np.isfinite(f[:, :h, :w]).all())
            self.assertTrue({0, 1}.issubset(set(np.unique(y[:h, :w]))))
            self.assertTrue(set(np.unique(sp[:h, :w])).issubset({-1, 0, 1, 2}))
            self.assertGreater(int(bid[:h, :w].max()), 0)

        norm = json.loads((out / "normalization.json").read_text())
        self.assertEqual(len(norm["mean"]), 5)
        self.assertEqual(len(norm["std"]), 5)
        self.assertTrue(np.isfinite(norm["mean"]).all())
        self.assertTrue((np.array(norm["std"]) > 0).all())

        support = json.loads((out / "support.json").read_text())
        hist = np.array(support["histogram"])
        self.assertEqual(hist.shape, (3, 2))
        self.assertTrue((hist > 0).all())
        patches = json.loads((out / "patches.json").read_text())
        self.assertEqual(set(patches), {"0", "1", "2"})
        self.assertTrue(all(len(patches[k]) > 0 for k in ("0", "1", "2")))

        from src import revision_experiments as rx

        land = rx.read_zip_layer(out / "reference_polygons.zip", "reference_landuse.shp")
        self.assertEqual(len(land), 2)
        records = {frozenset(props.items()) for _, props in land}
        canonical = frozenset({
            ("LANDUSE_GR", "Areal Dapat Ditanam"),
            ("OBJECTID", 1),
        })
        self.assertIn(canonical, records)
        self.assertEqual({props["LANDUSE_GR"] for _, props in land}, {
            "Areal Dapat Ditanam", "Areal Tidak Dapat Ditanam",
        })
        self.assertEqual({props["OBJECTID"] for _, props in land}, {1, 2})

    def test_spatial_validation_preflight_consumes_prepared_baseline(self):
        self.assertEqual(self.prepare_proc.returncode, 0, self.prepare_proc.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            ns = Path(tmp) / "preflight_ns"
            proc = _run(
                [
                    "scripts/spatial_validation.py",
                    "--out", str(ns),
                    "--baseline-dir", str(self.baseline),
                    "--landuse-zip", str(self.baseline / "reference_polygons.zip"),
                    "--landuse-layer", "reference_landuse.shp",
                    "--skip-full-hashes",
                ]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Tidak ada pelatihan dijalankan", proc.stdout)
            for name in ("kesiapan.json", "status_peluncuran.json", "lipatan_spasial.json",
                         "dukungan_kelas_per_peran.json", "rencana_eksekusi.json"):
                self.assertTrue((ns / name).exists(), name)
            readiness = json.loads((ns / "kesiapan.json").read_text())
            self.assertTrue(readiness["data_ready"])
            self.assertTrue(readiness["pipeline_ready"])
            self.assertFalse(readiness["blocks_launch"])
            self.assertEqual(readiness["launch_status"], "ready_pending_authorization")
            status = json.loads((ns / "status_peluncuran.json").read_text())
            self.assertFalse(status["training_launched"])
            self.assertFalse(status["authorized"])
            support = json.loads((ns / "dukungan_kelas_per_peran.json").read_text())
            self.assertEqual(support["blockers"], [])
            for fold in support["support"]["folds"]:
                for role in ("train", "val", "test"):
                    neg, pos = fold["hist"][role]
                    self.assertGreater(neg, 0, (fold["fold"], role))
                    self.assertGreater(pos, 0, (fold["fold"], role))
            land_report = json.loads((ns / "objek_sumber.json").read_text())
            self.assertEqual(len(land_report["folds"]), 3)
            for fold in land_report["folds"]:
                self.assertEqual(
                    set(fold["class_counts"]),
                    {"Areal Dapat Ditanam", "Areal Tidak Dapat Ditanam"},
                )
            fingerprints = json.loads((ns / "sidik_jari_baseline.json").read_text())
            self.assertTrue(fingerprints["unchanged"])

    def test_multiblock_train_cli_refuses_without_authorization(self):
        proc = _run(["scripts/multiblock.py", "train", "--out", str(self.baseline)])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--authorize-local", proc.stderr)

    def test_cli_help_lists_both_stages(self):
        for script in ("scripts/multiblock.py", "scripts/balanced.py"):
            proc = _run([script, "--help"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("usage:", proc.stdout)


class BalancedLossTests(unittest.TestCase):
    def test_loss_balanced_matches_registered_balanced_loss(self):
        import torch
        from scripts import balanced
        from src.revision_experiments import balanced_loss

        torch.manual_seed(3)
        z = torch.randn(2, 1, 8, 8)
        y = torch.randint(0, 2, z.shape).float()
        m = (torch.rand_like(y) > 0.25).float()
        for weight in (1.0, 0.25, 7.0):
            self.assertTrue(
                torch.allclose(
                    balanced.loss_balanced(z, y, m, weight),
                    balanced_loss(z, y, m, weight),
                    rtol=0,
                    atol=1e-6,
                ),
                weight,
            )

    def test_loss_balanced_ignores_masked_pixels_and_propagates_nonfinite(self):
        import torch
        from scripts import balanced

        z = torch.zeros(1, 1, 4, 4, requires_grad=True)
        y = torch.zeros_like(z)
        m = torch.ones_like(z)
        m[:, :, 0] = 0
        balanced.loss_balanced(z, y, m, 7).backward()
        self.assertEqual(float(z.grad[:, :, 0].abs().sum()), 0)
        self.assertFalse(
            bool(torch.isfinite(balanced.loss_balanced(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2), float("nan"))))
        )

    def test_extended_metrics_and_validation_gate(self):
        from scripts import balanced

        cm = [[6, 2], [1, 9]]
        base = {"confusion_matrix": cm, "dice": 18 / 21}
        ext = balanced.extended(base)
        self.assertAlmostEqual(ext["dice_negative"], 12 / 15)
        self.assertAlmostEqual(ext["macro_dice"], (18 / 21 + 12 / 15) / 2)
        self.assertTrue(balanced.validation_gate(
            {"dice_negative": 0.70, "dice": 0.80},
            {"dice_negative": 0.72, "dice": 0.79},
        ))
        self.assertFalse(balanced.validation_gate(
            {"dice_negative": 0.70, "dice": 0.80},
            {"dice_negative": 0.72, "dice": 0.78},
        ))
        self.assertFalse(balanced.validation_gate(
            {"dice_negative": 0.70, "dice": 0.80},
            {"dice_negative": 0.70, "dice": 0.85},
        ))


class BalancedNamespaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        inputs = _write_synthetic_inputs(cls.root)
        cls.baseline = cls.root / "baseline"
        proc = _run(
            [
                "scripts/multiblock.py", "prepare",
                "--out", str(cls.baseline),
                "--dtm", str(inputs["dtm"]),
                "--blocks", str(inputs["blocks"]),
                "--landuse", str(inputs["landuse"]),
                "--block-id-field", "block_code",
                "--class-field", "crop_class",
                "--positive-values", "plantable",
                "--negative-values", "not_plantable",
                "--split-quantiles", "0.33", "0.67",
            ]
        )
        assert proc.returncode == 0, proc.stderr

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_initialise_experiment_freezes_protocol_without_training(self):
        from scripts import balanced

        out = self.root / "balanced_init"
        info = balanced.initialise_experiment(self.baseline, out)
        support = json.loads((self.baseline / "support.json").read_text())
        hist = np.array(support["histogram"])
        self.assertEqual(info["negative_weight"], float(hist[0, 1] / hist[0, 0]))
        protocol = json.loads((out / "protocol.json").read_text())
        self.assertEqual(protocol["negative_weight"], info["negative_weight"])
        self.assertEqual(protocol["data_hashes"], balanced.tile_hashes(self.baseline))
        self.assertTrue(protocol["data_hashes"])
        for name in balanced.BASELINE_LINKS:
            self.assertTrue((out / name).exists(), name)
        self.assertFalse((out / "models" / "seed_42").exists())
        self.assertFalse((out / "maps" / "probability.tif").exists())
        # A fresh namespace is mandatory.
        with self.assertRaises(FileExistsError):
            balanced.initialise_experiment(self.baseline, out)

    def test_negative_weight_uses_pos_over_neg_histogram(self):
        from scripts import balanced

        fake = self.root / "fake_baseline"
        (fake / "tiles").mkdir(parents=True)
        for name in balanced.BASELINE_LINKS:
            target = fake / name
            if name == "tiles":
                continue
            target.write_text(json.dumps({}))
        (fake / "support.json").write_text(
            json.dumps({"histogram": [[10, 30], [5, 5], [2, 6]]})
        )
        out = self.root / "fake_balanced"
        info = balanced.initialise_experiment(fake, out)
        self.assertEqual(info["negative_weight"], 3.0)
        self.assertEqual(info["data_hashes"], {})

    def test_balanced_cli_dry_run_and_training_refusal(self):
        out = self.root / "balanced_cli"
        proc = _run([
            "scripts/balanced.py", "--baseline", str(self.baseline), "--out", str(out),
        ])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("dry-run default", proc.stdout)
        self.assertTrue((out / "protocol.json").exists())
        self.assertFalse((out / "maps" / "probability.tif").exists())

        refused_out = self.root / "balanced_refused"
        refused = _run([
            "scripts/balanced.py", "--baseline", str(self.baseline),
            "--out", str(refused_out), "--run-training",
        ])
        self.assertEqual(refused.returncode, 2)
        self.assertIn("--authorize-local", refused.stderr)
        self.assertFalse(refused_out.exists())


if __name__ == "__main__":
    unittest.main()
