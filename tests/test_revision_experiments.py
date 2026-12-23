"""Preregistered revision experiment: split geometry, support, augmentation, launch gates."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from shapely.geometry import box

from src import revision_experiments as rx
from src.terrain import terrain_features


class SplitGeometryTests(unittest.TestCase):
    def setUp(self):
        self.res = 0.5
        self.x0 = 1000.0
        self.n = 6000                     # 3000 m of columns
        self.x = self.x0 + (np.arange(self.n) + 0.5) * self.res
        self.profile = np.ones(self.n, dtype="int64")   # uniform support

    def test_cuts_follow_support_quantiles_not_geometry(self):
        cuts = rx.zones_from_profile(self.profile, self.x0, self.res)
        self.assertEqual(len(cuts), 2)
        self.assertTrue(cuts[0] < cuts[1])
        self.assertAlmostEqual(cuts[0], 2000.0, delta=1.0)
        self.assertAlmostEqual(cuts[1], 3000.0, delta=1.0)
        # Support concentrated in the west must move the cuts west.
        skewed = self.profile.copy()
        skewed[: self.n // 6] *= 50
        cuts2 = rx.zones_from_profile(skewed, self.x0, self.res)
        self.assertLess(cuts2[0], cuts[0])
        self.assertLess(cuts2[1], cuts[1])

    def test_guard_band_removes_both_sides_of_every_boundary(self):
        plan = rx.fold_plans([2000.0, 3000.0], self.profile, self.x0, self.res)[0]
        roles = rx.role_at(plan, self.x)
        # 80 m is measured from the boundary in metres, on each side.
        near = np.abs(self.x - 2000.0) < 80.0
        self.assertTrue(np.all(roles[near] == rx.ROLE_EXCLUDED))
        self.assertEqual(rx.ROLE_EXCLUDED, -1)

    def test_three_folds_rotate_test_zone_and_keep_val_adjacent(self):
        plans = rx.fold_plans([2000.0, 3000.0], self.profile, self.x0, self.res)
        self.assertEqual([p["test_zone"] for p in plans], [0, 1, 2])
        for plan in plans:
            self.assertNotEqual(plan["val_zone"], plan["test_zone"])
            self.assertIn(plan["val_zone"], {0, 1, 2})
            # validation must physically touch the test zone (only guard between them)
            test_span = rx.retained_span(plan, rx.ROLE_TEST)
            val_span = rx.retained_span(plan, rx.ROLE_VAL)
            gap = max(val_span[0] - test_span[1], test_span[0] - val_span[1])
            self.assertAlmostEqual(gap, 2 * 80.0, delta=1.0)

    def test_effective_guard_is_at_least_80m_per_side(self):
        plans = rx.fold_plans([2000.0, 3000.0], self.profile, self.x0, self.res)
        for plan in plans:
            audit = rx.guard_audit(plan, self.x)
            self.assertGreaterEqual(audit["min_clearance_m"], 80.0 - 1e-9)
            for pair in ("train-val", "train-test", "val-test"):
                self.assertGreaterEqual(audit["pairwise_min_m"][pair], 160.0 - 1e-9)


class SharedObjectTests(unittest.TestCase):
    def setUp(self):
        self.profile = np.ones(6000, dtype="int64")          # 3000 m of ground
        self.plans = rx.fold_plans([1000.0, 2000.0], self.profile, 0.0, 0.5)
        self.land = [
            (box(100, 0, 300, 100), {"OBJECTID": 1, "LANDUSE_GR": "Areal Dapat Ditanam"}),   # fold-0 test zone
            (box(1150, 0, 1300, 100), {"OBJECTID": 2, "LANDUSE_GR": "Areal Dapat Ditanam"}),  # fold-0 validation band
            (box(900, 0, 1100, 100), {"OBJECTID": 3, "LANDUSE_GR": "Areal Dapat Ditanam"}),   # crosses the guarded 1000 cut
            (box(2600, 0, 2800, 100), {"OBJECTID": 4, "LANDUSE_GR": "Areal Tidak Dapat Ditanam"}),
        ]

    def test_shared_objects_are_named_not_hidden(self):
        report = rx.classify_source_objects(self.plans[0], self.land, y_range=(0, 100))
        self.assertEqual(report["fold"], 0)
        per_role = report["per_role"]
        self.assertIn(4, per_role["train"]["objects"])
        self.assertNotIn(4, per_role["test"]["objects"])
        self.assertIn(1, per_role["test"]["objects"])
        self.assertNotIn(1, per_role["val"]["objects"])
        self.assertIn(2, per_role["val"]["objects"])
        # object 3 crosses the guarded test boundary -> present after guard in test and validation
        self.assertIn(3, per_role["test"]["objects"])
        self.assertIn(3, per_role["val"]["objects"])
        self.assertEqual(report["shared_object_ids"], [3])
        self.assertFalse(report["independent_objects"])
        self.assertEqual(report["class_counts"]["Areal Dapat Ditanam"], 3)

    def test_two_train_bands_are_merged_not_overwritten(self):
        # fold 1 has train on both sides of the middle test zone
        land = [
            (box(100, 0, 200, 100), {"OBJECTID": 11, "LANDUSE_GR": "Areal Dapat Ditanam"}),
            (box(2800, 0, 2900, 100), {"OBJECTID": 12, "LANDUSE_GR": "Areal Dapat Ditanam"}),
            (box(1200, 0, 1300, 100), {"OBJECTID": 13, "LANDUSE_GR": "Areal Tidak Dapat Ditanam"}),
        ]
        report = rx.classify_source_objects(self.plans[1], land, y_range=(0, 100))
        self.assertEqual(report["fold"], 1)
        self.assertEqual(report["per_role"]["train"]["objects"], [11, 12])
        self.assertEqual(report["per_role"]["test"]["objects"], [13])


class StreamSupportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.grid = dict(transform=[0.5, 0.0, 1000.0, 0.0, -0.5, 500.0])
        self.profile = np.ones(6000, dtype="int64")
        self.plans = rx.fold_plans([2000.0, 3000.0], self.profile, 1000.0, 0.5)
        self.manifest = []
        self._tile("tile_a", 5000, positive_only=False)   # fold-0 train zone
        self._tile("tile_b", 0, positive_only=False)      # fold-0 test zone
        self._tile("tile_c", 2176, positive_only=True)    # fold-0 inner-validation band, one class only

    def _tile(self, name, col, positive_only):
        d = self.root / "tiles" / name
        d.mkdir(parents=True)
        h, w = 64, 128
        y = np.ones((h, w), "int8") if positive_only else np.zeros((h, w), "int8")
        if not positive_only:
            y[:, :64] = 1
        v = np.ones((h, w), bool)
        v[0, 0] = False
        f = np.zeros((5, h, w), "float32")
        for c in range(5):
            f[c] = c + 1.0
        for k, a in dict(y=y, v=v, f=f).items():
            np.save(d / f"{k}.npy", a)
        self.manifest.append(dict(name=name, row=0, col=col, height=h, width=w))

    def tearDown(self):
        self.tmp.cleanup()

    def test_counts_classes_per_role_and_flags_class_starvation(self):
        out = rx.stream_support(self.plans, self.root / "tiles", self.manifest, self.grid, patch=64)
        fold0 = out["folds"][0]
        self.assertEqual(sum(fold0["hist"]["train"]), 64 * 128 - 1)
        self.assertEqual(sum(fold0["hist"]["test"]), 64 * 128 - 1)
        self.assertEqual(fold0["hist"]["val"][0], 0)
        self.assertGreater(fold0["hist"]["val"][1], 0)
        self.assertTrue(out["starvation"]["any"])
        self.assertIn("val", out["starvation"]["roles_missing_class"])
        fold0_blockers = [(b["role"], b["reason"]) for b in out["blockers"] if b["fold"] == 0]
        self.assertEqual(fold0_blockers, [("val", "class_missing")])
        self.assertEqual(out["folds"][0]["patches"]["val"], 2)
        # Regression: historical the historical balanced loss weights negatives by
        # n_pos/n_neg, not its inverse.  This fixture is nearly balanced but the
        # inverted ratio still differs in the fourth decimal.
        neg, pos = fold0["hist"]["train"]
        self.assertAlmostEqual(fold0["negative_weight"], pos / neg, places=12)

    def test_negative_class_weight_matches_historical_pos_over_neg(self):
        # Real fold-0 TRAIN support from an example baseline: positives dominate.
        hist = [4_055_360, 28_965_480]
        self.assertGreater(rx.negative_class_weight(hist), 7.0)
        self.assertAlmostEqual(rx.negative_class_weight(hist), 28_965_480 / 4_055_360, places=12)
        # The old defect produced the inverse and would train the opposite rebalancing.
        self.assertNotAlmostEqual(rx.negative_class_weight(hist), hist[0] / hist[1], places=6)
        self.assertIsNone(rx.negative_class_weight([0, 10]))

    def test_normalization_ignores_non_train_pixels(self):
        norm = rx.train_normalization(self.plans, self.root / "tiles", self.manifest, self.grid)
        baseline = np.array(norm["folds"][0]["mean"])
        self.assertEqual(norm["folds"][0]["pixels"], 64 * 128 - 1)
        # poison the test-zone tile; train-only statistics must not move
        b = self.root / "tiles" / "tile_b" / "f.npy"
        f = np.load(b)
        f[0] = 9e5
        np.save(b, f)
        norm2 = rx.train_normalization(self.plans, self.root / "tiles", self.manifest, self.grid)
        np.testing.assert_allclose(np.array(norm2["folds"][0]["mean"]), baseline, rtol=0, atol=0)
        self.assertEqual(norm["folds"][0]["source"], "fold train-role labelled pixels only")

    def test_patch_positions_never_straddle_roles(self):
        plan = self.plans[0]
        y = np.ones((256, 64), "int8")
        v = np.ones((256, 64), bool)
        inside = 1000.0 + (np.arange(64) + 0.5) * 0.5
        pos = rx.patch_positions(rx.role_at(plan, inside), y, v, patch=64)
        self.assertEqual(len(pos), 4)
        self.assertTrue(all(role == rx.ROLE_TEST for role, _ in pos))
        # a window starting inside the guard band must never become a patch
        straddling = 2060.0 + (np.arange(64) + 0.5) * 0.5
        roles = rx.role_at(plan, straddling)
        self.assertTrue(np.any(roles == rx.ROLE_EXCLUDED))
        self.assertEqual(rx.patch_positions(roles, y, v, patch=64), [])


class ThresholdTests(unittest.TestCase):
    def test_sweep_picks_inner_val_macro_dice_and_handles_empty_support(self):
        rng = np.random.default_rng(0)
        target = (rng.random(400) > 0.5).astype("int8")
        prob = np.clip(target * 0.55 + 0.25 + rng.normal(0, 0.05, 400), 0, 1).astype("float32")
        mask = np.ones(400, bool)
        out = rx.threshold_sweep(prob, target, mask)
        self.assertEqual(len(out["rows"]), 17)
        self.assertEqual(out["rows"][0]["threshold"], 0.1)
        self.assertAlmostEqual(out["rows"][-1]["threshold"], 0.9)
        self.assertGreater(out["best"]["threshold"], 0.3)
        self.assertLess(out["best"]["threshold"], 0.8)
        empty = rx.threshold_sweep(prob, target, np.zeros(400, bool))
        self.assertIsNone(empty["best"])


class RotationAugmentationTests(unittest.TestCase):
    """Physical 90-degree rotation: aspect is a vector, so sin/cos must rotate with the array."""

    def setUp(self):
        rng = np.random.default_rng(7)
        n = 256                      # horizon reach is 32 m = 64 px per side
        yy, xx = np.mgrid[0:n, 0:n]
        z = (0.9 * xx + 0.35 * yy + 6 * np.sin(xx / 9.0) * np.cos(yy / 13.0)).astype("float32")
        z += rng.normal(0, 0.01, z.shape).astype("float32")
        self.z = z
        self.obs = np.ones(z.shape, bool)
        self.dist = [1, 2, 4, 8, 16, 32]

    def test_rotated_features_match_features_of_rotated_terrain(self):
        f, v = terrain_features(self.z, self.obs, 0.5, self.dist)
        for k in (1, 2, 3):
            f_rot = rx.rotate90_features(f, k)
            f_ref, v_ref = terrain_features(np.rot90(self.z, k), np.rot90(self.obs, k), 0.5, self.dist)
            both = v & v_ref
            self.assertGreater(both.sum(), 4000)
            for c in range(5):
                diff = np.abs(f_rot[c][both] - f_ref[c][both])
                self.assertLess(float(diff.max()), 1e-3, f"k={k} channel={c} {rx.CHANNELS[c]}")

    def test_exposure_channel_is_azimuth_invariant_but_aspect_is_not(self):
        f, _ = terrain_features(self.z, self.obs, 0.5, self.dist)
        rot = rx.rotate90_features(f, 1)
        np.testing.assert_array_equal(rot[4], np.rot90(f[4], 1))   # E* survives 90 deg unchanged
        self.assertGreater(np.abs(rot[2] - np.rot90(f[2], 1)).max(), 0.5)  # aspect genuinely rotates
        self.assertTrue(rx.EXPOSURE_ROTATION_CAVEAT.startswith("E* sums"))

    def test_four_channel_arm_rotates_without_needing_exposure_channel(self):
        f, _ = terrain_features(self.z, self.obs, 0.5, self.dist)
        f4 = f[:4]
        rot = rx.rotate90_features(f4, 1)
        self.assertEqual(rot.shape, f4.shape)
        np.testing.assert_array_equal(rot[0], np.rot90(f4[0], 1))
        np.testing.assert_array_equal(rot[1], np.rot90(f4[1], 1))
        self.assertGreater(np.abs(rot[2] - np.rot90(f4[2], 1)).max(), 0.5)
        self.assertGreater(np.abs(rot[3] - np.rot90(f4[3], 1)).max(), 0.5)

    def test_labels_rotate_with_the_same_transform(self):
        y = np.zeros((8, 8), "int8")
        y[1, 5] = 1
        v = np.ones((8, 8), bool)
        out = rx.rotate90_labels(y, v, 1)
        self.assertEqual(int(out["y"][np.unravel_index(np.argmax(out["y"] == 1), y.shape)]), 1)
        np.testing.assert_array_equal(out["y"], np.rot90(y, 1))
        np.testing.assert_array_equal(out["v"], np.rot90(v, 1))


class ReadinessAndGateTests(unittest.TestCase):
    def test_run_grid_is_27_runs_with_preregistered_factors_and_a_rot90_arm(self):
        runs = rx.build_run_grid()
        self.assertEqual(len(runs), 27)
        core = [r for r in runs if r["augmentation"] == "none"]
        aug = [r for r in runs if r["augmentation"] == "rot90"]
        self.assertEqual(len(core), 18)
        self.assertEqual(len(aug), 9)
        self.assertEqual(len({(r["fold"], r["seed"], r["channels"]) for r in core}), 18)
        self.assertEqual({r["seed"] for r in runs}, {42, 137, 2026})
        self.assertEqual({r["channels"] for r in runs}, {"C4", "C5"})
        self.assertTrue(all(r["epochs_max"] == 60 and r["patience"] == 12 for r in runs))
        self.assertTrue(all(r["status"] == "proposed_not_launched" for r in runs))
        self.assertEqual({len(r["channel_indices"]) for r in runs if r["channels"] == "C4"}, {4})
        self.assertEqual({len(r["channel_indices"]) for r in runs if r["channels"] == "C5"}, {5})
        self.assertEqual({r["channels"] for r in aug}, {"C4"})
        self.assertTrue(all(r["arm"] == "rotation_augmentation" for r in aug))

    def test_launch_requires_explicit_flag_and_pipeline_closure(self):
        manifest = rx.readiness_manifest(
            evidence={"splits": {"state": "completed"}, "support": {"state": "completed"}},
            blocks_launch=False,
        )
        self.assertTrue(manifest["data_ready"])
        self.assertFalse(manifest["pipeline_ready"])
        self.assertTrue(manifest["blocks_launch"])
        self.assertEqual(
            {b["id"] for b in manifest["blockers"]},
            {"threshold_outer_test_wiring", "role_provenance_missing", "random_forest_missing"},
        )
        self.assertEqual(manifest["launch_status"], "blocked_pipeline_incomplete")
        with self.assertRaises(rx.LaunchRefused):
            rx.assert_launch_allowed(manifest, explicit_flag=False)
        # Clean data is not enough: the evaluation/provenance stage is missing.
        with self.assertRaises(rx.LaunchRefused) as ctx:
            rx.assert_launch_allowed(manifest, explicit_flag=True)
        self.assertIn("threshold_outer_test_wiring", str(ctx.exception))
        # Prove the gate has a reachable future state once all blockers close.
        closed = rx.readiness_manifest(evidence={}, blocks_launch=False, pipeline_ready=True)
        self.assertTrue(closed["data_ready"])
        self.assertTrue(closed["pipeline_ready"])
        self.assertFalse(closed["blocks_launch"])
        self.assertEqual(closed["launch_status"], "ready_pending_authorization")
        self.assertEqual(
            rx.readiness_manifest(evidence={}, blocks_launch=False, pipeline_ready=True, authorized=True)["launch_status"],
            "ready_authorized_local",
        )
        self.assertTrue(rx.assert_launch_allowed(closed, explicit_flag=True))
        blocked = rx.readiness_manifest(
            evidence={"class_support": {"state": "blocked", "reason": "class missing"}},
            blocks_launch=True,
            pipeline_ready=True,
        )
        self.assertFalse(blocked["data_ready"])
        with self.assertRaises(rx.LaunchRefused) as ctx:
            rx.assert_launch_allowed(blocked, explicit_flag=True)
        self.assertIn("block", str(ctx.exception).lower())

    def test_readiness_separates_draft_protocol_from_executable_parts(self):
        manifest = rx.readiness_manifest(evidence={}, blocks_launch=False)
        kinds = {i["id"]: i["kind"] for i in manifest["items"]}
        self.assertEqual(kinds["protocol_draft"], "draft")
        self.assertEqual(kinds["fold_split"], "executable")
        self.assertEqual(kinds["role_provenance"], "executable")
        self.assertIn("role_provenance", {i["id"] for i in manifest["items"] if i["stage"] == "pipeline"})
        self.assertTrue(any(i["state"] in {"unimplemented", "designed_not_executed"} for i in manifest["items"]))
        for item in manifest["items"]:
            self.assertIn(item["state"], rx.READINESS_STATES)
            self.assertIn("evidence", item)

    def test_normalization_claim_matches_the_retained_baseline_note(self):
        # the multiblock baseline normalises from the train zone only;
        # calling it "all-split" would misstate the comparison.
        text = rx.PREREG["normalization"]
        self.assertIn("TRAIN-role", text)
        self.assertIn("single train-zone", text)
        self.assertNotIn("all-split", text)

    def test_namespace_refuses_to_reuse_previous_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / "baru"
            self.assertEqual(rx.refuse_existing(fresh), fresh)
            fresh.mkdir()
            self.assertEqual(rx.refuse_existing(fresh), fresh)   # empty dir is still fresh
            (fresh / "x.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                rx.refuse_existing(fresh)


class RfComparatorTests(unittest.TestCase):
    def test_context_features_include_own_channels_and_multiscale_means(self):
        f = np.full((5, 40, 40), 3.0, "float32")
        v = np.ones((40, 40), bool)
        feats, names, support = rx.rf_context_features(f, v, radii_px=(2, 6))
        self.assertEqual(feats.shape[1], 5 + 5 * 2)
        np.testing.assert_allclose(feats[10, :5], np.full(5, 3.0))
        np.testing.assert_allclose(feats[10, 5:], np.full(10, 3.0))
        self.assertEqual(len(names), feats.shape[1])
        self.assertEqual(support.shape, (40, 40))
        self.assertTrue(rx.RF_DESIGN["status"] in {"implemented", "designed_not_executed"})
        self.assertIn("max_features", rx.RF_DESIGN["params"])


class RunnerPreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tile_dir = self.root / "tiles"
        self.grid = dict(transform=[0.5, 0.0, 1000.0, 0.0, -0.5, 500.0])
        self.profile = np.ones(6000, dtype="int64")
        self.plans = rx.fold_plans([2000.0, 3000.0], self.profile, 1000.0, 0.5)
        self.manifest = []
        rng = np.random.default_rng(3)
        for name, col in (("tile_a", 0), ("tile_b", 5000)):
            d = self.tile_dir / name
            d.mkdir(parents=True)
            h, w = 128, 128
            y = np.zeros((h, w), "int8")
            y[:, :64] = 1
            v = np.ones((h, w), bool)
            f = rng.normal(0, 1, (5, h, w)).astype("float32")
            for k, a in dict(y=y, v=v, f=f).items():
                np.save(d / f"{k}.npy", a)
            np.save(d / "split.npy", np.zeros((h, w), "int8"))   # stale baseline split, must be ignored
            self.manifest.append(dict(name=name, row=0, col=col, height=h, width=w))

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _tag(triples, role, digest="run-digest"):
        return [dict(tile=t, row=r, col=c, fold=0, role=role, plan_digest=digest) for t, r, c in triples]

    def test_positions_follow_plan_roles_and_ignore_stale_split(self):
        test_pos = rx.build_positions(self.plans[0], self.tile_dir, self.manifest, self.grid, rx.ROLE_TEST, patch=64)
        train_pos = rx.build_positions(self.plans[0], self.tile_dir, self.manifest, self.grid, rx.ROLE_TRAIN, patch=64)
        self.assertEqual([self.manifest[p["tile"]]["name"] for p in test_pos], ["tile_a"] * 4)
        self.assertEqual([self.manifest[p["tile"]]["name"] for p in train_pos], ["tile_b"] * 4)
        digest = rx.plan_digest(self.plans[0])
        self.assertTrue(all(p["plan_digest"] == digest and p["fold"] == 0 for p in test_pos))
        self.assertTrue(all(p["role"] == rx.ROLE_TEST for p in test_pos))
        rx.assert_positions(test_pos, fold=0, role=rx.ROLE_TEST, plan_digest=digest)

    def test_balanced_loss_unit_weight_equals_default_and_masks_gradients(self):
        import torch
        from src.model import loss_fn

        torch.manual_seed(1)
        z = torch.randn(2, 1, 8, 8)
        y = torch.randint(0, 2, z.shape).float()
        m = torch.ones_like(y)
        self.assertTrue(torch.allclose(rx.balanced_loss(z, y, m, 1.0), loss_fn(z, y, m)))
        z2 = torch.zeros(1, 1, 4, 4, requires_grad=True)
        y2 = torch.zeros_like(z2)
        m2 = torch.ones_like(z2)
        m2[:, :, 0] = 0
        rx.balanced_loss(z2, y2, m2, 7.0).backward()
        self.assertEqual(float(z2.grad[:, :, 0].abs().sum()), 0)

    def test_training_refused_without_explicit_authorisation(self):
        with self.assertRaises(rx.LaunchRefused):
            rx.train_one_run(
                run=dict(run_id="probe", fold=0, seed=42, channels="C5", channel_indices=[0, 1, 2, 3, 4], negative_weight=1.0),
                positions_train=self._tag([(0, 0, 0)], rx.ROLE_TRAIN),
                positions_val=self._tag([(1, 0, 0)], rx.ROLE_VAL),
                positions_test=self._tag([(0, 32, 32)], rx.ROLE_TEST),
                manifest=self.manifest,
                tile_dir=self.tile_dir,
                mean=np.zeros(5),
                std=np.ones(5),
                out_dir=self.root / "runs",
                authorized=False,
            )
        self.assertFalse((self.root / "runs").exists())

    def test_training_refuses_missing_negative_weight(self):
        run = dict(run_id="probe", fold=0, seed=42, channels="C5", channel_indices=[0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            rx.train_one_run(
                run=run,
                positions_train=self._tag([(0, 0, 0)], rx.ROLE_TRAIN),
                positions_val=self._tag([(1, 0, 0)], rx.ROLE_VAL),
                positions_test=self._tag([(0, 32, 32)], rx.ROLE_TEST),
                manifest=self.manifest,
                tile_dir=self.tile_dir,
                mean=np.zeros(5),
                std=np.ones(5),
                out_dir=self.root / "runs",
                authorized=True,
                device="cpu",
            )
        self.assertFalse((self.root / "runs").exists())

    def test_one_epoch_cpu_run_executes_and_writes_checkpoint(self):
        run = dict(run_id="probe", fold=0, seed=42, channels="C5", channel_indices=[0, 1, 2, 3, 4], negative_weight=2.5)
        summary = rx.train_one_run(
            run=run,
            positions_train=self._tag([(0, 0, 0), (0, 64, 0), (1, 0, 0), (1, 64, 0)], rx.ROLE_TRAIN),
            positions_val=self._tag([(1, 32, 32)], rx.ROLE_VAL),
            positions_test=self._tag([(0, 32, 32)], rx.ROLE_TEST),
            manifest=self.manifest,
            tile_dir=self.tile_dir,
            mean=np.zeros(5),
            std=np.ones(5),
            out_dir=self.root / "runs",
            authorized=True,
            device="cpu",
            patch=32,
            batch=2,
            epochs=1,
            patience=12,
            base_filters=4,
            max_patches=4,
            plan_digest="run-digest",
            evaluate=False,
        )
        self.assertEqual(summary["epochs"], 1)
        self.assertTrue((self.root / "runs" / "probe" / "best.pt").exists())
        hist = json.loads((self.root / "runs" / "probe" / "history.json").read_text())
        self.assertEqual(hist[0]["epoch"], 1)
        self.assertTrue(np.isfinite(hist[0]["val_bce"]))
        self.assertEqual(summary["checkpoint_selection"]["criterion"], "lowest inner-validation BCE")


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tile_dir = self.root / "tiles"
        self.grid = dict(transform=[0.5, 0.0, 1000.0, 0.0, -0.5, 500.0])
        self.manifest = []
        for name, col, positive in (("tile_a", 0, False), ("tile_b", 5000, True)):
            d = self.tile_dir / name
            d.mkdir(parents=True)
            h, w = 128, 128
            y = np.ones((h, w), "int8") if positive else np.zeros((h, w), "int8")
            if not positive:
                y[:, :64] = 1
            v = np.ones((h, w), bool)
            f = np.zeros((5, h, w), "float32")
            for c in range(5):
                f[c] = c + 1.0
            for k, a in dict(y=y, v=v, f=f).items():
                np.save(d / f"{k}.npy", a)
            self.manifest.append(dict(name=name, row=0, col=col, height=h, width=w))
        self.land = [
            (box(1000, 0, 1200, 100), {"OBJECTID": 1, "LANDUSE_GR": "Areal Dapat Ditanam"}),
            (box(3400, 0, 3600, 100), {"OBJECTID": 2, "LANDUSE_GR": "Areal Tidak Dapat Ditanam"}),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def test_preflight_writes_fresh_namespace_and_reports_blockers_honestly(self):
        out = self.root / "eksperimen"
        res = rx.preflight(
            out_dir=out,
            tile_dir=self.tile_dir,
            manifest=self.manifest,
            grid=self.grid,
            land=self.land,
            baseline_dir=self.root,
            write=True,
        )
        for name in ("kesiapan.json", "protokol_draf.json", "rencana_eksekusi.json", "grid_27_run.json"):
            self.assertTrue((out / name).exists(), name)
        self.assertEqual(len(res["runs"]), 27)
        # validation role has no retained pixels here -> the manifest must say so
        self.assertTrue(res["readiness"]["blocks_launch"])
        self.assertIn("class_support", [i["id"] for i in res["readiness"]["items"] if i["state"] == "blocked"])
        with self.assertRaises(rx.LaunchRefused):
            rx.assert_launch_allowed(res["readiness"], explicit_flag=True)
        # a second preflight into the same namespace is refused
        with self.assertRaises(FileExistsError):
            rx.preflight(
                out_dir=out,
                tile_dir=self.tile_dir,
                manifest=self.manifest,
                grid=self.grid,
                land=self.land,
                baseline_dir=self.root,
                write=True,
            )

    def test_preflight_accepts_empty_namespace_and_refuses_nonempty(self):
        out = self.root / "empty_ns"
        out.mkdir()
        res = rx.preflight(
            out_dir=out,
            tile_dir=self.tile_dir,
            manifest=self.manifest,
            grid=self.grid,
            land=self.land,
            baseline_dir=self.root,
            write=True,
        )
        self.assertTrue((out / "kesiapan.json").exists())
        self.assertTrue(res["readiness"]["blocks_launch"])
        (out / "already.txt").write_text("occupied")
        with self.assertRaises(FileExistsError):
            rx.preflight(
                out_dir=out,
                tile_dir=self.tile_dir,
                manifest=self.manifest,
                grid=self.grid,
                land=self.land,
                baseline_dir=self.root,
                write=True,
            )

    def test_protocol_draft_and_executable_plan_are_separate_documents(self):
        out = self.root / "eksperimen"
        rx.preflight(
            out_dir=out,
            tile_dir=self.tile_dir,
            manifest=self.manifest,
            grid=self.grid,
            land=self.land,
            baseline_dir=self.root,
            write=True,
        )
        draft = json.loads((out / "protokol_draf.json").read_text())
        plan = json.loads((out / "rencana_eksekusi.json").read_text())
        self.assertEqual(draft["status"], "draft_not_approved")
        self.assertIn("preregistered", draft)
        self.assertIn("steps", plan)
        self.assertTrue(all("state" in s for s in plan["steps"]))
        self.assertFalse(plan["training_launched"])
        status = json.loads((out / "status_peluncuran.json").read_text())
        self.assertFalse(status["authorized"])
        self.assertFalse(status["training_launched"])
        self.assertTrue(status["preflight_only"])
        self.assertEqual(status["status"], "blocked_pipeline_incomplete")
        self.assertFalse(status["pipeline_ready"])
        self.assertTrue(status["blocks_launch"])
        self.assertFalse(status["data_ready"])   # this fixture has no validation pixels
        self.assertEqual(
            {b["id"] for b in status["blockers"]},
            {"threshold_outer_test_wiring", "role_provenance_missing", "random_forest_missing"},
        )
        self.assertTrue(all((out / name).exists() for name in plan["output_files"]))


class LauncherCliSafetyTests(unittest.TestCase):
    """The CLI must refuse --run-training without --authorize-local, before preflight/CUDA/training."""

    def test_flag_refused_before_preflight_cuda_or_training(self):
        from scripts import spatial_validation as cli

        calls = []

        def forbidden(label):
            def _inner(*args, **kwargs):
                calls.append(label)
                raise AssertionError(f"{label} must not be reached")
            return _inner

        with tempfile.TemporaryDirectory() as tmp:
            namespace = Path(tmp) / "nama_harus_tetap_kosong"
            err = io.StringIO()
            with mock.patch.object(cli.rx, "preflight", forbidden("preflight")), \
                    mock.patch.object(cli.rx, "train_one_run", forbidden("train_one_run")), \
                    mock.patch.object(cli, "_run_neural", forbidden("_run_neural")), \
                    mock.patch.object(cli, "_run_rf", forbidden("_run_rf")), \
                    contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = cli.main(["--run-training", "--out", str(namespace)])

            self.assertEqual(code, 2)
            self.assertEqual(calls, [])
            self.assertFalse(namespace.exists(), "refusal must not write a preflight namespace")
            message = err.getvalue().lower()
            self.assertIn("--authorize-local", message)
            self.assertIn("--run-training", message)
            self.assertIn("authorisation", message)

    def test_both_flags_reach_the_launcher_only_through_preflight(self):
        from scripts import spatial_validation as cli

        calls = []

        def forbidden(label):
            def _inner(*args, **kwargs):
                calls.append(label)
                raise RuntimeError(f"stop after {label}")
            return _inner

        with tempfile.TemporaryDirectory() as tmp:
            namespace = Path(tmp) / "ns"
            with mock.patch.object(cli.rx, "preflight", forbidden("preflight")), \
                    mock.patch.object(cli, "_run_neural", forbidden("_run_neural")), \
                    contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    cli.main(["--run-training", "--authorize-local", "--out", str(namespace)])
        # authorization passes the gate and reaches preflight before any training
        self.assertEqual(calls, ["preflight"])


class ScoringStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tile_dir = self.root / "tiles"
        d = self.tile_dir / "tile_a"
        d.mkdir(parents=True)
        rng = np.random.default_rng(11)
        h, w = 64, 64
        y = (rng.random((h, w)) > 0.4).astype("int8")
        y[0, 0] = -1                                   # unknown pixel, must stay ignored
        v = np.ones((h, w), bool)
        v[0, 1] = False                                # unsupported pixel, must stay ignored
        f = np.zeros((5, h, w), "float32")
        f[0] = np.where(y == 1, 2.0, -2.0)             # fake model can read the answer from channel 0
        for k, a in dict(y=y, v=v, f=f).items():
            np.save(d / f"{k}.npy", a)
        self.manifest = [dict(name="tile_a", row=0, col=0, height=h, width=w)]
        self.mean = np.zeros(5)
        self.std = np.ones(5)

    def tearDown(self):
        self.tmp.cleanup()

    def _model(self):
        import torch

        class ChannelModel(torch.nn.Module):
            def forward(self, x):
                return 2.0 * x[:, :1]

        return ChannelModel()

    def test_val_sweep_selects_threshold_and_test_scoring_uses_it_frozen(self):
        import torch

        digest = "scoring-digest"
        val = [dict(tile=0, row=0, col=0, fold=0, role=rx.ROLE_VAL, plan_digest=digest)]
        test_pos = [dict(tile=0, row=0, col=0, fold=0, role=rx.ROLE_TEST, plan_digest=digest)]
        torch.manual_seed(0)
        sweep = rx.sweep_threshold(
            self._model(),
            val,
            self.manifest,
            self.tile_dir,
            self.mean,
            self.std,
            [0, 1, 2, 3, 4],
            patch=64,
            device="cpu",
            expect_fold=0,
            plan_digest=digest,
        )
        self.assertEqual(len(sweep["rows"]), 17)
        self.assertGreater(sweep["best"]["macro_dice"], 0.9)
        self.assertGreater(sweep["best"]["threshold"], 0.3)
        self.assertLess(sweep["best"]["threshold"], 0.7)
        frozen = sweep["best"]["threshold"]
        test = rx.score_test(
            self._model(),
            test_pos,
            self.manifest,
            self.tile_dir,
            self.mean,
            self.std,
            [0, 1, 2, 3, 4],
            patch=64,
            device="cpu",
            threshold=frozen,
            expect_fold=0,
            plan_digest=digest,
        )
        self.assertEqual(test["threshold"], frozen)
        self.assertEqual(test["metrics"]["n"], 64 * 64 - 2)
        self.assertGreater(test["metrics"]["dice"], 0.9)


if __name__ == "__main__":
    unittest.main()
