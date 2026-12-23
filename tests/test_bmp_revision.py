"""Tests for the portable terrace revision logic (same-level stitching, gap fill, points)."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import shapely
from rasterio.transform import Affine
from scipy.spatial import cKDTree
from shapely.geometry import Point

from src import bmp_common as C
from src import bmp_revision as R
from src import bmp_terrace as T
from tests import test_bmp_fixtures as FIX

ROOT = Path(__file__).resolve().parents[1]


def _synth_context(ny=240, nx=240, gx=0.0, gy=0.2, exc=()):
    z, Tt, bounds = FIX.plane_grid(nx, ny, gx, gy)
    block = shapely.box(bounds[0] + 1.0, bounds[1] + 1.0, bounds[2] - 1.0, bounds[3] - 1.0)
    gx_e, gy_n = T.gradient_components(z.astype("float64"), FIX.RES)
    slope = np.hypot(gx_e, gy_n) * 100.0
    ctx = C.TerrainContext(
        z=z.astype("float64"), support=np.ones_like(z, bool), slope=slope, T=Tt,
        ref=T.ExactRef([block], list(exc)), block_geoms=[block],
        bid=np.ones_like(z, dtype="uint16"), terr=np.ones_like(z, bool),
        block_ids=["SYNTH"], block_names=["SYNTH_BLOCK"],
    )
    ctx.cls_old = np.full(z.shape, 6, dtype="uint8")
    ctx.cls_old[ctx.terr] = 3
    return ctx, z, Tt, block


def _line(line_id, xy, level, block_row=0):
    xy = np.asarray(xy, dtype="float64")
    return {
        "line_id": line_id, "parent_id": "P" + line_id, "block_id": "SYNTH",
        "block_name": "SYNTH_BLOCK", "block_row": block_row, "xy": xy,
        "length_m": float(T.cumlen(xy)[-1]), "provenance": "frozen", "level_m": level,
        "source_line_ids": [line_id], "stitch_gaps_m": [],
    }


class RevisionUnitTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((R.ROW_MIN, R.ROW_MAX, R.PLANT, R.FLAT, R.TRANS), (8.0, 12.0, 8.2, 9.2, 9.2))
        self.assertEqual((R.STITCH_MIN_M, R.STITCH_MAX_M, R.STITCH_DEV_M), (0.25, 8.0, 1.0))
        self.assertEqual(R.LEVEL_TOL_M, 0.5)

    def test_densification_catches_exclusion_mid_segment(self):
        ctx, z, Tt, _ = _synth_context()
        block = shapely.box(500001, 100001, 500100, 100100)
        strip = shapely.box(500024.75, 100001, 500025.25, 100100)
        ctx2 = C.TerrainContext(z=z, support=np.ones_like(z, bool), slope=ctx.slope, T=Tt,
                                ref=T.ExactRef([block], [strip]), block_geoms=[block],
                                bid=ctx.bid, terr=ctx.terr, block_ids=["S"], block_names=["S"])
        line_v = np.array([[500010.0, 100050.0], [500040.0, 100050.0]])
        self.assertTrue(ctx2.ref.ok(line_v, block).all())
        self.assertFalse(ctx2.ref.ok(T.resample_polyline(line_v, 0.25), block).all())

    def test_bridge_samples_excludes_endpoints(self):
        brg = R.bridge_samples(np.array([0.0, 0.0]), np.array([3.0, 0.0]), step=0.5)
        xs = brg[:, 0]
        self.assertTrue(np.all((xs > 0.0) & (xs < 3.0)))
        self.assertEqual(len(brg), 5)
        self.assertEqual(len(R.bridge_samples(np.array([0.0, 0.0]), np.array([0.4, 0.0]))), 0)

    def test_find_stitches_accepts_6m_and_rejects_hard_violations(self):
        ctx, z, Tt, block = _synth_context()
        lvl = float(ctx.z_at(np.array([[500015.0, 100050.0]]))[0])
        A = np.array([[500010.0, 100050.0], [500020.0, 100050.0]])
        B = np.array([[500026.0, 100050.0], [500036.0, 100050.0]])
        lines = [_line("A", A, lvl), _line("B", B, lvl)]
        st = {}
        acc = R.find_stitches(lines, ctx, st)
        self.assertEqual(len(acc), 1, st)
        self.assertAlmostEqual(acc[0]["gap_m"], 6.0, places=6)

        # support missing in the gap
        ctx2, _, _, _ = _synth_context()
        ri, ci = ctx2.rc(np.array([[500023.0, 100050.0]]))
        ctx2.support[ri, ci] = False
        st2 = {}
        self.assertEqual(len(R.find_stitches(lines, ctx2, st2)), 0)
        self.assertGreater(st2.get("tolak_di_luar_support", 0), 0)

        # exclusion in the gap
        excl = shapely.box(500022, 100040, 500024, 100060)
        ctx3, _, _, _ = _synth_context(exc=[excl])
        st3 = {}
        self.assertEqual(len(R.find_stitches(lines, ctx3, st3)), 0)
        self.assertGreater(st3.get("tolak_eksklusi_atau_blok", 0), 0)

        # 9 m gap is outside the 8 m stitch limit -> no pair at all
        far = [_line("A", A, lvl), _line("B", B + np.array([3.0, 0.0]), lvl)]
        st4 = {}
        self.assertEqual(len(R.find_stitches(far, ctx, st4)), 0)
        self.assertEqual(st4.get("pasangan_ujung_dalam_batas", 0), 0)

        # hairpin: two parallel fragments 2.5 m apart with nearby ends
        H1 = np.array([[500010.0, 100050.0], [500020.0, 100050.0]])
        H2 = np.array([[500022.5, 100050.0], [500012.5, 100050.0]])
        hp = [_line("A", H1, lvl), _line("B", H2, lvl)]
        st5 = {}
        self.assertEqual(len(R.find_stitches(hp, ctx, st5)), 0)
        self.assertGreater(st5.get("tolak_hairpin", 0), 0)

        # different level is rejected
        st6 = {}
        self.assertEqual(len(R.find_stitches([_line("A", A, lvl), _line("B", B, lvl + 2.0)], ctx, st6)), 0)
        self.assertGreater(st6.get("tolak_beda_level", 0), 0)

    def test_apply_stitches_merges_chain_with_bridge(self):
        ctx, z, Tt, block = _synth_context()
        lvl = float(ctx.z_at(np.array([[500015.0, 100050.0]]))[0])
        A = np.array([[500010.0, 100050.0], [500020.0, 100050.0]])
        B = np.array([[500026.0, 100050.0], [500036.0, 100050.0]])
        lines = [_line("A", A, lvl), _line("B", B, lvl)]
        st = {}
        stitches = R.find_stitches(lines, ctx, st)
        out, changed = R.apply_stitches(lines, stitches, ctx)
        self.assertEqual(len(out), 1)
        self.assertEqual(len(changed), 2)
        merged = out[0]
        self.assertEqual(merged["provenance"], "stitched_same_level")
        self.assertEqual(merged["n_parts"], 2)
        self.assertEqual(sorted(merged["source_line_ids"]), ["A", "B"])
        self.assertAlmostEqual(merged["length_m"], 26.0, places=6)
        self.assertEqual(merged["block_id"], "SYNTH")
        self.assertTrue(R.stitched_line_ok(merged, ctx))
        keep, rolled = R.rollback_bad_stitches(out, lines, ctx)
        self.assertEqual(len(rolled), 0)
        self.assertEqual(len(keep), 1)

    def test_rollback_restores_original_when_merged_line_fails_audit(self):
        ctx, z, Tt, block = _synth_context()
        lvl = float(ctx.z_at(np.array([[500015.0, 100050.0]]))[0])
        A = np.array([[500010.0, 100050.0], [500020.0, 100050.0]])
        B = np.array([[500026.0, 100050.0], [500036.0, 100050.0]])
        lines = [_line("A", A, lvl), _line("B", B, lvl)]
        stitches = R.find_stitches(lines, ctx, {})
        out, _ = R.apply_stitches(lines, stitches, ctx)
        # invalidate support underneath the merged line only
        bad = C.TerrainContext(z=ctx.z, support=ctx.support.copy(), slope=ctx.slope, T=Tt,
                               ref=ctx.ref, block_geoms=ctx.block_geoms, bid=ctx.bid, terr=ctx.terr,
                               block_ids=ctx.block_ids, block_names=ctx.block_names)
        ri, ci = bad.rc(np.array([[500033.0, 100050.0]]))
        bad.support[ri, ci] = False
        self.assertFalse(R.stitched_line_ok(out[0], bad))
        keep, rolled = R.rollback_bad_stitches(out, lines, bad)
        self.assertEqual(len(rolled), 1)
        self.assertEqual(sorted(l["line_id"] for l in keep), ["A", "B"])

    def test_apply_fill_clips_validation_and_clearance(self):
        ctx, z, Tt, block = _synth_context(ny=180, nx=180)
        # bounded patch away from the array border, as in the terrace block windows
        comp = np.zeros_like(z, bool)
        comp[5:175, 5:175] = True
        seed_idx = [np.column_stack([np.arange(20, 140, 1.0), np.full(120, 10.0)]),
                    np.column_stack([np.arange(20, 140, 1.0), np.full(120, 45.0)])]
        seed_xy = [T.px_to_xy(Tt, p[:, 0], p[:, 1]) for p in seed_idx]
        phi = np.where(comp, z, np.nan)
        seed_lines = [_line("S1", seed_xy[0], float(np.nanmedian(ctx.z_at(seed_xy[0])))),
                      _line("S2", seed_xy[1], float(np.nanmedian(ctx.z_at(seed_xy[1]))))]
        fs = {}
        added_idx = T.fill_gaps(phi, comp, seed_idx, FIX.RES, R.ROW_MIN, R.ROW_MAX, R.MIN_RUN,
                                rounds=1, stats=fs)
        self.assertGreaterEqual(len(added_idx), 1, fs)
        parts_xy = [T.px_to_xy(Tt, p[:, 0], p[:, 1]) for p in added_idx]
        accepted, rejected = R.apply_fill(parts_xy, 0, seed_lines, ctx, seq0=0)
        self.assertEqual(len(accepted), len(parts_xy))
        for ln in accepted:
            self.assertEqual(ln["provenance"], "gap_fill")
            self.assertGreaterEqual(ln["length_m"], R.MIN_RUN - 1e-6)
            self.assertEqual(ln["block_id"], "SYNTH")
            self.assertEqual(ln["block_name"], "SYNTH_BLOCK")
            base = np.vstack([T.resample_polyline(s, 0.25) for s in seed_xy])
            dmin = float(cKDTree(base).query(T.resample_polyline(ln["xy"], 0.25), k=1)[0].min())
            self.assertGreaterEqual(dmin, R.ROW_MIN - 1e-6)
        # a part running too close to a seed row is rejected
        near = seed_xy[0] + np.array([0.0, 8.0 * 0.5])
        acc2, rej2 = R.apply_fill([near], 0, seed_lines, ctx, seq0=10)
        self.assertEqual(len(acc2), 0)
        self.assertEqual(rej2[0]["reason"], "jarak_lt8")

    def test_place_revision_points_respects_global_spacing_hash(self):
        ctx, z, Tt, block = _synth_context()
        lvl = float(ctx.z_at(np.array([[500015.0, 100050.0]]))[0])
        line = _line("L1", np.array([[500010.0, 100050.0], [500050.0, 100050.0]]), lvl)
        flat = np.array([[500005.0, 100050.0]])
        pts, rejected, n_cand = R.place_revision_points([line], ctx, flat, [], 0)
        self.assertGreaterEqual(len(pts), 4)
        self.assertEqual(n_cand, 5)
        self.assertGreaterEqual(pts[0]["nudge_m"], 0.5)
        xy = np.array([[p["x"], p["y"]] for p in pts] + [flat[0]])
        from scipy.spatial import cKDTree

        tree = cKDTree(np.array([[p["x"], p["y"]] for p in pts]))
        nn = tree.query(np.array([[p["x"], p["y"]] for p in pts]), k=2)[0][:, 1]
        self.assertGreaterEqual(float(nn.min()), R.PLANT - 1e-6)
        for p in pts:
            d_flat = float(np.hypot(p["x"] - flat[0, 0], p["y"] - flat[0, 1]))
            self.assertGreaterEqual(d_flat, R.FLAT - 1e-6)
            self.assertEqual(p["sumber"], "baru_revisi")
            self.assertFalse(p["field_approved"])

        # a line that already owns a point is not re-planted
        owned = [{"point_id": "P0000001", "x": 500011.0, "y": 100050.0, "block_row": 0,
                  "block_id": "SYNTH", "block_name": "SYNTH_BLOCK", "line_id": "L1",
                  "parent_id": "PL1", "chainage_m": 1.0, "nudge_m": 0.0,
                  "line_length_m": 40.0, "E_star": None, "probability": None,
                  "provenance": "frozen"}]
        pts2, rejected2, n2 = R.place_revision_points([line], ctx, flat, owned, 1)
        self.assertEqual(len(pts2), 0)
        self.assertEqual(n2, 0)


class RevisionCliTests(unittest.TestCase):
    def test_cli_revision_on_terrace_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            nx, ny = 280, 280
            FIX.write_dtm(ws / "dtm.tif", nx, ny, 0.22, 0.0)
            _, Tt, bounds = FIX.plane_grid(nx, ny, 0.22, 0.0)
            block = FIX.block_box(bounds)
            FIX.write_features(ws / "blocks.geojson",
                               [(block, {"ID_BLOK": "B001", "BLOK": "BLOCK_A"})])
            base = ws / "teras"
            r = subprocess.run([
                sys.executable, str(ROOT / "scripts/bmp_terrace.py"),
                "--dtm", str(ws / "dtm.tif"), "--blocks", str(ws / "blocks.geojson"),
                "--out", str(base), "--no-synthetic-tests",
            ], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = ws / "revisi"
            r2 = subprocess.run([
                sys.executable, str(ROOT / "scripts/bmp_revision.py"),
                "--dtm", str(ws / "dtm.tif"), "--blocks", str(ws / "blocks.geojson"),
                "--terrace-geojson", str(base / "teras_alignments_EPSG32650.geojson"),
                "--terrace-points-csv", str(base / "titik_teras_EPSG32650.csv"),
                "--out", str(out),
            ], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            for name in ("teras_revisi_EPSG32650.geojson", "teras_revisi.csv",
                         "titik_teras_revisi_EPSG32650.csv",
                         "titik_teras_revisi_EPSG32650.geojson",
                         "titik_gabungan_datar_teras_revisi.csv",
                         "sisa_teras_EPSG32650.tif", "ringkasan_revisi.json"):
                self.assertTrue((out / name).exists(), name)

            before = json.loads((base / "teras_alignments_EPSG32650.geojson").read_text())["features"]
            after = json.loads((out / "teras_revisi_EPSG32650.geojson").read_text())["features"]
            self.assertGreaterEqual(len(after), 1)
            for f in after:
                for x, y in f["geometry"]["coordinates"]:
                    self.assertTrue(bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3])
                self.assertEqual(f["properties"]["field_approved"], False)

            with (out / "titik_teras_revisi_EPSG32650.csv").open(newline="") as h:
                pts = list(csv.DictReader(h))
            self.assertGreater(len(pts), 10)
            xy = np.array([[float(p["x"]), float(p["y"])] for p in pts])
            nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
            self.assertGreaterEqual(float(nn.min()), 8.2 - 1e-3)
            # frozen points survive unchanged
            with (base / "titik_teras_EPSG32650.csv").open(newline="") as h:
                frozen = list(csv.DictReader(h))
            frozen_ids = {p["point_id"] for p in frozen}
            self.assertTrue(frozen_ids.issubset({p["point_id"] for p in pts}))

            s = json.loads((out / "ringkasan_revisi.json").read_text())
            self.assertIn("reparasi", s)
            self.assertEqual(s["parameters"]["plant_m"], 8.2)
            self.assertEqual(s["parameters"]["stitch_max_m"], 8.0)
            self.assertIn("sebelum", s)
            self.assertIn("sesudah", s)

            import rasterio

            with rasterio.open(out / "sisa_teras_EPSG32650.tif") as d:
                arr = d.read(1)
            self.assertEqual(int((arr == 3).sum()), 0)
            self.assertGreater(int(((arr >= 7) & (arr <= 10)).sum()), 0)


if __name__ == "__main__":
    unittest.main()
