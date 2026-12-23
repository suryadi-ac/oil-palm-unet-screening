"""Tests for the portable deterministic terrace alignment generator (BMP 8-12 m rows, 8.2 m points)."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from shapely.ops import unary_union

from src import bmp_terrace as T
from tests import test_bmp_fixtures as FIX

ROOT = Path(__file__).resolve().parents[1]


class TerraceCoreTests(unittest.TestCase):
    def test_ported_synthetic_suite_passes(self):
        res = T.run_synthetic_tests()
        self.assertTrue(res["_all_passed"])
        self.assertGreaterEqual(res["marching_22pct_plane"]["rows"], 5)
        # the source fixture only asserts a monotone repair of a 30 m seed gap
        self.assertGreaterEqual(res["gap_fill"]["rows_added"], 1)
        self.assertLess(res["gap_fill"]["cells_beyond_12m_after"],
                        res["gap_fill"]["cells_beyond_12m_before"])
        self.assertEqual(res["exclusion_clip"]["vertices_inside_hole"], 0)
        self.assertEqual(res["pair_kind_clearance"]["per_kind_check_rejects_9m_flat_pair"], True)

    def test_constants_match_bmp_rules(self):
        self.assertEqual((T.FLAT_SPACING, T.PLANT_SPACING), (9.2, 8.2))
        self.assertEqual((T.MIN_ROW_SPACING, T.MAX_ROW_SPACING, T.TARGET_SPACING), (8.0, 12.0, 10.0))
        self.assertEqual(T.TRANSITION_SPACING, 9.2)
        self.assertEqual(T.required_spacing("flat", "flat"), 9.2)
        self.assertEqual(T.required_spacing("terrace", "terrace"), 8.2)
        self.assertEqual(T.required_spacing("flat", "terrace"), 9.2)

    def test_gradient_components_axes(self):
        z, _, _ = FIX.plane_grid(120, 120, 0.20, 0.30)
        gx, gy = T.gradient_components(z, FIX.RES)
        # plane_grid stores float32, so gradient precision is ~1e-6
        self.assertAlmostEqual(float(gx[60, 60]), 0.20, places=4)
        self.assertAlmostEqual(float(gy[60, 60]), 0.30, places=4)

    def test_place_points_chord_not_chainage(self):
        th = np.linspace(0, np.deg2rad(150), 400)
        arc = np.column_stack([20.0 * np.cos(th), 20.0 * np.sin(th)])
        pts, arcs = T.place_points_on_line(arc, T.PLANT_SPACING)
        chords = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        self.assertGreaterEqual(float(chords.min()), T.PLANT_SPACING - 1e-6)
        self.assertTrue(np.all(np.diff(arcs) > 0))

    def test_spatial_hash_pair_rules(self):
        sh = T.SpatialHash(T.PLANT_SPACING, T.FLAT_SPACING)
        sh.add(8.5, 0.0, "terrace", 10)
        sh.add(9.0, 0.0, "flat", 11)
        ok, _ = sh.clearance_ok(0.0, 0.0, "terrace")
        self.assertFalse(ok)
        sh2 = T.SpatialHash(T.PLANT_SPACING, T.FLAT_SPACING)
        sh2.add(8.5, 0.0, "terrace", 10)
        self.assertTrue(sh2.clearance_ok(0.0, 0.0, "terrace")[0])


class TerraceModuleTests(unittest.TestCase):
    def _scene(self):
        from rasterio.features import rasterize
        from rasterio.transform import Affine
        from shapely.geometry import mapping, box
        from rasterio.features import rasterize as rz

        nx, ny = 280, 280
        z, _, bounds = FIX.plane_grid(nx, ny, 0.22, 0.0)
        Tt = Affine(FIX.RES, 0, FIX.ORIGIN_X, 0, -FIX.RES, FIX.ORIGIN_Y + ny * FIX.RES)
        block = FIX.block_box(bounds)
        geom = [block]
        bid = rz([(mapping(block), 1)], out_shape=(ny, nx), transform=Tt, dtype="uint16")
        pos = rz([(mapping(block), 1)], out_shape=(ny, nx), transform=Tt, dtype="uint8").astype(bool)
        exc = np.zeros((ny, nx), bool)
        return z, Tt, geom, bid, pos, exc, xy_bounds(bounds)

    def test_module_generates_rows_and_points_on_22pct_plane(self):
        from src import bmp_common as C

        z, Tt, geom, bid, pos, exc, bounds = self._scene()
        ctx = C.TerrainContext(
            z=z, support=np.ones_like(z, bool), slope=np.full_like(z, 22.0),
            T=Tt, ref=T.ExactRef(geom, []), block_geoms=geom, bid=bid,
            terr=(bid > 0), block_ids=["B001"], block_names=["BLOCK_A"],
        )
        out = T.generate_proposal(ctx, None, min_comp_px=100)
        lines = out["lines"]
        self.assertGreaterEqual(len(lines), 4)
        for ln in lines:
            self.assertGreaterEqual(ln["length_m"], T.MIN_RUN_LEN - 1e-6)
            ok = ctx.ref.ok(ln["xy"], geom[0])
            self.assertTrue(ok.all())
        pts = out["terr_pts"]
        self.assertGreater(len(pts), 20)
        xy = np.array([[p["x"], p["y"]] for p in pts])
        from scipy.spatial import cKDTree

        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        self.assertGreaterEqual(float(nn.min()), T.PLANT_SPACING - 1e-6)
        self.assertTrue(all(p["field_approved"] is False for p in pts))
        # row spacing measured across adjacent rows stays in the BMP 8-12 m band
        # (_row_gaps works on contour index space, so measure the map coordinates here)
        rows = sorted(lines, key=lambda l: float(l["xy"][:, 0].mean()))
        gaps = []
        for a, b in zip(rows, rows[1:]):
            pa = T.resample_polyline(a["xy"], 2.0)
            pb = T.resample_polyline(b["xy"], 2.0)
            gaps.append(float(cKDTree(pb).query(pa, k=1)[0].min()))
        gaps = np.array(gaps)
        self.assertGreaterEqual(float(gaps.min()), T.MIN_ROW_SPACING - 1e-6)
        self.assertLessEqual(float(gaps.max()), T.MAX_ROW_SPACING + 1e-6)

    def test_partition_replaces_terrace_class(self):
        cls_old = np.full((60, 60), 6, dtype="uint8")
        terr = np.zeros((60, 60), bool)
        terr[2:58, 2:58] = True
        cls_old[terr] = 3
        from rasterio.transform import Affine

        Tt = Affine(0.5, 0, 0.0, 0, -0.5, 10.0)
        lines = [{"xy": np.array([[2.0, 8.0], [3.0, 8.5]], dtype=float), "block_row": 0}]
        cls_new, D, counts = T.partition_terrace(cls_old, terr, lines, Tt, 0.5)
        self.assertEqual(int((cls_new == 3).sum()), 0)
        self.assertEqual(sum(counts.values()), int(terr.sum()))
        self.assertEqual(int((cls_new == 6).sum()), int((cls_old == 6).sum()))
        self.assertGreater(counts[7], 0)


def xy_bounds(b):
    return b


class TerraceCliTests(unittest.TestCase):
    def test_cli_end_to_end_plane(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            nx, ny = 280, 280
            FIX.write_dtm(ws / "dtm.tif", nx, ny, 0.22, 0.0)
            _, Tt, bounds = FIX.plane_grid(nx, ny, 0.22, 0.0)
            block = FIX.block_box(bounds)
            FIX.write_features(ws / "blocks.geojson", [(block, {"ID_BLOK": "B001", "BLOK": "BLOCK_A"})])
            out = ws / "teras"
            r = subprocess.run([
                sys.executable, str(ROOT / "scripts/bmp_terrace.py"),
                "--dtm", str(ws / "dtm.tif"), "--blocks", str(ws / "blocks.geojson"),
                "--out", str(out), "--no-synthetic-tests",
            ], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            for name in ("teras_alignments_EPSG32650.geojson", "teras_alignments.csv",
                         "titik_teras_EPSG32650.csv", "titik_teras_EPSG32650.geojson",
                         "titik_gabungan_datar_teras.csv", "status_teras_EPSG32650.tif",
                         "akuntansi_teras_per_blok.csv", "ringkasan_teras.json"):
                self.assertTrue((out / name).exists(), name)
            feats = json.loads((out / "teras_alignments_EPSG32650.geojson").read_text())["features"]
            self.assertGreater(len(feats), 0)
            self.assertTrue(all(f["geometry"]["type"] == "LineString" for f in feats))
            self.assertTrue(all(f["properties"]["field_approved"] is False for f in feats))
            with (out / "titik_teras_EPSG32650.csv").open(newline="") as h:
                pts = list(csv.DictReader(h))
            self.assertGreater(len(pts), 10)
            self.assertTrue(all(p["design_source"] == "DETERMINISTIC_TERRAIN_BMP_PROPOSAL" for p in pts))

            import rasterio

            with rasterio.open(out / "status_teras_EPSG32650.tif") as d:
                arr = d.read(1)
            self.assertEqual(int((arr == 3).sum()), 0)
            self.assertGreater(int(((arr >= 7) & (arr <= 10)).sum()), 0)

            s = json.loads((out / "ringkasan_teras.json").read_text())
            self.assertEqual(s["parameters"]["plant_m"], 8.2)
            self.assertEqual(s["parameters"]["row_min_m"], 8.0)
            self.assertEqual(s["point_spacing"]["violations_total"], 0)
            self.assertEqual(s["terrace_partition_px"].get("3", 0), 0)

    def test_cli_excluded_hole_is_clipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            nx, ny = 280, 280
            FIX.write_dtm(ws / "dtm.tif", nx, ny, 0.22, 0.0)
            _, Tt, bounds = FIX.plane_grid(nx, ny, 0.22, 0.0)
            block = FIX.block_box(bounds)
            FIX.write_features(ws / "blocks.geojson", [(block, {"ID_BLOK": "B001", "BLOK": "BLOCK_A"})])
            from shapely.geometry import box as sbox

            excl = sbox(bounds[0] + 60.0, bounds[1] + 0.25, bounds[0] + 72.0, bounds[3] - 0.25)
            FIX.write_features(ws / "excluded.geojson", [(excl, {"LANDUSE": "Jalan"})])
            out = ws / "teras"
            r = subprocess.run([
                sys.executable, str(ROOT / "scripts/bmp_terrace.py"),
                "--dtm", str(ws / "dtm.tif"), "--blocks", str(ws / "blocks.geojson"),
                "--excluded", str(ws / "excluded.geojson"), "--out", str(out),
                "--no-synthetic-tests",
            ], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with (out / "titik_teras_EPSG32650.csv").open(newline="") as h:
                pts = list(csv.DictReader(h))
            self.assertGreater(len(pts), 10)
            xs = np.array([float(p["x"]) for p in pts])
            self.assertFalse(((xs > bounds[0] + 60.0) & (xs < bounds[0] + 72.0)).any())
            feats = json.loads((out / "teras_alignments_EPSG32650.geojson").read_text())["features"]
            for f in feats:
                for x, y in f["geometry"]["coordinates"]:
                    hit = (bounds[0] + 60.0 < x < bounds[0] + 72.0)
                    self.assertFalse(hit, (x, y))


if __name__ == "__main__":
    unittest.main()
