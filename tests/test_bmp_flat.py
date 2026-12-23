"""Tests for the portable flat/undulating BMP 9.2 m planting-point generator.

Covers the extracted core (degree->percent, triangular lattice, pixel classes,
point-level status) and an end-to-end CLI run on a synthetic DTM + GeoJSON
block/land-use polygons.
"""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import bmp_common as C
from src import bmp_flat as F
from tests import test_bmp_fixtures as FIX

ROOT = Path(__file__).resolve().parents[1]


class FlatGeometryTests(unittest.TestCase):
    def test_geometry_checks_pass_at_9_2_m(self):
        res = F.geometry_checks(9.2)
        self.assertAlmostEqual(res["deg_to_percent"]["15pct_back"], 15.0, places=9)
        self.assertAlmostEqual(res["lattice_nn"]["min_nn"], 9.2, places=9)
        self.assertAlmostEqual(res["lattice_nn"]["max_nn"], 9.2, places=9)
        self.assertEqual(res["boundary_classes"]["15.0"], 6)
        self.assertEqual(res["boundary_classes"]["15.0000001"], 3)
        self.assertEqual(res["boundary_classes"]["40.0"], 3)
        self.assertEqual(res["boundary_classes"]["40.0000001"], 2)

    def test_deg_to_pct(self):
        self.assertAlmostEqual(float(C.deg_to_pct(45.0)), 100.0, places=9)
        self.assertAlmostEqual(float(C.deg_to_pct(0.0)), 0.0, places=9)

    def test_classify_pixels_boundaries_and_gates(self):
        slope = np.full((4, 4), 10.0)
        slope[0, 0] = 15.0
        slope[0, 1] = 15.0000001
        slope[0, 2] = 40.0
        slope[0, 3] = 40.0000001
        slope[1, 0] = 20.0
        dom = np.ones((4, 4), bool)
        support = np.ones((4, 4), bool)
        allowed = np.ones((4, 4), bool)
        allowed[1, 1] = False
        support[2, 0] = False
        cls = F.classify_pixels(slope, support, allowed, dom)
        self.assertEqual(int(cls[0, 0]), 6)
        self.assertEqual(int(cls[0, 1]), 3)
        self.assertEqual(int(cls[0, 2]), 3)
        self.assertEqual(int(cls[0, 3]), 2)
        self.assertEqual(int(cls[1, 0]), 3)
        self.assertEqual(int(cls[1, 1]), 1)
        self.assertEqual(int(cls[2, 0]), 0)
        self.assertEqual(int(cls[3, 3]), 6)

        ev = np.full((4, 4), 0.2)
        cls4 = F.classify_pixels(slope, support, allowed, dom, evidence=ev, theta=0.3)
        self.assertEqual(int(cls4[3, 3]), 4)
        ev[3, 3] = 0.31
        ev[3, 2] = 0.31
        prob = np.full((4, 4), 0.7)
        prob[3, 2] = 0.4
        cls5 = F.classify_pixels(slope, support, allowed, dom, evidence=ev, theta=0.3, prob=prob)
        self.assertEqual(int(cls5[3, 3]), 6)
        self.assertEqual(int(cls5[3, 2]), 5)
        # outside the block domain stays nodata 255
        dom2 = dom.copy()
        dom2[3, 1] = False
        cls6 = F.classify_pixels(slope, support, allowed, dom2)
        self.assertEqual(int(cls6[3, 1]), 255)

    def test_probability_nodata_under_support_raises(self):
        slope = np.full((2, 2), 10.0)
        dom = np.ones((2, 2), bool)
        prob = np.full((2, 2), 0.9)
        prob[0, 0] = -1.0
        with self.assertRaises(ValueError):
            F.classify_pixels(slope, dom, dom, dom, prob=prob, prob_nodata=-1.0)

    def test_lattice_enumeration_spacing_and_exclusion(self):
        nx = ny = 240
        z, T, bounds = FIX.plane_grid(nx, ny, 0.10, 0.0)
        block = FIX.block_box(bounds)
        excl = FIX.block_box((bounds[0] + 40.0, bounds[1] + 0.25,
                              bounds[0] + 50.0, bounds[3] - 0.25))
        from shapely.ops import unary_union

        block_u = unary_union([block])
        pos_u = block_u
        exc_u = unary_union([excl])
        from rasterio.features import rasterize
        from shapely.geometry import mapping

        bid = rasterize([(mapping(block), 1)], out_shape=(ny, nx), transform=T, dtype="uint16")
        pos_mask = rasterize([(mapping(pos_u), 1)], out_shape=(ny, nx), transform=T, dtype="uint8").astype(bool)
        exc_mask = rasterize([(mapping(exc_u), 1)], out_shape=(ny, nx), transform=T, dtype="uint8").astype(bool)
        support = np.ones((ny, nx), bool)
        slope = np.full((ny, nx), 10.0)
        P = F.enumerate_lattice(9.2, block_u, pos_u, exc_u, bid, support, pos_mask, exc_mask,
                                slope, T, ny, nx)
        ret = P["status"] == 6
        self.assertGreater(int(ret.sum()), 100)
        xy = np.column_stack([P["x"][ret], P["y"][ret]])
        from scipy.spatial import cKDTree

        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        self.assertGreaterEqual(float(nn.min()), 9.2 - 1e-6)
        self.assertTrue(np.all(P["block_ok"][ret]))
        self.assertFalse(np.any(P["exc_hit"][ret]))
        # points whose centre falls in the excluded strip are rejected
        self.assertTrue(np.any(P["status"] == 1))
        self.assertFalse(np.any(P["status"][ret] == 1))


class FlatCliTests(unittest.TestCase):
    def _run(self, ws, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts/bmp_flat.py"), *args],
                              capture_output=True, text=True)

    def test_cli_flat_plane_to_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            nx, ny = 400, 400
            z, T, bounds = FIX.write_dtm(ws / "dtm.tif", nx, ny, 0.10, 0.0)
            block = FIX.block_box(bounds)
            FIX.write_features(ws / "blocks.geojson", [(block, {"ID_BLOK": "B001", "BLOK": "BLOCK_A"})])
            excl = FIX.block_box((bounds[0] + 60.0, bounds[1] + 0.25,
                                  bounds[0] + 70.0, bounds[3] - 0.25))
            FIX.write_features(ws / "excluded.geojson", [(excl, {"LANDUSE": "Jalan"})])
            out = ws / "desain"
            r = self._run(ws, "--dtm", str(ws / "dtm.tif"), "--blocks", str(ws / "blocks.geojson"),
                          "--excluded", str(ws / "excluded.geojson"), "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            for name in ("titik_awal_semua.csv", "titik_datar_dipertahankan.csv",
                         "titik_awal_semua_EPSG32650.geojson",
                         "titik_datar_dipertahankan_EPSG32650.geojson",
                         "status_residual_EPSG32650.tif", "akuntansi_residual_per_blok.csv",
                         "ringkasan_desain.json", "uji_sintetik.json"):
                self.assertTrue((out / name).exists(), name)

            with (out / "titik_datar_dipertahankan.csv").open(newline="") as h:
                rows = list(csv.DictReader(h))
            self.assertGreater(len(rows), 100)
            self.assertTrue(all(int(r["status_code"]) == 6 for r in rows))
            self.assertTrue(all(r["field_approved"] == "False" for r in rows))
            xs = np.array([float(r["x"]) for r in rows])
            ys = np.array([float(r["y"]) for r in rows])
            inside_excl = (xs >= bounds[0] + 60.0) & (xs <= bounds[0] + 70.0)
            self.assertFalse(inside_excl.any())
            from scipy.spatial import cKDTree

            xy = np.column_stack([xs, ys])
            nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
            self.assertGreaterEqual(float(nn.min()), 9.2 - 1e-6)

            s = json.loads((out / "ringkasan_desain.json").read_text())
            self.assertAlmostEqual(s["spacing_m"], 9.2)
            self.assertEqual(s["retained_flat"], len(rows))
            self.assertEqual(s["initial_positions"],
                             sum(1 for _ in (out / "titik_awal_semua.csv").open()) - 1)
            self.assertIn("status_counts", s)

            import rasterio

            with rasterio.open(out / "status_residual_EPSG32650.tif") as d:
                arr = d.read(1)
                self.assertEqual(arr.shape, (ny, nx))
                self.assertEqual(d.nodata, 255)
            self.assertEqual(set(np.unique(arr).tolist()) - {255}, {1, 6})

    def test_cli_steep_plane_leaves_terrace_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            nx, ny = 300, 300
            FIX.write_dtm(ws / "dtm.tif", nx, ny, 0.20, 0.0)
            _, T, bounds = FIX.plane_grid(nx, ny, 0.20, 0.0)
            block = FIX.block_box(bounds)
            FIX.write_features(ws / "blocks.geojson", [(block, {"ID_BLOK": "B001", "BLOK": "BLOCK_A"})])
            out = ws / "desain"
            r = self._run(ws, "--dtm", str(ws / "dtm.tif"), "--blocks", str(ws / "blocks.geojson"),
                          "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            s = json.loads((out / "ringkasan_desain.json").read_text())
            self.assertEqual(s["retained_flat"], 0)
            self.assertGreater(s["status_counts"].get("3", 0), 0)
            self.assertGreater(s["terrace_area_left_ungenerated_ha"], 0.0)


if __name__ == "__main__":
    unittest.main()
