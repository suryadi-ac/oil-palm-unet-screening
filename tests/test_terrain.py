import unittest
import numpy as np
from src import terrain


class TerrainTests(unittest.TestCase):
    def test_planar_terrain_and_missing_support(self):
        z = np.tile(np.arange(200, dtype="float32") * 0.05, (200, 1))
        observed = np.ones(z.shape, bool)
        observed[100, 100] = False
        f, valid = terrain.terrain_features(z, observed, 0.5, [1, 2, 4])
        self.assertFalse(valid[100, 100])
        self.assertFalse(valid[100, 108])
        self.assertTrue(valid[50, 50])
        self.assertAlmostEqual(float(f[1, 50, 50]), float(np.rad2deg(np.arctan(0.1))), places=4)
        self.assertTrue(np.isfinite(f[:, valid]).all())
        self.assertTrue(((f[4, valid] >= 0) & (f[4, valid] <= 1)).all())

    def test_output_layout_and_feature_order(self):
        z = np.zeros((64, 64), "float32")
        f, valid = terrain.terrain_features(z, np.ones(z.shape, bool), 1.0, [1, 2])
        self.assertEqual(f.shape, (5, 64, 64))
        self.assertEqual(f.dtype, np.float32)
        self.assertTrue(valid.shape == z.shape)


if __name__ == "__main__":
    unittest.main()
