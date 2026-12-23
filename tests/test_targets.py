import unittest
import numpy as np
from src import targets


class LabelTests(unittest.TestCase):
    def test_reference_groups_unknown_and_conflict(self):
        self.assertEqual(targets.group_target("Areal Dapat Ditanam"), 1)
        self.assertEqual(targets.group_target("Areal Tidak Dapat Ditanam"), 0)
        self.assertEqual(targets.group_target("belum dinilai"), -1)
        p = np.array([[1, 1, 0]], bool)
        n = np.array([[0, 1, 1]], bool)
        v = np.array([[1, 1, 0]], bool)
        np.testing.assert_array_equal(targets.combine_targets(p, n, v), [[1, -1, -1]])


if __name__ == "__main__":
    unittest.main()
