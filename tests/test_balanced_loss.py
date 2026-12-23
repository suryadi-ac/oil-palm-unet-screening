import unittest
import torch
from src.model import loss_fn
from src.revision_experiments import balanced_loss


class BalancedTests(unittest.TestCase):
    def test_unit_weight_matches_the_plain_loss(self):
        torch.manual_seed(1)
        z = torch.randn(2, 1, 8, 8)
        y = torch.randint(0, 2, z.shape).float()
        m = torch.ones_like(y)
        self.assertTrue(torch.allclose(balanced_loss(z, y, m, 1), loss_fn(z, y, m)))

    def test_ignored_gradient(self):
        z = torch.zeros(1, 1, 4, 4, requires_grad=True)
        y = torch.zeros_like(z)
        m = torch.ones_like(z)
        m[:, :, 0] = 0
        balanced_loss(z, y, m, 7).backward()
        self.assertEqual(float(z.grad[:, :, 0].abs().sum()), 0)

    def test_negative_weight_scales_only_negative_pixels(self):
        z = torch.ones(1, 1, 4, 4)
        y = torch.zeros_like(z)
        y[:, :, :2] = 1.0
        m = torch.ones_like(z)
        self.assertGreater(float(balanced_loss(z, y, m, 7)), float(balanced_loss(z, y, m, 1)))

    def test_nonfinite_negative_weight_propagates_as_nonfinite_loss(self):
        z = torch.zeros(1, 1, 4, 4)
        y = torch.zeros_like(z)
        m = torch.ones_like(z)
        self.assertFalse(bool(torch.isfinite(balanced_loss(z, y, m, float("nan")))))


if __name__ == "__main__":
    unittest.main()
