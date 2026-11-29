"""Synthetic algebra tests only: zero Stage Actor/data/native/optimizer calls."""
import unittest
import torch
from numerics import basis, construct, fixed_radii, solve_once, Infeasible


class NumericsTests(unittest.TestCase):
    def setUp(self):
        self.old = torch.tensor([[-8., 0.], [8., 0.]], dtype=torch.float64)
        self.centers = torch.tensor([[0., 0.], [.4, 0.], [1., .2]], dtype=torch.float64)
        self.residual = torch.tensor([[.12, -.08], [.08, .03], [-.03, .09]], dtype=torch.float64)

    def test_complementary_ablation_and_interpolation(self):
        baseline, candidate = fixed_radii(self.old, self.centers)
        self.assertTrue(torch.equal(basis(self.centers, self.centers, baseline.double()),
                                    torch.eye(3, dtype=torch.float64)))
        radii, weights, info = construct(self.old, self.centers, self.residual)
        self.assertTrue(torch.equal(candidate, radii))
        self.assertGreater(info['off_diagonal_nonzero'], 0)
        self.assertGreater(info['matrix_asymmetry_max'], 0)
        self.assertFalse(basis(self.old, self.centers, radii.double()).any())
        prediction = basis(self.centers, self.centers, radii.double()) @ weights
        self.assertLess(float((prediction - self.residual).abs().max()), 1e-12)
        # Synthetic execution check, independent of the interpolation tolerance.
        self.assertTrue(torch.equal(prediction.clamp(-1, 1).float().view(torch.int32),
                                    self.residual.clamp(-1, 1).float().view(torch.int32)))

    def test_conflicting_collocated_centers_rejected_without_rescue(self):
        centers = self.centers.clone(); centers[1] = centers[0]
        with self.assertRaises(Infeasible):
            construct(self.old, centers, self.residual)

    def test_singular_and_ill_conditioned_systems_rejected(self):
        for matrix in [torch.ones(3, 3, dtype=torch.float64),
                       torch.diag(torch.tensor([1., 1., 1e-10], dtype=torch.float64))]:
            with self.assertRaises(Infeasible):
                solve_once(matrix, self.residual)

    def test_protected_center_collision_rejected(self):
        with self.assertRaises(Infeasible):
            construct(self.centers[:1], self.centers, self.residual)

    def test_nonfinite_and_wrong_precision_rejected(self):
        bad = self.residual.clone(); bad[0, 0] = float('nan')
        with self.assertRaises(Infeasible):
            solve_once(torch.eye(3, dtype=torch.float64), bad)
        with self.assertRaises(Infeasible):
            fixed_radii(self.old.float(), self.centers)

    def test_guard_can_cancel_before_solve(self):
        calls = []
        def cancelled():
            calls.append(1)
            raise TimeoutError('fixed action deadline')
        with self.assertRaises(TimeoutError):
            construct(self.old, self.centers, self.residual, cancelled)
        self.assertEqual(len(calls), 1)

    def test_inactive_branch_preserves_signed_zero(self):
        base = torch.tensor([[-0., 0.]], dtype=torch.float64)
        phi = basis(self.old[:1], self.centers, torch.ones(3, dtype=torch.float64))
        value = torch.where((phi != 0).any(-1)[:, None], base + phi @ self.residual, base)
        self.assertTrue(torch.equal(value.view(torch.int64), base.view(torch.int64)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    unittest.main()
