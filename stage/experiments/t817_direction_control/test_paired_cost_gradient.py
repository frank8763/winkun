"""Exact degree-five quadrature and invariances. No trajectories or learned weights."""
import itertools
import math
import unittest
import torch
from paired_cost_gradient import paired_location_gradient as grad


class PairAlgebra(unittest.TestCase):
    def setUp(self):
        # Three standard-normal nodes per axis integrate polynomials up to degree five.
        nodes = [-math.sqrt(3.), 0., math.sqrt(3.)]
        probs = [1./6, 2./3, 1./6]
        configs = list(itertools.product(range(3), repeat=4))
        self.weights = torch.tensor([math.prod(probs[i] for i in c) for c in configs], dtype=torch.float64)
        noise = torch.tensor([[nodes[i] for i in c] for c in configs], dtype=torch.float64).view(-1, 2, 2)
        self.mu = torch.tensor([0.3, -0.2], dtype=torch.float64)
        self.sd = torch.tensor([0.4, 0.15], dtype=torch.float64).expand(len(configs), -1)
        self.z = (self.mu + noise * self.sd[:, None, :]).requires_grad_()
        self.c = self.z.square().sum(-1) + self.z[..., 0] * self.z[..., 1]
        self.target = 2 * self.mu + self.mu.flip(0)

    def verify(self, g):
        self.assertFalse(g.requires_grad)
        torch.testing.assert_close(self.weights @ g, self.target, atol=1e-12, rtol=0)

    def test_constant_offsets_and_exchange(self):
        plain = grad(self.z, self.sd, self.c)
        self.verify(plain)
        constant = torch.full_like(self.c, 7.125)
        shifted = grad(self.z, self.sd, self.c, predicted_cost=constant, predicted_dz=torch.zeros_like(self.z))
        torch.testing.assert_close(plain, shifted, atol=1e-12, rtol=0)
        torch.testing.assert_close(plain, grad(self.z.flip(1), self.sd, self.c.flip(1)))

    def test_misspecified_predictor_needs_correction(self):
        # A predictor pointing in the opposite direction. Subtraction alone biases the mean.
        prediction = -3 * self.c + self.z[..., 0] - 0.5
        dz, = torch.autograd.grad(prediction.sum(), (self.z,))
        corrected = grad(self.z, self.sd, self.c, predicted_cost=prediction, predicted_dz=dz)
        self.verify(corrected)
        wrong = grad(self.z, self.sd, self.c - prediction)
        self.assertGreater(float((self.weights @ wrong - self.target).norm()), 0.1)
        plain = grad(self.z, self.sd, self.c)
        def var(v):
            return float(self.weights @ (v - self.target).square().sum(-1))
        self.assertGreater(var(corrected), var(plain))

    def test_exact_linear_control_variate(self):
        slope = torch.tensor([0.65, -0.8], dtype=self.z.dtype)
        linear = self.z @ slope
        g = grad(self.z, self.sd, linear, predicted_cost=linear + 1., predicted_dz=slope.expand_as(self.z))
        torch.testing.assert_close(g, slope.expand_as(g), atol=1e-12, rtol=0)

    def test_reject_incomplete_or_invalid_pairs(self):
        for bad in (self.sd * 0, self.sd * float('nan'), self.sd[:1]):
            with self.assertRaises(ValueError):
                grad(self.z, bad, self.c)
        with self.assertRaises(ValueError):
            grad(self.z, self.sd, self.c, predicted_cost=self.c)


if __name__ == '__main__':
    unittest.main(verbosity=2)

