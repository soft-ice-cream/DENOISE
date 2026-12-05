import math
import unittest

import numpy as np
import torch
from torch.nn.functional import softplus

from conv_cp_1d import ConvCP1D, ModelConfig, sure_per_record
from conv_cp_1d.model import (
    BOUNDARIES, MIN_THRESHOLD_MULTIPLIER, POTENTIALS, adjoint, analyze,
    potential_curvature, potential_energy, potential_gradient, row_norms_squared,
)


def explicit_matrices(kernel, n, boundary):
    channels, _, length = kernel.shape
    left = 0 if boundary == "valid" else (length - 1) // 2
    rows = n - length + 1 if boundary == "valid" else n
    matrices = torch.zeros(channels, rows, n, dtype=torch.float64)
    for k in range(channels):
        for row in range(rows):
            for j in range(length):
                column = row + j - left
                if boundary == "circular":
                    column %= n
                if 0 <= column < n:
                    matrices[k, row, column] += kernel[k, 0, j]
    return matrices


def reference_estimator(model, y, sigma):
    boundary = model.config.boundary
    n = len(y)
    prediction = softplus(model.raw_a0) * y
    jacobian = softplus(model.raw_a0) * torch.eye(n, dtype=y.dtype)
    k = 0
    for kernel in model.kernels:
        for h in explicit_matrices(kernel, n, boundary):
            u = h @ y
            tau = sigma * (MIN_THRESHOLD_MULTIPLIER + softplus(model.raw_b[k]))
            gain = softplus(model.raw_alpha[k])
            if model.config.potential == "tanh":
                g = u - tau * torch.tanh(u / tau)
                d = 1 - torch.cosh(u / tau).reciprocal().square()
            else:
                t = (u / tau).square() / 2
                g = u * (1 - torch.exp(-t))
                d = 1 + (2 * t - 1) * torch.exp(-t)
            prediction += gain * (h.T @ g)
            jacobian += gain * (h.T @ torch.diag(d) @ h)
            k += 1
    return prediction, jacobian


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.rng = torch.Generator(device="cpu").manual_seed(17)

    def random_tensor(self, *shape):
        return torch.randn(shape, generator=self.rng, dtype=torch.float64)

    def model(self, boundary="same", potential="tanh"):
        model = ConvCP1D(ModelConfig(((2, 2), (3, 2)), boundary, potential, 7), dtype=torch.float64)
        with torch.no_grad():
            for kernel in model.kernels:
                kernel.copy_(0.6 * self.random_tensor(*kernel.shape))
        return model

    def test_cross_correlation_adjoint_and_row_norms(self):
        n = 6
        y = torch.cat((self.random_tensor(1, 1, n), torch.eye(n, dtype=torch.float64)[[0, -1], None, :]))
        for boundary in BOUNDARIES:
            worst = 0.0
            for length in (1, 3, 4, n):
                with self.subTest(boundary=boundary, length=length):
                    kernel = self.random_tensor(2, 1, length)
                    matrices = explicit_matrices(kernel, n, boundary)
                    z = self.random_tensor(len(y), 2, matrices.shape[1])
                    forward = analyze(y, kernel, boundary)
                    transpose = adjoint(z, kernel, boundary, n)
                    torch.testing.assert_close(forward, torch.einsum("kmi,bi->bkm", matrices, y[:, 0]), atol=1e-11, rtol=1e-11)
                    torch.testing.assert_close(transpose[:, 0], torch.einsum("kmi,bkm->bi", matrices, z), atol=1e-11, rtol=1e-11)
                    left = (forward * z).sum()
                    right = (y * transpose).sum()
                    torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-11)
                    worst = max(worst, abs(float(left - right)))
                    rows = row_norms_squared(kernel, boundary, n).expand_as(matrices[:, :, 0][None])
                    torch.testing.assert_close(rows[0], matrices.square().sum(-1), atol=1e-11, rtol=1e-11)
            print(f"{boundary} max absolute adjoint error {worst:.3e}")

    def test_potential_derivatives_and_tails(self):
        samples = [0, 1e-11, 1e-5, 0.009, 0.011, 0.044, 0.046, 0.3, 1, 5, 24, 50]
        tau = torch.tensor(0.37, dtype=torch.float64)
        for kind in POTENTIALS:
            with self.subTest(potential=kind):
                u = (tau * torch.tensor(samples, dtype=torch.float64)).requires_grad_()
                energy = potential_energy(u, tau, kind)
                autodiff, = torch.autograd.grad(energy.sum(), u, create_graph=True)
                curvature, = torch.autograd.grad(autodiff.sum(), u)
                g, d = potential_gradient(u, tau, kind), potential_curvature(u, tau, kind)
                torch.testing.assert_close(g, autodiff, atol=1e-14, rtol=1e-9)
                torch.testing.assert_close(d, curvature, atol=1e-14, rtol=1e-9)
                torch.testing.assert_close(g, -potential_gradient(-u, tau, kind))
                torch.testing.assert_close(d, potential_curvature(-u, tau, kind))
                torch.testing.assert_close(energy, potential_energy(-u, tau, kind))
                self.assertGreaterEqual(float(d.min()), 0)
                self.assertGreater(float(energy[1]), 0)
                self.assertEqual(float(d[0]), 0)
                expected_offset = -float(tau) if kind == "tanh" else 0.0
                self.assertAlmostEqual(float(g[-1] - u[-1]), expected_offset, places=13)

    def test_jacobian_trace_and_energy(self):
        y = self.random_tensor(7).requires_grad_()
        sigma = 0.28
        for boundary in BOUNDARIES:
            worst_trace = 0.0
            for potential in POTENTIALS:
                with self.subTest(boundary=boundary, potential=potential):
                    model = self.model(boundary, potential)
                    estimate, div = model.forward_with_divergence(y, sigma)
                    j = torch.autograd.functional.jacobian(lambda wave: model(wave, sigma), y)
                    with torch.no_grad():
                        ref_d, ref_j = reference_estimator(model, y, sigma)
                    torch.testing.assert_close(estimate, ref_d, atol=1e-11, rtol=1e-11)
                    torch.testing.assert_close(j, ref_j, atol=1e-9, rtol=1e-9)
                    torch.testing.assert_close(j, j.T, atol=1e-11, rtol=1e-11)
                    self.assertGreaterEqual(torch.linalg.eigvalsh(j)[0].item(), model.a0.item() - 1e-10)
                    torch.testing.assert_close(div, j.trace(), atol=1e-9, rtol=1e-9)
                    worst_trace = max(worst_trace, abs(float(div - j.trace())))
                    energy_grad, = torch.autograd.grad(model.energy(y, sigma), y)
                    torch.testing.assert_close(estimate, energy_grad, atol=1e-11, rtol=1e-11)
                    relative_errors = []
                    for h in (1e-4, 1e-5, 1e-6):
                        eye = torch.eye(len(y), dtype=y.dtype)
                        with torch.no_grad():
                            central = (model(y + h * eye, sigma) - model(y - h * eye, sigma)).T / (2 * h)
                        relative_errors.append(float((central - j).norm() / j.norm()))
                    self.assertLess(min(relative_errors), 1e-6, relative_errors)
            print(f"{boundary} max absolute divergence-versus-AD error {worst_trace:.3e}")

    def test_sure_parameter_directional_derivatives(self):
        y = torch.tensor([-1.0, 0.3, 0.1, -0.21, 1.5, 0.6, -0.8], dtype=torch.float64)
        sigma = 0.4
        for potential in POTENTIALS:
            model = self.model(potential=potential)
            d, div = model.forward_with_divergence(y, sigma)
            loss = sure_per_record(d, y, div, sigma)
            for name, param in model.named_parameters():
                with self.subTest(potential=potential, parameter=name):
                    grad, = torch.autograd.grad(loss, param, retain_graph=True)
                    direction = self.random_tensor(*param.shape)
                    direction /= direction.norm()
                    measured = (grad * direction).sum()
                    h = 1e-5
                    with torch.no_grad():
                        original = param.clone()
                        totals = []
                        for sign in (1, -1):
                            param.copy_(original + sign * h * direction)
                            d_ref, j_ref = reference_estimator(model, y, sigma)
                            totals.append((d_ref - y).square().sum() + sigma**2 * (2 * j_ref.trace() - len(y)))
                        param.copy_(original)
                    expected = (totals[0] - totals[1]) / (2 * h)
                    torch.testing.assert_close(measured, expected, atol=1e-7, rtol=1e-5)
                    # Rebuild the graph after the in-place finite-difference perturbation.
                    d, div = model.forward_with_divergence(y, sigma)
                    loss = sure_per_record(d, y, div, sigma)

    def test_batches_scale_equivariance_and_baseline_sure(self):
        y = self.random_tensor(3, 7)
        sigma = torch.tensor([0.4, 0.25, 0.6], dtype=y.dtype)
        for boundary in BOUNDARIES:
            model = self.model(boundary)
            prediction, div = model.forward_with_divergence(y, sigma)
            sure = sure_per_record(prediction, y, div, sigma)
            for i in range(len(y)):
                d, trace = model.forward_with_divergence(y[i], sigma[i])
                self.assertEqual(trace.ndim, 0)
                torch.testing.assert_close(d, prediction[i])
                torch.testing.assert_close(trace, div[i])
                torch.testing.assert_close(sure_per_record(d, y[i], trace, sigma[i]), sure[i])
            scaled, div_scaled = model.forward_with_divergence(3.6 * y, 3.6 * sigma)
            torch.testing.assert_close(scaled, 3.6 * prediction)
            torch.testing.assert_close(div_scaled, div)
        n = y.shape[-1]
        torch.testing.assert_close(sure_per_record(y, y, y.new_full((3,), n), sigma), n * sigma.square())
        a = 0.42
        expected = (1 - a)**2 * y.square().sum(-1) + (2 * a - 1) * n * sigma.square()
        torch.testing.assert_close(sure_per_record(a * y, y, y.new_full((3,), a * n), sigma), expected)

    def test_tanh_linear_limit_and_circular_equivariance(self):
        y = self.random_tensor(7)
        model = self.model("circular")
        d, div = model.forward_with_divergence(y, 0.4)
        shifted, div_shifted = model.forward_with_divergence(y.roll(2), 0.4)
        torch.testing.assert_close(shifted, d.roll(2))
        torch.testing.assert_close(div_shifted, div)
        u = torch.tensor([-2, -0.03, 0, 0.01, 3], dtype=torch.float64)
        errors = []
        for tau in (1e-1, 1e-4, 1e-8):
            value = torch.tensor(tau, dtype=u.dtype)
            shrinkage = potential_gradient(u, value, "tanh")
            errors.append((shrinkage - u).abs().max().item())
            self.assertEqual(potential_curvature(u, value, "tanh")[2].item(), 0.0)
        self.assertTrue(errors[0] > errors[1] > errors[2])
        self.assertLessEqual(errors[2], 1.01e-8)
        with torch.no_grad():
            linear = model.a0 * y
            i = 0
            for kernel in model.kernels:
                for h in explicit_matrices(kernel, len(y), "circular"):
                    linear += softplus(model.raw_alpha[i]) * (h.T @ h @ y)
                    i += 1
            torch.testing.assert_close(model(y, 1e-9), linear, atol=1e-8, rtol=0)

    def test_initialization_and_bad_inputs(self):
        config = ModelConfig(((4, 5), (1, 1)), "valid", reference_length=6)
        model = ConvCP1D(config, dtype=torch.float64, seed=12)
        kernel = model.kernels[0][:, 0]
        torch.testing.assert_close(kernel[0], torch.full((4,), 0.5, dtype=kernel.dtype))
        torch.testing.assert_close(kernel[:4] @ kernel[:4].T, torch.eye(4, dtype=kernel.dtype))
        torch.testing.assert_close(kernel.norm(dim=-1), torch.ones(5, dtype=kernel.dtype))
        self.assertAlmostEqual(float(model.a0), 0.05)
        b = MIN_THRESHOLD_MULTIPLIER + softplus(model.raw_b)
        torch.testing.assert_close(b, b.new_full(b.shape, math.sqrt(2 * math.log(6))))
        self.assertTrue(torch.all(model(torch.ones(6, dtype=kernel.dtype), 0.1) > model.a0))
        good = torch.ones(6, dtype=torch.float64)
        for y, sigma in (
            (good[:2], 1), (good[:0], 1), (good.reshape(1, 1, 6), 1),
            (torch.full_like(good, torch.nan), 1), (good, 0), (good, -1), (good, np.nan),
            (good, 1j), (good, [1, 2]), (good.float(), 1),
        ):
            with self.subTest(shape=y.shape, sigma=sigma), self.assertRaises(ValueError):
                model(y, sigma)


if __name__ == "__main__":
    unittest.main()
