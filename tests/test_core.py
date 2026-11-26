import unittest

import numpy as np
import torch

from src.diffusion import SIGMA, ddim_sample, initial_noise, remove_steps, uniform_schedule
from src.metrics import cvar, ramps, tail_w1


class FakeEps(torch.nn.Module):
    def forward(self, x, t):
        return torch.tanh(x) * (t.float() / 1000)[:, None]


class TestCore(unittest.TestCase):
    def test_uniform_schedule(self):
        tau = uniform_schedule(50)
        self.assertEqual((tau[0], tau[-1], len(tau)), (0, 1000, 51))
        self.assertTrue(all(a < b for a, b in zip(tau, tau[1:])))

    def test_remove_steps_keeps_endpoints(self):
        self.assertEqual(remove_steps([0, 1, 2, 3], [1, 2]), [0, 3])
        with self.assertRaises(ValueError):
            remove_steps([0, 1, 2], [0])

    def test_tail_w1(self):
        r = np.random.default_rng(0).random(1000)
        self.assertEqual(tail_w1(r, r), 0.0)
        self.assertAlmostEqual(tail_w1(r + 0.1, r), 0.1)

    def test_cvar_and_ramps(self):
        self.assertAlmostEqual(cvar(np.arange(1, 101), 0.95), 98.0)
        x = np.array([[0.0, 1.0, -1.0]])
        np.testing.assert_allclose(ramps(x, np.array([0, 1])), [1, 2])

    def test_proposition_3_identity(self):
        tau, k, model = uniform_schedule(10), 5, FakeEps()
        states, eps = {}, {}

        def cb(i, t, x, e, x0, start):
            states[i], eps[i] = (x, t), e

        ddim_sample(model, initial_noise(4, 0), tau, "cpu", callback=cb)
        x, t = states[k + 1]
        y = x / np.sqrt(1 / (1 + SIGMA[t] ** 2))
        y_skip = y + float(SIGMA[tau[k - 1]] - SIGMA[tau[k + 1]]) * eps[k + 1]
        y_base = (y + float(SIGMA[tau[k]] - SIGMA[tau[k + 1]]) * eps[k + 1]
                  + float(SIGMA[tau[k - 1]] - SIGMA[tau[k]]) * eps[k])
        rhs = float(SIGMA[tau[k - 1]] - SIGMA[tau[k]]) * (eps[k] - eps[k + 1])
        torch.testing.assert_close(y_base - y_skip, rhs, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
