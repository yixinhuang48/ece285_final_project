import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.final_eval import load_schedules, paired_bootstrap
from scripts.schedules import control_schedule, make_schedule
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

    def test_paired_bootstrap(self):
        rng = np.random.default_rng(0)
        gen, real = rng.random((200, 5)), rng.random((40, 5))
        days = np.repeat(np.arange(4), 10)
        point, ci = paired_bootstrap(gen, gen, real, days, n_boot=20)
        self.assertEqual((point, ci["windows"], ci["days"]), (0.0, [0.0, 0.0], [0.0, 0.0]))
        point, ci = paired_bootstrap(gen + 1.0, gen, real, days, n_boot=50)
        self.assertGreater(point, 0)
        self.assertGreater(ci["windows"][0], 0)

    def test_load_schedules_rejects_bad_tau(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ramp_aware_S2.json"
            path.write_text(json.dumps(dict(S=2, tau=[0, 500, 1000])))
            self.assertEqual(load_schedules(d)[0]["S"], 2)
            for bad in ([0, 500, 900], [0, 500, 500, 1000], [0, 1000, 1000]):
                path.write_text(json.dumps(dict(S=2, tau=bad)))
                with self.assertRaises(ValueError):
                    load_schedules(d)

    def test_schedule_lambda_zero_is_uniform(self):
        importance = np.linspace(-1, 1, 10)
        for S in (5, 10, 20, 25):
            self.assertEqual(make_schedule(importance, S, 0.0), uniform_schedule(S))
            self.assertEqual(make_schedule(-np.ones(10), S, 1.0), uniform_schedule(S))

    def test_schedule_edge_cases(self):
        first, last = np.eye(10)[0], np.eye(10)[9]
        middle = np.eye(10)[4]
        spike = [0, 1, 2, 3, 1000]
        for importance in (first, last, middle):
            for S in (5, 10, 25):
                for tau in (make_schedule(importance, S, 1.0), control_schedule(S)):
                    self.assertEqual((tau[0], tau[-1], len(tau)), (0, 1000, S + 1))
                    self.assertTrue(all(a < b for a, b in zip(tau, tau[1:])))
        tau = make_schedule([0, 0, 1, 0], 5, 1.0, edges=spike)
        self.assertEqual((len(tau), len(set(tau)), tau[-1]), (6, 6, 1000))


if __name__ == "__main__":
    unittest.main()
