import unittest

import numpy as np

from autofocus import GRID, cuts, estimate, half_energy, metrics, modes, objective, strips
from experiment import MIDDLE, PAIR, centered, chord_departure, interpolants, local_axes
from gnss import C, DATA, L1, solve, velocity
from run import pair_score
from sar import backproject, compress, oversample, simulate


class InterpolationTest(unittest.TestCase):
    def test_midpoint_from_endpoint_velocities(self):
        sol = {"t": np.arange(5)*.4, "gps": np.array([[6e6, i, 0.] for i in range(5)]),
               "gps_v": np.array([[0., 2.5, i] for i in range(5)])}
        # 航向沿 y 轴，横航向为 z 轴。横向速度增量为 1 m/s。
        expected = .4/8*480/np.hypot(480, 150)
        np.testing.assert_allclose(chord_departure(sol["t"], sol["gps"], sol["gps_v"]), expected)

    def test_doppler_with_satellite_motion_and_clock_drift(self):
        t = np.arange(5)*0.4
        origin = 2e7*np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
        vs = 1000*np.roll(origin/2e7, 1, axis=1)
        sat = origin+t[:, None, None]*vs
        v = np.array([16., -3., 0.5])
        pos = t[:, None]*v
        d = pos[:, None]-sat
        e = d/np.linalg.norm(d, axis=-1, keepdims=True)
        drift = np.arange(5)/20
        rate = ((v-vs)*e).sum(axis=-1)+4.5-drift
        result = velocity(t, pos, sat, -L1/C*rate, t[:, None]*drift, np.ones_like(rate))
        np.testing.assert_allclose(result, np.tile(v, (len(t), 1)), atol=1e-7)

    def test_same_nodes_and_measured_slopes(self):
        t = np.arange(5.)
        p = np.column_stack([t, t**2, t**3])
        v = np.column_stack([np.ones_like(t), 2*t, 3*t**2])
        paths = interpolants({"t": t, "gps": p, "gps_v": v}, np.eye(3))
        for f in paths.values():
            np.testing.assert_allclose(f(t), p-p.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(paths["velocity"](t, 1), v)
        self.assertAlmostEqual(paths["velocity"](0.5)[2]+p[:, 2].mean(), 0.125)
        self.assertAlmostEqual(paths["linear"](0.5)[2]+p[:, 2].mean(), 0.5)

    @unittest.skipUnless((DATA/"flight.obs").exists(), "需要 GNSS 样本")
    def test_real_intermediate_epochs(self):
        ref, sparse = solve(), solve(stride=2)
        np.testing.assert_array_equal(sparse["t"], ref["t"][::2])
        rot = local_axes(ref["gal"])
        paths = interpolants(sparse, rot)
        t = ref["t"][1::2]-ref["t"][0]
        p = ref["gal"]
        curve = (p[1::2]-(p[2::2]+p[:-1:2])/2) @ rot.T

        def rms(path):
            return np.sqrt(np.mean(np.sum((path(t)-paths["linear"](t)-curve)**2, axis=1)))

        self.assertLess(rms(paths["velocity"]), rms(paths["linear"]))

    @unittest.skipUnless((DATA/"flight.obs").exists(), "需要 GNSS 样本")
    def test_crossed_trajectories_on_same_echo(self):
        ref = solve()
        axes = local_axes(ref["gal"])
        truth = centered(interpolants(ref, axes, "gal")["spline"], MIDDLE)
        paths = interpolants(solve(stride=2), axes)
        line, speed = [centered(paths[k], MIDDLE) for k in ("linear", "velocity")]
        rc = oversample(compress(simulate(truth, PAIR, seed=MIDDLE)))
        x = np.arange(-1800, 1801)/100
        for gate in (line, speed):
            for phase, expected in ((line, 0), (speed, 1)):
                cut = abs(backproject(rc, gate, x, 0., phase_pos=phase))
                self.assertEqual(pair_score(x, cut)[2], expected)


class AutofocusTest(unittest.TestCase):
    def test_fixed_profile_and_minimum_width(self):
        self.assertEqual(half_energy(np.array([1., 1., 4., 1., 1.])), (2, 3))
        with self.assertRaises(ValueError):
            half_energy(np.zeros(3))
        img = np.zeros((6, len(GRID)))
        a, b = strips(GRID)
        col = np.argmax(b)
        img[:, a] = 10
        img[:, col] = 1
        other = img.copy()
        other[2, col] = 5
        other[:, col+1] = 100
        rows = list(cuts({"spline": img, "focused": other}))
        np.testing.assert_allclose([r[1] for r in rows], GRID[col])
        np.testing.assert_allclose([r[-1] for r in rows], [0.6, 0.2])

    def test_spatial_split(self):
        a, b = strips(GRID)
        self.assertEqual((a.sum(), b.sum()), (180, 180))
        self.assertGreater(np.min(abs(GRID[a, None]-GRID[b])), 2)

    def test_gradient_and_excluded_drift(self):
        rng = np.random.default_rng(4)
        b = rng.normal(size=(80, 25))+1j*rng.normal(size=(80, 25))
        p = rng.normal(size=80)
        d = rng.normal(size=80)*1e-6
        slope = (objective(p+d, b)[0]-objective(p-d, b)[0])/2
        self.assertAlmostEqual(slope*1e6, (objective(p, b)[1] @ d)*1e6, places=7)
        a = modes(80, 32)
        np.testing.assert_allclose(a.sum(axis=0), 0., atol=1e-11)
        np.testing.assert_allclose(np.arange(80) @ a, 0., atol=1e-11)
        with self.assertRaisesRegex(ValueError, "有效回波"):
            objective(p, b*0)

    def test_phase_recovery_on_point_target(self):
        d = modes(80, 32)
        error = d[:, 0]*1.3+d[:, 4]*0.35
        basis = np.fft.fft(np.eye(80))
        corrupted = np.exp(-1j*error[:, None])*basis
        c = estimate(corrupted)
        before = corrupted.sum(axis=0)
        after = np.exp(1j*(d @ c)) @ corrupted
        self.assertLess(metrics(after)[0], metrics(before)[0])
        self.assertGreater(np.mean(np.cos(d @ c-error)), 0.99)
