import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiment import estimate_bow, estimate_speed, point_case, range_stats, scatterers, sensitivity, tracks
from gnss import C, DATA, fix, read_obs, solve, tdcp
from run import mainlobe
from prepare import prepare_flight
from sar import (DR, FC, R0, TIME, backproject, compress, entropy, oversample, simulate)


class NavigationTest(unittest.TestCase):
    def test_sample_checksums(self):
        entries = (DATA / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(entries), 5)
        for entry in entries:
            digest, name = entry.split()
            self.assertEqual(sha256((DATA / Path(name).name).read_bytes()).hexdigest(), digest, name)

    def test_known_position_and_clock(self):
        sat = 2e7*np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
        truth = np.array([4e6, 3e6, 4e6])
        ranges = np.linalg.norm(sat-truth, axis=1)
        x, b, rms = fix(sat, ranges+4200, np.ones(5), np.zeros(3))
        np.testing.assert_allclose(x, truth, rtol=0, atol=1e-6)
        self.assertAlmostEqual(b, 4200, places=5)
        self.assertLess(rms, 1e-6)
        with self.assertRaises(ValueError):
            fix(sat[:4], ranges[:4], np.ones(4), np.zeros(3))

    def test_phase_differences_cancel_ambiguity(self):
        rng = np.random.default_rng(20)
        xyz = rng.normal(size=(8, 3)).cumsum(0)+[4e6, 3e6, 4e6]
        sat = rng.normal(size=(9, 3))*2e7 + rng.normal(size=(8, 9, 3))*100
        phase = np.linalg.norm(sat-xyz[:, None], axis=2)+np.arange(9)*900+np.arange(8)[:, None]*10
        pos, _ = tdcp(sat, phase, np.ones_like(phase), xyz[0])
        np.testing.assert_allclose(pos, xyz, rtol=0, atol=1e-6)

    def test_rinex_arc(self):
        with np.load(DATA / "code.npz") as z:
            ids = z["ids"]
        t, _, obs = read_obs(DATA / "flight.obs", ids)
        self.assertEqual(obs.shape, (601, 20, 3))
        self.assertAlmostEqual(t[-1]-t[0], 120.)
        self.assertEqual(obs[0, ids.tolist().index("G01"), 0], 22679405.305)
        self.assertTrue(np.isnan(obs[:, ids.tolist().index("G16"), 2]).all())
        data = (DATA / "flight.obs").read_text()
        i = data.index("\nG01 ")+1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "loss.obs"
            path.write_text(data[:i+33]+"1"+data[i+34:])
            with self.assertRaisesRegex(ValueError, "失锁"):
                read_obs(path, ids)

    def test_changed_archive_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "压缩包"):
            prepare_flight(b"incomplete")

    def test_navigation_and_projection(self):
        a = solve()
        self.assertEqual(len(a["gps_ids"]), 7)
        self.assertEqual(len(a["gal_ids"]), 9)
        self.assertAlmostEqual(a["t"][0], 34950., places=3)
        self.assertLess(np.median(a["gps_rms"]), 0.003)
        p = tracks(a, 62)
        self.assertLess(range_stats(p["gps"], p["gal"])[1].std(), 0.003)
        self.assertGreater(range_stats(p["spp"], p["gal"])[1].std(), 0.05)


class ImagingTest(unittest.TestCase):
    def test_power_window_includes_both_endpoints(self):
        rows, cuts, _, x, *_ = point_case(solve(), 62)
        np.testing.assert_array_equal(x[abs(x) <= 0.4], np.arange(-40, 41)/100)
        for _, method, *_, fraction in rows:
            power = cuts[method]**2
            self.assertAlmostEqual(fraction, power[1760:1841].sum()/power.sum())

    def test_delay_and_phase_can_be_separated(self):
        profiles = np.array([[0., 1., 2., 3.]])
        near, far = np.array([[0., 0., 1.]]), np.array([[0., 0., 2.]])
        z = backproject(profiles, near, 0., 0., 0., 1., np.pi/2, phase_pos=far)
        self.assertAlmostEqual(z.item(), -1)
        with self.assertRaises(ValueError):
            backproject(profiles, near, 0., 0., phase_pos=far[:0])

    def test_chirp_and_point_response(self):
        pos = np.column_stack((18*TIME, np.full_like(TIME, -480), np.full_like(TIME, 150)))
        raw = simulate(pos, [(0, 0, 1)])
        rc = compress(raw)
        expected = np.rint((np.linalg.norm(pos, axis=1)-R0)/DR)
        self.assertLessEqual(abs(abs(rc).argmax(axis=1)-expected).max(), 1)
        x = np.linspace(-2, 2, 801)
        cut = abs(backproject(oversample(rc), pos, x, 0.))
        self.assertEqual(x[cut.argmax()], 0)
        self.assertGreater(cut.max(), 0.97)
        width, pslr, _ = mainlobe(x, cut)
        theory = 0.886*(C/FC)*np.hypot(480, 150)/(2*72)
        self.assertAlmostEqual(width, theory, delta=0.004)
        self.assertAlmostEqual(pslr, -13.26, delta=0.4)

    def test_velocity_search_off_grid(self):
        p = tracks(solve(), 62)
        rc = oversample(compress(simulate(p["gal"], scatterers(), speed=1.37)))
        v, *_ = estimate_speed(rc, p["gps"])
        self.assertLess(abs(v-1.37), 0.1)

    def test_affine_range_error(self):
        ref = np.tile([0., 0., 100.], (len(TIME), 1))
        p = ref.copy()
        p[:, 2] += 0.012+0.015*TIME
        _, residual, coherence = range_stats(p, ref)
        self.assertLess(abs(residual).max(), 1e-12)
        self.assertAlmostEqual(coherence, 1.)

    def test_quadratic_error_on_flat_envelope(self):
        t = np.linspace(0, 1, 61)
        pos = np.tile([0., 0., 10.], (len(t), 1))
        z = np.zeros(1)
        rows = sensitivity(np.ones((len(t), 8)), pos, z, z, 7., 1., 400.,
                           np.hanning(len(t)), t, np.ones((1, 1)))
        np.testing.assert_allclose(rows[:, 2], 20*np.log10(rows[:, 1]), atol=1e-11)
        np.testing.assert_allclose(rows[:, 1], rows[::-1, 1])

    def test_invalid_gate_and_empty_image(self):
        with self.assertRaisesRegex(ValueError, "距离门"):
            backproject(np.ones((1, 3)), np.zeros((1, 3)), np.zeros(1), 0)
        with self.assertRaises(ValueError):
            entropy(np.zeros((3, 4)))
        self.assertAlmostEqual(entropy(np.ones((4, 5))), np.log(20))

    def test_cphd_midpoint_and_self_focus(self):
        with np.load(DATA / "estuary.npz") as d:
            self.assertEqual(d["rc"].shape, (6144, 224))
            self.assertEqual(d["valid"].sum(), 6143)
            self.assertFalse(np.any(d["rc"][~d["valid"]]))
            np.testing.assert_allclose(np.diff(d["t"]), 98.768e-6, rtol=1e-8)
            pos = (d["tx"]+d["rx"])/2
            origin = d["origin"]+np.array([-650., 2840., -(650**2+2840**2)/12742000]) @ d["axes"]
            def delta(p, q):
                return np.linalg.norm(p-q, axis=1)-np.linalg.norm(p-d["srp"], axis=1)
            for x in (-120, 120):
                for y in (-100, 100):
                    q = origin+[x, y, 0] @ d["axes"]
                    exact = (delta(d["tx"], q)+delta(d["rx"], q))/2
                    self.assertLess(abs(exact-delta(pos, q)).max(), 2e-7)
            track = (pos-origin) @ d["axes"].T
            u = np.linspace(0., 1., len(pos))
            line = track[0]+u[:, None]*(track[-1]-track[0])
            r0 = np.linalg.norm(pos-d["srp"], axis=1)+d["gate"]*d["dr"]
            w = np.hanning(len(pos))*d["valid"]
            bow, _, _ = estimate_bow(oversample(d["rc"]), line, r0, d["dr"]/4, 4*np.pi*d["fc"]/C, w, u)
            self.assertAlmostEqual(bow.max(), 0.3365, delta=0.005)
