import unittest

import numpy as np

from gap import BEFORE, LENGTHS, calibrate, fill_gap, gap_trials, hermite_basis


class GapTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(4000)*.001
        self.pos = np.column_stack((self.t, self.t**2, 1+.3*self.t**2))
        self.att = np.column_stack((np.sin(self.t), np.cos(self.t*2), self.t*.1))

    def test_quadratic_motion_and_constant_attitude(self):
        masked = self.pos.copy()
        masked[1501:2500] = np.nan
        att = np.ones_like(masked)*.2
        paths = fill_gap(masked, att, 1500, 2500, .001, np.eye(3))
        for key in ("spline", "hermite", "assisted"):
            np.testing.assert_allclose(paths[key], self.pos[1501:2500], atol=1e-11)
        self.assertGreater(abs(paths["linear"][499, 1]-self.pos[2000, 1]), .2)

    def test_requires_mask_and_exterior(self):
        with self.assertRaisesRegex(ValueError, "遮蔽"):
            fill_gap(self.pos, self.att, 1500, 2500, .001, np.eye(3))
        with self.assertRaisesRegex(ValueError, "两侧"):
            hermite_basis(self.pos, self.att, 99, 200, .001)
        with self.assertRaisesRegex(ValueError, "标定段"):
            calibrate(self.pos, self.att, .001)

    def test_calibration_rejects_uninformative_angles(self):
        z = np.zeros((BEFORE, 3))
        with self.assertRaisesRegex(ValueError, "姿态"):
            calibrate(z, z, .001)

    def test_attitude_does_not_change_boundary_velocity(self):
        base, z = hermite_basis(self.pos, self.att, 1500, 2500, .001)
        self.assertEqual(base.shape, (999, 3))
        self.assertGreater(np.max(abs(z)), 1e-4)
        self.assertLess(np.max(abs(z[[0, -1]])), 1e-6)
        _, shifted = hermite_basis(self.pos, self.att+.5, 1500, 2500, .001)
        np.testing.assert_allclose(z, shifted, atol=1e-12)

    def test_partial_accumulation_matches_full_aperture(self):
        def focus(index, p, phase_pos=None):
            phase = p if phase_pos is None else phase_pos
            return ((1+p)*np.exp(1j*phase)*np.hanning(len(self.t))[index, None]).sum(0)
        ref = focus(slice(None), self.pos)
        rows, examples = gap_trials(self.pos, self.att, .001, np.eye(3), focus, ref)
        self.assertEqual(len(rows), 4*len(LENGTHS))
        _, alternate = gap_trials(self.pos, self.att, .001, np.eye(3), focus, ref*2)
        for width in (1000, 2000):
            lo, hi = 2000-width//2, 2000+width//2
            masked = self.pos.copy()
            masked[lo+1:hi] = np.nan
            variants = fill_gap(masked, self.att, lo, hi, .001, np.eye(3))
            for name, trial in variants.items():
                masked[lo+1:hi] = trial
                key = name+str(width)
                np.testing.assert_allclose(examples[key], focus(slice(None), masked), atol=1e-10)
                np.testing.assert_array_equal(examples[key], alternate[key])
            a, b = self.pos.copy(), self.pos.copy()
            a[lo+1:hi], b[lo+1:hi] = variants["spline"], variants["assisted"]
            for key, gate, phase in [("gate", b, a), ("phase", a, b)]:
                actual = examples[key+str(width)]
                np.testing.assert_allclose(actual, focus(slice(None), gate, phase), atol=1e-10)
                np.testing.assert_array_equal(actual, alternate[key+str(width)])
