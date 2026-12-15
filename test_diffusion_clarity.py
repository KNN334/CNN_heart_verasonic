"""CPU-only tests on synthetic 8-bit display images."""
import unittest

import numpy as np

from clarity import DIST
from diffusion_clarity import METHODS, measure, paired, strip_indices, summarize


def ramp(shift=0, span=10):
    # Shift in mm, exactly 120 gray levels of contrast across a 10-mm ramp.
    v = 55 + 120*np.clip((DIST + 9 - shift)/span + .5, 0, 1)
    return np.tile(np.rint(v).astype('uint8')[:, None], (1, 5))


def frame(candidate=None):
    data = {m: ramp() for m in METHODS}
    if candidate is not None:
        data['diffusion'] = candidate
    return data


class DiffusionClarityTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones_like(ramp(), dtype=bool)
        self.rc = np.indices(self.mask.shape)

    def run_scan(self, *frames, label='A'):
        return paired(label, frames, self.rc, self.mask)

    def test_known_ramp_and_shift(self):
        q = measure(ramp(), self.rc)
        self.assertAlmostEqual(q['contrast_db'], 120*60/255)
        self.assertAlmostEqual(q['midpoint_mm'], -9.)
        self.assertAlmostEqual(q['transition_mm'], 6.)
        row = self.run_scan(frame(ramp(.5, 5)))[-1]
        self.assertAlmostEqual(row['midpoint_shift_mm'], .5)
        self.assertAlmostEqual(row['transition_change_mm'], -3.)

    def test_adjacent_frames(self):
        rows = self.run_scan(frame(), frame(), frame(ramp() - 20))
        for r in rows[:len(METHODS)]:
            self.assertIsNone(r['gray_step_mae'])
            self.assertIsNone(r['abs_midpoint_step_mm'])
        self.assertEqual(rows[2*len(METHODS)-1]['residual_step_mae'], 0.)
        self.assertEqual(rows[-1]['gray_step_mae'], 20.)
        self.assertEqual(rows[-1]['residual_step_mae'], 20.)
        self.assertAlmostEqual(rows[-1]['abs_midpoint_shift_mm'], 0.)
        self.assertAlmostEqual(rows[-1]['abs_step_difference_mm'], 0.)

    def test_common_fits_and_recording_weights(self):
        rows = self.run_scan(frame(ramp(-.5)), frame(ramp(-.5)), frame(ramp()//10),
                             frame(ramp(-.5)))
        rows.extend(self.run_scan(frame(ramp(.5)), label='B'))
        r = summarize(rows)[-1]
        self.assertEqual(r['valid_transitions'], 4)
        self.assertEqual(r['shared_transitions'], 4)
        self.assertEqual(r['adjacent_pairs'], 3)
        self.assertEqual(r['shared_adjacent_pairs'], 1)
        self.assertIsNone(r['abs_midpoint_step_mm'])
        self.assertAlmostEqual(r['midpoint_shift_mm'], 0.)
        self.assertAlmostEqual(r['abs_midpoint_shift_mm'], .5)
        # A failed fit in any method excludes all methods for that frame.
        failed = summarize(self.run_scan(frame(ramp()//10)))
        self.assertTrue(all(r['transition_mm'] is None for r in failed))

    def test_incomplete_input(self):
        data = frame()
        del data['unsharp']
        with self.assertRaises(KeyError):
            self.run_scan(data)

    def test_grid_and_sector(self):
        grid = dict(axis_order=['depth_z', 'lateral_x'], frames=20, dynamic_range_db=60,
                    origin_xz_mm=[-80., 0.], spacing_xz_mm=[.25, .25], shape_zx=[529, 641])
        mask = np.ones(grid['shape_zx'], bool)
        config = dict(depth_mm=105, slope=.4)
        rc = strip_indices(grid, config, mask)
        np.testing.assert_allclose(rc[:, -13, 16], [420., 264.])
        mask[420, 264] = False
        with self.assertRaises(ValueError):
            strip_indices(grid, config, mask)


if __name__ == '__main__':
    unittest.main()
