"""Synthetic tests, independent of captured images and model weights."""
import unittest

import numpy as np

from cine import coords, display, METHODS
from clarity import DIST, local_quality, roi_grid, summarize
from device_match import select_matches


class ClarityTests(unittest.TestCase):
    def test_pairing_unique_and_ambiguous(self):
        corr = [[.96,.02,.41],[.20,.94,.45],[.23,.92,.16],[.3,.2,.89]]
        found, score, *_ = select_matches(corr)
        np.testing.assert_array_equal(found, [0,-1,-1,-1])
        self.assertGreater(score[1], .9)
        with self.assertRaises(ValueError):
            select_matches([[1,0],[0,np.nan]])

    def test_synthetic_transition(self):
        # A 10 mm ramp from -45 to -15 dB has a 6 mm 20-80% width.
        db = -45+30*np.clip((DIST+14)/10,0,1)
        patch = 10**(db[:,None]/20)
        result = local_quality(patch, 1.)
        self.assertAlmostEqual(result['transition_mm'], 6.)
        self.assertAlmostEqual(result['contrast_db'], 30.)
        self.assertAlmostEqual(result['midpoint_mm'], -9.)
        self.assertEqual(result['gcnr'], 1.)
        result = local_quality(np.full_like(patch,.1),1.)
        self.assertEqual(result['gcnr'],0.)
        self.assertIsNone(result['transition_mm'])

    def test_polar_and_device_grid(self):
        x,z = np.meshgrid(np.arange(-1.,2.),np.arange(4.,7.))
        m = coords((z[:,0],x[0]),x,z,True)
        np.testing.assert_array_equal(m,np.indices(x.shape))
        rc = coords((z[:,0],np.array([-.1,0,.1])),x,z)
        np.testing.assert_allclose(rc[:,:,1],[[0,1,2],[1,1,1]])
        np.testing.assert_array_equal(display(np.array([0.,.001,1.,2.]),1.),[0,0,255,255])

    def test_strip_coordinates(self):
        x,z = roi_grid({'depth_mm':104, 'slope':.55})
        dist = (z-104-.55*(x+14))/np.hypot(1,.55)
        np.testing.assert_allclose(dist,np.broadcast_to(DIST[:,None],z.shape),atol=1.e-9)

    def test_common_frames(self):
        rows = [dict(scan='A4C-01',method=m,frame=i,near_static=0,matched=0,
                     lateral_mm=4,radial_mm=.8,contrast_db=8,gcnr=.5,
                     transition_mm=None if m=='cnn' and i==1 else float(i))
                for m in METHODS for i in (1,2)]
        for row in summarize(rows):
            if row['group']=='A4C':
                self.assertEqual(row['shared_transitions'],1)
                self.assertEqual(row['transition_mm'],2.)


if __name__ == '__main__':
    unittest.main()
