import unittest

import numpy as np

from contour_consistency import agreement, mapping


class ContourTest(unittest.TestCase):
    def test_known_displacement(self):
        h,w = 60,80
        z,x = np.indices((h,w))
        sector = np.ones((h,w),bool)
        grid = np.stack([(x+4+.5)*2/w-1, (z-3+.5)*2/h-1],axis=-1)
        index, common = mapping(grid,sector)
        self.assertEqual(common.sum(), (w-4)*(h-3))
        a = (x-32)**2+(z-32)**2<12**2
        b = (x-36)**2+(z-29)**2<12**2
        raw, distance = agreement(a,b,common,.25)
        self.assertLess(raw,1.)
        self.assertGreater(distance,1.)
        self.assertEqual(agreement(a,b[index],common,.25),(1.,0.))

    def test_cropped_borders_excluded(self):
        valid = np.zeros((20,30),bool)
        valid[3:-3, 5:-5] = True
        a = np.ones_like(valid)
        self.assertEqual(agreement(a,valid,valid,.25),(1.,None))
        self.assertEqual(agreement(~a,~a,valid,.25),(None,None))
        with self.assertRaises(ValueError):
            mapping(np.zeros((20,30)),valid)


if __name__=="__main__":
    unittest.main()
