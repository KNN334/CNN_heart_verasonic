"""Physical and numerical checks for both receive apertures."""
import unittest
import numpy as np
import torch

from enhance import coherent_weight, reconstruct
from psf_benchmark import geometry, point_rf, profiles, main_width
from phantom import rotate, angular_velocity, DT_S, contrast


class EnhancementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_slab_overlap(self):
        m = geometry()
        rf = point_rf(m,70.)[None]
        r = np.arange(67.,73.,.1)
        theta = np.deg2rad(np.linspace(-5,5,33))
        a,b = [reconstruct(rf,m,[0],r,theta,n,edge=.5) for n in [18,100]]
        for key in a:
            np.testing.assert_allclose(a[key],b[key],atol=3e-5)
        self.assertTrue(np.all(abs(a['cf31']) <= abs(a['moco31'])+1.e-6))
        self.assertTrue(np.all(abs(.5*(a['cf31']+a['moco31'])) >= abs(a['moco31'])*.5-1.e-6))

    def test_coherence_zero(self):
        np.testing.assert_array_equal(coherent_weight(np.zeros(3,complex),np.zeros(3)),0.)

    def test_aperture(self):
        m = geometry()
        x = np.linspace(-6.,6.,601)
        a,b = [profiles(m,70.,axial=np.array([0.]),lateral=x,edge=e)[1][1] for e in (0.,.5)]
        self.assertLess(main_width(x,b),main_width(x,a))
        self.assertAlmostEqual(x[b.argmax()],0.)

    def test_disk(self):
        x,z = np.array([-4.,12.]),np.array([10.,17.])
        for omega in (0.,3.,12.):
            a,b = rotate(x,z,omega*DT_S)
            np.testing.assert_allclose(angular_velocity(x,z,a-x,b-z),omega,atol=1.e-10)
        self.assertEqual(contrast(np.array([0,1]), np.array([3,4]))[1],1.)
