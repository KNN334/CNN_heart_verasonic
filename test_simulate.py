"""Small deterministic checks. Run with the simulation interpreter."""
import unittest

import numpy as np

import simulate as s


class TestSimulation(unittest.TestCase):
    def test_point_target(self):
        x, z = np.meshgrid(np.linspace(-4, 6, 61), np.linspace(14, 22, 53))
        with s.threadpool_limits(1):
            for tilt in (-20., 0., 20.):
                out = s.image_dw(np.array([[3., 18.]]), np.array([1.]), x, z, tilt)
                i = np.unravel_index(abs(out).argmax(), out.shape)
                self.assertLess(np.hypot(x[i]-3, z[i]-18), .2)

    def test_chunked_simus(self):
        x, z = np.meshgrid(np.linspace(-3, 3, 17), np.linspace(14, 22, 20))
        points = np.array([[0., 17.], [1., 18.], [-2., 20.], [0., 18.]])
        with s.threadpool_limits(1):
            a, b = (s.image_dw(points, np.array([.5, -1., .1, .2]), x, z, 0., c)
                    for c in (2, 20))
        self.assertLess(np.linalg.norm(a-b)/np.linalg.norm(b), 1e-4)

    def test_dynamic_inputs_and_frozen_reference(self):
        z, x = np.mgrid[:180, :181]
        images = np.full((3, *x.shape), 128, np.uint8)
        labels = np.zeros_like(images)
        for i, offset in enumerate((0, 2, 6)):
            radius = np.hypot(z-80, x-90-offset)
            labels[i, radius < 35] = 2
            labels[i, radius < 25] = 1
        scene = s.make_scene(images, labels, .5, .5, 'patch', 43, .5, 1)
        events = []
        def mock(points, rc, x, z, tilt):
            events.append((points.copy(), rc.copy(), tilt))
            return np.full_like(x, 1+1j*tilt, dtype=np.complex64)
        pair = s.render_pair(scene, images[1], .5, .5, 1, 3, 50., .5, mock)
        self.assertEqual(len(events), 33)
        self.assertEqual([events[i][2] for i in (31, 15, 32)], [-20, 0, 20])
        for event in events[:31]:
            np.testing.assert_array_equal(event[0], events[0][0])
        for event in events:
            np.testing.assert_array_equal(event[1], scene['initial_rc'])
        for i, change in [(31, -1.), (32, 2.)]:
            d = events[i][0]-events[0][0]
            np.testing.assert_allclose(d[scene['wall'], 0], change*50/s.PRF, atol=1e-8)
            np.testing.assert_allclose(d[~scene['wall']], 0.)
        np.testing.assert_allclose(pair['frame_displacement_mm'][:, 0], 2.)
        np.testing.assert_allclose(pair['y'], 1., atol=1e-6)
        np.testing.assert_array_equal(pair['x'][:, 0, 0], [1-20j, 1, 1+20j])

    def test_case_split_and_partial_labels(self):
        self.assertEqual([s.split_for(i, 94) for i in range(1, 95)],
                         ['train']*56 + ['val']*19 + ['test']*19)
        nodes = np.array([[1.]*12, [2.]*12])
        scene = dict(initial_mm=np.array([[0., 1.5]]), wall=np.ones(1, bool),
                     meshes={0: (np.zeros(2), nodes), 4: (np.array([2., 3.]), nodes)})
        np.testing.assert_allclose(s.positions(scene, 2), [[1., 3.]])


if __name__ == '__main__':
    unittest.main()
