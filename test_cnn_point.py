"""Tests of polar target measurements without patient or ONNX files."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cnn_point import cuts, pair_dip, synthesize


class TargetTests(unittest.TestCase):
    def test_dip_uses_weaker_peak_and_window(self):
        profile = np.array([99., 2., 4., 3., 1., 2., 1., 1., 99.])
        self.assertAlmostEqual(pair_dip(profile, 4, 2), 20*np.log10(.5))
        self.assertAlmostEqual(pair_dip(profile*100, 4, 2), 20*np.log10(.5))
        with self.assertRaises(ValueError):
            pair_dip(profile, 4, 4)

    def test_input_order_gain_and_reference(self):
        iq = (1+1j)*np.arange(1, 6, dtype=np.float32)[:, None, None]
        select = np.array([4, 1, 3])
        model = Mock()
        model.predict.return_value = np.array([[3+4j]])
        profiles = cuts(model, iq, select, 0, 100)
        np.testing.assert_array_equal(model.predict.call_args.args[0], iq[select]*100)
        np.testing.assert_allclose(profiles['standard'], [1100*np.sqrt(2)/3])
        np.testing.assert_allclose(profiles['comp31'], [300*np.sqrt(2)])
        np.testing.assert_allclose(profiles['cnn'], [5])

    def test_polar_pair_before_beamforming(self):
        with patch('cnn_point.point_rf', side_effect=[np.ones(3), np.full(3, 2)]) as rf:
            das = Mock()
            synthesize({}, das, 100., [-np.pi/6, np.pi/6])
            for call, x in zip(rf.call_args_list, (-50., 50.)):
                np.testing.assert_allclose(call.args[1:], [50*np.sqrt(3), x])
            das.assert_called_once()
            np.testing.assert_array_equal(das.call_args.args[0], [3, 3, 3])


if __name__ == '__main__':
    unittest.main()
