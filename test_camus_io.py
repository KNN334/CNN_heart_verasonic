"""Small NIfTI fixtures with known frame order. No external image library."""

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import unittest

import numpy as np

from camus_io import load_case


def write_sequence(path, array, endian="<", time_axis=False):
    head = bytearray(352)
    t, h, w = array.shape
    dimensions = (4, w, h, 1, t) if time_axis else (3, w, h, t, 1)
    struct.pack_into(endian + "i", head, 0, 348)
    struct.pack_into(endian + "8h", head, 40, *dimensions, 1, 1, 1)
    struct.pack_into(endian + "hh", head, 70, 512, 16)
    struct.pack_into(endian + "8f", head, 76, 1, 0.25, 0.5, 1, 25, 0, 0, 0)
    struct.pack_into(endian + "fff", head, 108, 352, 1, 0)
    head[123] = 2 + 16  # mm and ms
    struct.pack_into(endian + "h", head, 254, 1)
    struct.pack_into(endian + "12f", head, 280, -.25, 0, 0, 3, 0, -.5, 0, 4, 0, 0, 1, 5)
    head[344:348] = b"n+1\0"
    with gzip.open(path, "wb") as f:
        f.write(head)
        f.write(array.astype(endian + "u2").tobytes())


class CamusIOTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "patient0001"
        self.root.mkdir()
        self.img_path = self.root / "patient0001_4CH_half_sequence.nii.gz"
        self.gt_path = self.root / "patient0001_4CH_half_sequence_gt.nii.gz"
        (self.root / "Info_4CH.cfg").write_text("ED: 1\nES: 3\n", encoding="utf-8")
        self.images = np.arange(3*5*7, dtype="u2").reshape(3, 5, 7) + 256
        self.masks = np.zeros_like(self.images)
        self.masks[0, 1, 2] = 2
        self.masks[-1, 2, 4] = 1
        write_sequence(self.img_path, self.images)
        write_sequence(self.gt_path, self.masks)

    def test_raw_order_spacing_and_labels(self):
        images, labels, sx, sz, info = load_case(self.root)
        np.testing.assert_array_equal(images, self.images)
        np.testing.assert_array_equal(labels, self.masks)
        self.assertEqual((sx, sz), (.25, .5))
        self.assertEqual(info["origin_mm"], [3., 4., 5.])
        self.assertEqual(info["labelled_frames"], [0, 2])
        self.assertEqual(info["label_counts"][1], [35, 0, 0, 0])
        self.assertIsNone(info["frame_interval_s"])
        self.assertEqual(info["ED"], "1")

    def test_four_dimensions_and_big_endian(self):
        write_sequence(self.img_path, self.images, ">", time_axis=True)
        write_sequence(self.gt_path, self.masks, ">", time_axis=True)
        images, labels, _, _, info = load_case(self.root)
        self.assertAlmostEqual(info["frame_interval_s"], .025)
        np.testing.assert_array_equal(images, self.images)
        np.testing.assert_array_equal(labels, self.masks)

    def test_camus_framerate(self):
        (self.root / "Info_4CH.cfg").write_text("FrameRate: 48.4\n", encoding="utf-8")
        *_, info = load_case(self.root)
        self.assertIsNone(info["nifti_frame_interval_s"])
        self.assertAlmostEqual(info["frame_interval_s"], 1 / 48.4)
        self.assertEqual(info["FrameRate"], "48.4")

    def test_disagreeing_grids(self):
        write_sequence(self.gt_path, self.masks[:, :-1])
        with self.assertRaisesRegex(ValueError, "grids disagree"):
            load_case(self.root)

    def test_invalid_header(self):
        self.img_path.write_bytes(gzip.compress(b"not a NIfTI file"))
        with self.assertRaisesRegex(ValueError, "NIfTI-1"):
            load_case(self.root)


if __name__ == "__main__":
    unittest.main()
