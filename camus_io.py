"""Read CAMUS 4CH half sequences as [time, depth, lateral] without reorientation.

Only single-file scalar NIfTI-1 images and masks are supported. The third
dimension of a 3-D CAMUS file encodes frames, even when tagged as spatial.
"""

import gzip
from pathlib import Path
import struct

import numpy as np


_TYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8",
          256: "i1", 512: "u2", 768: "u4"}
_MM = {1: 1000., 2: 1., 3: .001}
_SEC = {8: 1., 16: .001, 24: .000001}


def _read_nifti(path):
    with gzip.open(path, "rb") as stream:
        header = stream.read(352)
        if len(header) < 352 or header[344:348] != b"n+1\0":
            raise ValueError(f"{path}: expected a single-file NIfTI-1 header")
        endian = "<" if struct.unpack_from("<i", header)[0] == 348 else ">"

        def fields(fmt, offset):
            return struct.unpack_from(endian + fmt, header, offset)

        if fields("i", 0)[0] != 348:
            raise ValueError(f"{path}: invalid sizeof_hdr")
        dim = fields("8h", 40)
        if dim[0] not in (3, 4) or (dim[0] == 4 and dim[3] != 1):
            raise ValueError(f"{path}: expected (W,H,T) or (W,H,1,T), got {dim}")
        w, h, t = dim[1], dim[2], dim[dim[0]]
        code, bits = fields("hh", 70)
        if code not in _TYPES:
            raise ValueError(f"{path}: unsupported NIfTI datatype {code}")
        dtype = np.dtype(endian + _TYPES[code])
        if bits != 8 * dtype.itemsize or min(t, h, w) <= 0 or t*h*w > 250_000_000:
            raise ValueError(f"{path}: inconsistent bit depth or image dimensions")
        pixdim = fields("8f", 76)
        units = header[123]
        if not all(np.isfinite(s) and s > 0 for s in pixdim[1:3]) or units & 7 not in _MM:
            raise ValueError(f"{path}: invalid or missing physical pixel spacing")
        mm = _MM[units & 7]
        qform, sform = fields("hh", 252)
        origin = None
        if sform > 0:
            origin = [fields("f", i)[0] * mm for i in (292, 308, 324)]
        elif qform > 0:
            origin = [x * mm for x in fields("3f", 268)]
        if origin is not None and not np.isfinite(origin).all():
            raise ValueError(f"{path}: non-finite origin")
        offset, slope, intercept = fields("3f", 108)
        if not (352 <= offset <= 16_777_216 and offset.is_integer()):
            raise ValueError(f"{path}: invalid data offset")
        stream.seek(int(offset))
        nbytes = w * h * t * dtype.itemsize
        raw = stream.read(nbytes)
        if len(raw) != nbytes or stream.read(1):
            raise ValueError(f"{path}: unexpected NIfTI payload length")

    # NIfTI stores the first axis fastest. Preserve the file's frame order.
    data = np.frombuffer(raw, dtype=dtype).reshape(t, h, w).astype(dtype.newbyteorder("="))
    if np.isfinite(slope) and slope != 0 and (slope != 1 or intercept != 0):
        data = data.astype(np.float32) * slope + intercept
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: non-finite data")
    dt = None
    if dim[0] == 4 and units & 56 in _SEC and np.isfinite(pixdim[4]) and pixdim[4] > 0:
        dt = pixdim[4] * _SEC[units & 56]
    return data, dict(shape=list(data.shape), dim=list(dim), pixdim=list(pixdim),
                      xyzt_units=units, spacing_mm=[s * mm for s in pixdim[1:3]],
                      origin_mm=origin, sform_code=sform, qform_code=qform,
                      frame_interval_s=dt, datatype=code)


def load_case(folder):
    """Return image, label, x and depth spacing in mm, and merged config/header."""
    folder = Path(folder)
    prefix = folder.name + "_4CH_half_sequence"
    images, header = _read_nifti(folder / (prefix + ".nii.gz"))
    labels, mask_header = _read_nifti(folder / (prefix + "_gt.nii.gz"))
    if (images.shape != labels.shape or
            not np.allclose(header["spacing_mm"], mask_header["spacing_mm"])):
        raise ValueError("Image and mask grids disagree")
    if not np.isin(labels, [0, 1, 2, 3]).all():
        raise ValueError("Expected CAMUS labels 0, 1, 2, 3")
    labels = labels.astype(np.uint8, copy=False)
    info = {}
    for line in (folder / "Info_4CH.cfg").read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            info[key.strip()] = value.strip()
    info.update(header)
    info["nifti_frame_interval_s"] = header["frame_interval_s"]
    if "FrameRate" in info:
        fps = float(info["FrameRate"])
        if np.isfinite(fps) and fps > 0:
            info["frame_interval_s"] = 1.0 / fps
    info["mask_header"] = mask_header
    info["label_counts"] = [np.bincount(frame.ravel(), minlength=4).tolist() for frame in labels]
    info["labelled_frames"] = np.flatnonzero(labels.any(axis=(1, 2))).tolist()
    sx, sz = header["spacing_mm"]
    return images, labels, sx, sz, info
