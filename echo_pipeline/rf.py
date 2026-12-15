"""Read only named RF and acquisition fields from MATLAB v7.3 files.

All distances returned in mm, time in us, frequencies in MHz. Frame order
is storage order. No inferred circular reorder is silently applied.
"""

import hashlib
from pathlib import Path

import h5py
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def field(h, path, index=0):
    data = h[path]
    if h5py.check_dtype(ref=data.dtype) is not None:
        data = h[data[()].ravel(order="C")[index]]
    return np.asarray(data[()]).ravel()


def _scalar(h, name, index=0):
    values = field(h, name, index)
    if len(values) != 1:
        raise ValueError("Expected scalar " + name)
    return float(values[0])


def parse(h):
    if "RcvData" not in h:
        raise ValueError("RcvData is missing")
    data = h["RcvData"]
    if h5py.check_dtype(ref=data.dtype) is not None:
        if data.size != 1:
            raise ValueError("Multiple RF buffers require an explicit buffer mapping")
        data = h[data[()].ravel()[0]]
    if data.dtype != np.dtype("int16") or data.ndim != 3:
        raise ValueError("Unsupported RF type/shape " + str((data.dtype, data.shape)))
    m = int(h["TX/Steer"].size)
    nrx = int(h["Receive/framenum"].size)
    if nrx % m:
        raise ValueError("Incomplete receive event table")
    frames = nrx // m
    channel_field = "Trans/Connector" if "Trans/Connector" in h else "Trans/ConnectorES"
    channels = field(h, channel_field).astype(int) - 1
    n = int(_scalar(h, "Trans/numelements"))
    if len(channels) != n or len(set(channels)) != n or channels.min() < 0:
        raise ValueError("Invalid channel mapping")
    starts, ends = [], []
    for t in range(frames):
        st, en = [], []
        for a in range(m):
            j = t * m + a
            if (_scalar(h, "Receive/framenum", j) != t + 1 or
                    _scalar(h, "Receive/acqNum", j) != a + 1):
                raise ValueError("Receive event/frame mapping is ambiguous")
            st.append(int(_scalar(h, "Receive/startSample", j)) - 1)
            en.append(int(_scalar(h, "Receive/endSample", j)))
        starts.append(st)
        ends.append(en)
    starts, ends = np.asarray(starts), np.asarray(ends)
    sizes = ends - starts
    if not (np.all(sizes > 0) and np.all(sizes == sizes[0, 0]) and
            np.all(starts == starts[0]) and np.all(ends == ends[0]) and
            np.all(starts[:, 1:] >= ends[:, :-1])):
        raise ValueError("Unequal or overlapping RF event slices")
    # MATLAB v7.3 reverses dimensions in h5py. Reject ambiguous layouts.
    candidates = [(i, j, k) for i in range(3) for j in range(3) for k in range(3)
                  if len({i, j, k}) == 3 and data.shape[i] == frames and
                  data.shape[j] > channels.max() and data.shape[k] >= ends.max()]
    if len(candidates) != 1:
        raise ValueError("Cannot determine RF axes for shape " + str(data.shape))
    axes = candidates[0]
    sources, fallbacks = {}, {}
    for name in ("Resource/Parameters/speedOfSound", "P/soundSpeed", "P/SpeedOfSound"):
        if name in h:
            c = _scalar(h, name) / 1000
            sources["sound_speed"] = name
            break
    else:
        c = 1.540
        fallbacks["sound_speed_m_s"] = 1540
    fc = _scalar(h, "Trans/frequency")
    wl = c / fc
    units = "".join(chr(int(v)) for v in field(h, "Trans/units"))
    pos = np.asarray(h["Trans/ElementPos"][()])
    if pos.shape[1] != n or units not in ("mm", "wavelengths"):
        raise ValueError("Unsupported element coordinate layout/units")
    xyz = pos[:3].T * (1 if units == "mm" else wl)
    if not np.allclose(xyz[:, 1:], 0):
        raise ValueError("This implementation requires a linear azimuthal aperture")
    def tx(key):
        return np.stack([field(h, "TX/" + key, i) for i in range(m)])
    steer = tx("Steer")[:, 0]
    focus = tx("focus")[:, 0] * wl
    origin = tx("Origin") * wl
    virtual = origin[:, (0, 2)] + focus[:, None] * np.c_[np.sin(steer), np.cos(steer)]
    distance = np.linalg.norm(xyz[:, (0, 2)][None] - virtual[:, None], axis=2)
    offset = distance.min(axis=1)
    delay_error = float(np.max(abs((distance - offset[:, None]) / wl - tx("Delay"))))
    if np.any(focus >= 0) or delay_error > 1e-5:
        raise ValueError("Saved TX.Delay disagrees with the diverging-wave model")
    if not np.allclose(tx("Apod"), 1):
        raise ValueError("Transmit apodization requires explicit model validation")
    fs, fd, startdepth = [], [], []
    for i in range(nrx):
        if not np.allclose(field(h, "Receive/Apod", i), 1):
            raise ValueError("Receive apodization requires explicit weighting validation")
        fs.append(_scalar(h, "Receive/decimSampleRate", i))
        fd.append(_scalar(h, "Receive/demodFrequency", i))
        startdepth.append(_scalar(h, "Receive/startDepth", i))
    if not (np.allclose(fs, fs[0]) and np.allclose(fd, fd[0]) and
            np.allclose(startdepth, 0)):
        raise ValueError("Receive rates or acquisition time origins vary")
    if "Trans/lensCorrection" in h and _scalar(h, "Trans/lensCorrection") != 0:
        raise ValueError("Nonzero lens delay requires explicit model validation")
    sector = _scalar(h, "P/rayDelta")
    if not np.isclose(sector, -2 * _scalar(h, "P/theta")):
        raise ValueError("Inconsistent sector metadata")
    return dict(
        shape_hdf5=list(data.shape), dtype=str(data.dtype), axes=list(axes),
        frames=frames, transmissions=m, receivers=n, channels=channels.tolist(),
        channel_source=channel_field, allocated_channels=data.shape[axes[1]],
        samples_per_angle=int(sizes[0, 0]), starts=starts[0].tolist(), ends=ends[0].tolist(),
        acquisition={key: field(h, key).tolist() for key in (
            "Trans/spacing", "Trans/spacingMm", "Trans/elementWidth", "Trans/ElementSens",
            "Trans/Bandwidth", "P/aperture", "P/startAngle", "P/rayDelta", "P/theta",
            "Receive/Apod") if key in h},
        tgc_indices=[_scalar(h, "Receive/TGC", i) for i in range(nrx)],
        tx_delay_wl=tx("Delay").tolist(), tx_origin_wl=tx("Origin").tolist(),
        tx_apod=tx("Apod").tolist(), trans_units=units,
        element_xyz_mm=xyz.tolist(), steer_deg=np.degrees(steer).tolist(),
        focus_mm=focus.tolist(), virtual_xz_mm=virtual.tolist(), offsets_mm=offset.tolist(),
        delay_error_wavelengths=delay_error, fc_mhz=fc, c_mm_us=c,
        fs_mhz=fs[0], fd_mhz=fd[0], adc_rate_mhz=_scalar(h, "Receive/ADCRate"),
        samples_per_wave=_scalar(h, "Receive/samplesPerWave"),
        peak_mm=_scalar(h, "TW/peak") * wl,
        sector_deg=float(np.degrees(sector)), theta_min_deg=float(np.degrees(_scalar(h, "P/theta"))),
        radius_mm=_scalar(h, "P/radius") * wl,
        start_depth_mm=_scalar(h, "P/startDepth") * wl,
        end_depth_mm=_scalar(h, "P/endDepth") * wl,
        fallbacks=fallbacks, sources=sources,
        frame_order="storage_order_unverified_chronology", time_axis="frame_index_only",
        rf_dataset=data.name,
    )


def read(path):
    """Return unmodified int16 [frame, transmission, receiver, sample], metadata."""
    with h5py.File(path, "r") as h:
        m = parse(h)
        ds = h[m["rf_dataset"]]
        # Read only occupied sample rows. Channel selection follows actual mapping.
        slices = [slice(None)] * 3
        slices[m["axes"][2]] = slice(0, max(m["ends"]))
        data = np.transpose(ds[tuple(slices)], m["axes"])
        chunks = [data[:, :, st:en][:, m["channels"], :] for st, en in zip(m["starts"], m["ends"])]
        rf = np.stack(chunks, axis=1)
    m["input_sha256"] = sha256(path)
    m["input_file"] = Path(path).name
    return rf, m
