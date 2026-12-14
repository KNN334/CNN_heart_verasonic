"""Build a file:// viewer of the local high-density reconstructions.

Run after enhance.py. Each generated sidecar contains display amplitudes only,
encoded in 1/256 dB steps relative to the current frame's MoCo31 peak. No
server, internet connection, local file fetch permissions or GPU are needed.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "resolution"
METHODS = ("standard", "moco31", "soft31", "cf31")
CALL = b'window.receiveSector("'
END = b'");\n'


def encode_frame(amplitudes, index):
    peak = float(amplitudes[METHODS.index("moco31")][index].max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Invalid MoCo reference peak")
    # Reserve 0 for no signal. Leave headroom above 0 dB for interpolation.
    envelope = np.stack([a[index] for a in amplitudes])
    db = np.log10(np.maximum(envelope / peak, 1.e-10)) * 20
    levels = np.clip(np.rint((db + 160) * 256), 0, 65535).astype("<u2")
    return peak, CALL + base64.b64encode(levels.tobytes()) + END


def build_scan(folder, label, verify):
    settings = json.loads((folder / "settings.json").read_text(encoding="utf8"))
    with np.load(folder / "dense.npz", allow_pickle=False) as data:
        r, theta, slots = data["radius_mm"], data["theta_rad"], data["slot"]
        if (slots.ndim != 1 or slots.tolist() != settings["rf_slot_order_inferred"]
                or sorted(slots.tolist()) != list(range(1, len(slots)+1))):
            raise ValueError(f"Inconsistent RF slot order in {label}")
        for axis in (r, theta):
            if (axis.ndim != 1 or len(axis) < 2 or not axis[-1] > axis[0]
                    or not np.allclose(axis, np.linspace(axis[0], axis[-1], len(axis)))):
                raise ValueError(f"Nonuniform or invalid polar axis in {label}")
        iq = {key: data[key] for key in METHODS if key != "soft31"}
        iq["soft31"] = 0.5 * (iq["moco31"] + iq["cf31"])
        if OUT.name == 'aperture':
            with np.load(OUT.parent/'resolution'/folder.name/'dense.npz') as base:
                for key in ('slot','radius_mm','theta_rad'):
                    np.testing.assert_array_equal(base[key],data[key])
                iq['standard'] = base['moco31']
        amplitudes = [abs(iq[key]) for key in METHODS]
        del iq
    shape = (len(slots), len(r), len(theta))
    if any(x.shape != shape or not np.isfinite(x).all()
           or not np.all(x.max(axis=(1, 2)) > 0) for x in amplitudes):
        raise ValueError(f"Invalid IQ in {label}")
    peaks = []
    for i in range(len(slots)):
        peak, content = encode_frame(amplitudes, i)
        path = folder / f"sector_{i+1:02d}.js"
        if not verify:
            pending = path.with_suffix(".js.part")
            pending.write_bytes(content)
            pending.replace(path)
        if path.read_bytes() != content:
            raise ValueError(f"Incorrect frame file in {label}, frame {i+1}")
        peaks.append(peak)
    info = dict(label=label, folder=folder.name, slots=slots.tolist(), peaks=peaks,
                static=bool(settings["near_static"]), nr=len(r), na=len(theta),
                r0=float(r[0]), r1=float(r[-1]), t0=float(theta[0]), t1=float(theta[-1]))
    print(label, shape, "checked", flush=True)
    return info


def main(verify=False):
    files = sorted(OUT.glob("*/dense.npz"), key=lambda p: (
        "A4C" not in p.parent.name, p.parent.name.split("_")[-1], p.parent.name))
    if not files:
        raise FileNotFoundError("No scans in results/resolution. Run enhance.py first.")
    counts, scans = {}, []
    for f in files:
        view = f.parent.name.split("_")[-1]
        if view not in ("A4C", "A2C", "PSAX", "PLAX"):
            view = "SCAN"
        counts[view] = counts.get(view, 0) + 1
        scans.append(build_scan(f.parent, f"{view}-{counts[view]:02d}", verify))
    template = (ROOT / "dense_template.html").read_text(encoding="utf8")
    index = OUT / "index.html"
    payload = json.dumps(scans, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    if template.count("__SCANS__") != 1:
        raise ValueError("Missing data placeholder in template")
    title = "接收边缘加权" if OUT.name == "aperture" else "等权接收"
    if OUT.name == 'aperture':
        template = template.replace('["三角度复合","3 DW"]','["等权接收","MoCo31"]')
        template = template.replace('["31 角相位补偿","MoCo31"]','["边缘加权接收","Edge31"]')
        template = template.replace('["温和加权","Soft31"]','["边缘 + 温和加权","Edge + Soft"]')
        template = template.replace('["相干性加权","CF31"]','["边缘 + 相干加权","Edge + CF"]')
        template = template.replace('当前帧 MoCo31','当前帧 Edge31')
        template = template.replace('取 MoCo31 与 CF31','取 Edge31 与边缘接收的 CF31')
    html = template.replace("__SCANS__", payload).replace("高密度 DAS", "高密度 DAS · "+title).encode("utf8")
    if not verify:
        index.write_bytes(html)
    if index.read_bytes() != html:
        raise ValueError("Viewer and dense scan index differ")
    print(index, len(scans), "scans", sum(len(s["slots"]) for s in scans), "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read-only comparison with dense.npz")
    parser.add_argument("--edge", action="store_true", help="Build the receive-weighted viewer separately")
    args = parser.parse_args()
    if args.edge:
        OUT = ROOT / 'results' / 'aperture'
    main(args.verify)
