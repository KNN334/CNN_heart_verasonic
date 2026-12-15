"""Fixed-reference B-mode and 5x display interpolation after scan conversion."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat, savemat
from scipy.ndimage import map_coordinates


def bmode(envelope, reference, dynamic_range_db=60.):
    if reference <= 0 or not np.isfinite(reference) or dynamic_range_db <= 0:
        raise ValueError("A positive fixed DAS sequence reference and dynamic range are required")
    db = 20 * np.log10(np.maximum(envelope, np.finfo(np.float32).tiny) / reference)
    db = np.clip(db, -dynamic_range_db, 0)
    return db, (db + dynamic_range_db) / dynamic_range_db


def interpolate5(array):
    """Five times as many pixels, retaining identical coordinate endpoints."""
    h, w = array.shape
    yy, xx = np.meshgrid(np.linspace(0, h - 1, h * 5), np.linspace(0, w - 1, w * 5), indexing="ij")
    return map_coordinates(array, [yy, xx], order=1, mode="nearest", prefilter=False)


def sequence_reference(files, percentile=99.5):
    """One common reference from valid positive DAS envelopes in this sequence."""
    values = []
    for file in files:
        data = loadmat(file)
        array = data["envelope"]
        use = data["valid"].astype(bool) & (array > 0) & np.isfinite(array)
        values.append(array[use])
    merged = np.concatenate(values)
    if not len(merged):
        raise ValueError("Empty DAS reference data")
    return float(np.percentile(merged, percentile))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=float,
                        help="Same DAS sequence reference must be used for all methods")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    export(args.input_dir, args.output_dir, args.reference)


def export(input_dir, output_dir, reference, policy="explicit_cli_value"):
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob("frame_*.mat"))
    if not files:
        raise FileNotFoundError("No scan-converted frames")
    for file in files:
        data = loadmat(file)
        envelope = data["envelope"]
        native_db, native = bmode(envelope, reference)
        # Retain original requested envelope-upsample-then-log display ordering.
        enlarged_db, enlarged = bmode(interpolate5(envelope), reference)
        Image.fromarray(np.rint(enlarged * 255).astype(np.uint8)).save(output_dir / (file.stem + ".png"))
        savemat(output_dir / (file.stem + ".mat"), dict(
            bmode_native=native.astype(np.float32), native_db=native_db.astype(np.float32),
            enlarged_db=enlarged_db.astype(np.float32), valid=data["valid"],
            x_mm=data["x_mm"], z_mm=data["z_mm"],
            x_display_mm=np.linspace(data["x_mm"].min(), data["x_mm"].max(), envelope.shape[1] * 5),
            z_display_mm=np.linspace(data["z_mm"].min(), data["z_mm"].max(), envelope.shape[0] * 5),
            reference=reference, dynamic_range_db=60., upsample_factor=5,
            **{k: data[k] for k in ("frame","input_sha256","protocol","method") if k in data}))
    (output_dir / "display.json").write_text(json.dumps(dict(
        reference=reference, reference_policy=policy,
        dynamic_range_db=60, display_upsampling=5,
        metric_and_model_grid="native_cartesian", resolution_claim="none"), indent=2))


if __name__ == "__main__":
    main()
