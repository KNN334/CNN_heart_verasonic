"""Stage 0 exact histogram statistics on acquired, mapped RF samples."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat

from . import PROTOCOL_VERSION, VIEWS
from .rf import read


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def histogram_statistics(hist):
    x = np.arange(-32768, 32768, dtype=np.float64)
    count = int(hist.sum())
    cumulative = hist.cumsum()
    def ranked(rank):
        return np.searchsorted(cumulative, rank + 1) - 32768
    mean = float(hist @ x / count)
    variance = max(0., float(hist @ (x * x) / count) - mean * mean)
    used = x[hist > 0]
    return dict(samples=count, minimum=float(used.min()), maximum=float(used.max()),
                mean=mean, median=float((ranked((count - 1) // 2) + ranked(count // 2)) / 2),
                std_population=float(np.sqrt(variance)), peak_to_peak=float(used.ptp()),
                positive_fraction=float(hist[32769:].sum() / count),
                negative_fraction=float(hist[:32768].sum() / count),
                zero_fraction=float(hist[32768] / count),
                near_fullscale_fraction=float(hist[np.abs(x) >= .98 * 32768].sum() / count),
                near_fullscale_threshold_fraction=.98,
                observed_minimum_count=int(hist[hist > 0][0]),
                observed_maximum_count=int(hist[hist > 0][-1]),
                observed_extrema_fraction=float((hist[hist > 0][0] + hist[hist > 0][-1]) / count),
                saturation_assessment="ADC input range unknown, inspect observed extrema independently of int16 limits",
                mean_over_rms=float(abs(mean) / np.sqrt(variance + mean * mean)) if variance + mean * mean else 0.)


def describe(rf, m, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    hist = np.zeros(65536, dtype=np.int64)
    angle_energy = np.zeros(rf.shape[:2])
    channel_energy = np.zeros((len(rf), rf.shape[2]))
    for i, frame in enumerate(rf):
        hist += np.bincount(frame.astype(np.int32).ravel() + 32768, minlength=65536)
        energy = frame.astype(np.float64) ** 2
        angle_energy[i] = energy.sum(axis=(1, 2))
        channel_energy[i] = energy.sum(axis=(0, 2))
    stats = histogram_statistics(hist)
    stats.update(frames=m["frames"], transmissions=m["transmissions"], receivers=m["receivers"],
                 allocated_channels=m["allocated_channels"], samples_per_angle=m["samples_per_angle"],
                 allocated_samples_per_channel=m["shape_hdf5"][m["axes"][2]],
                 empty_angle_events=int((angle_energy == 0).sum()),
                 all_zero_mapped_channels=int((channel_energy.sum(axis=0) == 0).sum()),
                 sector_deg=m["sector_deg"], tx_min_deg=min(m["steer_deg"]), tx_max_deg=max(m["steer_deg"]),
                 fs_mhz=m["fs_mhz"], fd_mhz=m["fd_mhz"],
                 c_m_s=m["c_mm_us"] * 1000, sound_speed_fallback=bool(m["fallbacks"]),
                 delay_error_wavelengths=m["delay_error_wavelengths"],
                 input_sha256=m["input_sha256"])
    stats["acquisition_quality"] = (
        "review_missing_signal" if stats["empty_angle_events"] or stats["all_zero_mapped_channels"]
        else "signal_present_geometry_validated_extrema_require_review_chronology_unverified")
    write_csv(output / "statistics.csv", [stats])
    write_csv(output / "angle_energy.csv", [dict(frame=i + 1, transmit=a + 1,
              angle_deg=m["steer_deg"][a], energy=float(angle_energy[i, a]))
              for i in range(len(rf)) for a in range(rf.shape[1])])
    write_csv(output / "channel_energy.csv", [dict(frame=i + 1, element=c + 1,
              mapped_channel=m["channels"][c] + 1, energy=float(channel_energy[i, c]))
              for i in range(len(rf)) for c in range(rf.shape[2])])
    # Source filenames stay local. Public summaries use neutral case identifiers.
    (output / "metadata.json").write_text(json.dumps(dict(protocol=PROTOCOL_VERSION, **m), indent=2), encoding="utf-8")
    zero = int(np.argmin(np.abs(m["steer_deg"])))
    savemat(output / "diagnostics.mat", dict(histogram=hist, value=np.arange(-32768, 32768),
            angle_energy=angle_energy, channel_energy=channel_energy,
            typical_rf=rf[0, zero, rf.shape[2] // 2],
            channel_rf=rf[0, zero], time_us=np.arange(rf.shape[-1]) / m["fs_mhz"],
            angles_deg=m["steer_deg"], typical_frame=1, typical_transmit=zero + 1))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = []
    for view in VIEWS:
        files = sorted(p for p in args.input_dir.glob("*.mat") if p.stem.endswith(view))
        if not files:
            raise FileNotFoundError("No RF input for " + view)
        for index, path in enumerate(files, 1):
            case = f"{view}-{index:02d}"
            rf, meta = read(path)
            stats = describe(rf, meta, args.output_dir / view / case / "stage0_describe")
            summary.append(dict(view=view, case=case, **stats))
            del rf
            print(case, stats["acquisition_quality"], flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "stage0_summary.csv", summary)


if __name__ == "__main__":
    main()
