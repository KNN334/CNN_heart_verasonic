"""Audit 94 CAMUS half-sequences against the project's local download manifest."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from camus_io import load_case


ROOT = Path(__file__).resolve().parent / "datasets" / "camus"


def audit_case(folder):
    images, labels, sx, sz, info = load_case(folder)
    t, h, w = images.shape
    nb, ed, es = (int(info[k]) for k in ("NbFrame", "ED", "ES"))
    fps = float(info["FrameRate"])
    order = {(1, t): "ED_to_ES", (t, 1): "ES_to_ED"}.get((ed, es), "other")
    counts = np.array(info["label_counts"])
    missing = np.flatnonzero(np.any(counts[:, 1:] == 0, axis=1)) + 1
    myo = counts[:, 2]
    flat = np.flatnonzero(np.ptp(images, axis=(1, 2)) == 0) + 1
    errors = []
    if images.shape != labels.shape or t != nb:
        errors.append("image/label/NbFrame mismatch")
    if order == "other" or ed == es:
        errors.append("ED/ES do not match both endpoints")
    if not np.isfinite(fps) or fps <= 0 or not np.isclose(info["frame_interval_s"], 1/fps):
        errors.append("invalid frame rate")
    if missing.size:
        errors.append("missing foreground class")
    if flat.size:
        errors.append("constant image")
    if info["origin_mm"] != info["mask_header"]["origin_mm"]:
        errors.append("image/mask origin differs")
    return dict(frames=t, height=h, width=w, NbFrame=nb, ED=ed, ES=es, order=order,
                fps=fps if np.isfinite(fps) else None, sx_mm=sx, sz_mm=sz,
                first_label_pixels=counts[0].tolist(), last_label_pixels=counts[-1].tolist(),
                myocardium_pixels_per_frame=myo.tolist(),
                frames_with_myocardium=int(np.count_nonzero(myo)),
                frames_with_all_labels=int(t - len(missing)),
                missing_label_frames=missing.tolist(), constant_frames=flat.tolist(),
                errors=errors)


def audit(root=ROOT):
    manifest_file = root / "manifest_94.csv"
    with manifest_file.open(encoding="utf-8-sig", newline="") as f:
        entries = list(csv.DictReader(f))
    manifest = {r["file"]: r for r in entries}
    expected = set()
    rows, failed = [], []
    verified = 0
    for n in range(1, 95):
        case = f"patient{n:04d}"
        split = "train" if n <= 56 else "val" if n <= 75 else "test"
        row = dict(case=case, split=split)
        issues = []
        for name in ("Info_4CH.cfg", f"{case}_4CH_half_sequence.nii.gz",
                     f"{case}_4CH_half_sequence_gt.nii.gz"):
            key = f"{case}/{name}"
            expected.add(key)
            path, record = root / key, manifest.get(key)
            if not path.is_file() or not record:
                issues.append(f"missing file or manifest entry: {key}")
                continue
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1048576), b""):
                    digest.update(block)
            if (record["bytes"] != str(path.stat().st_size)
                    or record["sha256"].lower() != digest.hexdigest()):
                issues.append(f"size or SHA256 mismatch: {key}")
                continue
            verified += 1
        row["integrity_ok"] = not issues
        try:
            row.update(audit_case(root / case))
            issues.extend(row.pop("errors"))
        except (ValueError, OSError, KeyError, EOFError) as exc:
            issues.append(f"load failed: {exc}")
        row["issues"] = issues
        if issues:
            failed.append(dict(case=case, issues=issues))
        rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / "cases.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
    readable = [r for r in rows if "frames" in r]
    rates = [r["fps"] for r in readable if r["fps"] is not None]
    unexpected = sorted(set(manifest) - expected)
    duplicates = [k for k, v in Counter(e["file"] for e in entries).items() if v > 1]
    report = dict(
        manifest=manifest_file.name, manifest_entries=len(entries),
        integrity_scope="Local byte counts and SHA-256 compared with the download-time manifest",
        files_verified=verified, unexpected_manifest_entries=unexpected,
        duplicate_manifest_entries=duplicates, expected_cases=len(rows), readable_cases=len(readable),
        passed=not (failed or unexpected or duplicates) and verified == len(expected),
        failed_cases=failed,
        frames=sum(r["frames"] for r in readable),
        frames_with_myocardium=sum(r["frames_with_myocardium"] for r in readable),
        frames_with_all_labels=sum(r["frames_with_all_labels"] for r in readable),
        label_order=["background", "LV cavity", "LV myocardium", "left atrium"],
        labels_scope="All three foreground classes nonempty per frame. Annotation provenance and accuracy are unverified.",
        time_order="File order, frame indices in cases.csv are one-based",
        sequence_directions=Counter(r["order"] for r in readable),
        es_to_ed=[r["case"] for r in readable if r["order"] == "ES_to_ED"],
        fps_range=[min(rates), max(rates)] if rates else [],
        splits={split: dict(cases=sum(r["split"] == split for r in readable),
                            frames=sum(r["frames"] for r in readable if r["split"] == split))
                for split in ("train", "val", "test")})
    text = json.dumps(report, indent=2, allow_nan=False)
    (root / "audit.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return report["passed"]


if __name__ == "__main__":
    raise SystemExit(0 if audit() else 1)
