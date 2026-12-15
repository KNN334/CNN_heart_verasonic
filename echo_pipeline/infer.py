"""Frozen structural enhancement of selected-method native B-mode frames.

No optimization, adaptive normalization, or checkpoint selection is performed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
import torch

from . import PROTOCOL_VERSION, VIEWS
from .coherence import require_method
from .dg import EdgeResidual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--view", required=True, choices=VIEWS)
    parser.add_argument("--method", required=True, choices=["DAS", "CF", "DCF", "JCF"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    require_method(args.method)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["protocol"] != PROTOCOL_VERSION or checkpoint["target_data_used"] is not False or
            checkpoint["source_views"] != ["A2C", "A4C"]):
        raise ValueError("Checkpoint does not match current source-only protocol")
    model = EdgeResidual(checkpoint["residual_bound"]).to(args.device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    files = sorted(args.input_dir.glob("frame_*.mat"))
    if not files:
        raise FileNotFoundError("No native B-mode frames")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for file in files:
            data = loadmat(file)
            image = data["bmode_native"].astype(np.float32)
            if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("Input must use the frozen [0,1] B-mode display convention")
            predicted = model(torch.from_numpy(image)[None, None].to(args.device))[0][0, 0].cpu().numpy()
            valid = data["valid"].astype(bool)
            predicted[~valid] = image[~valid]
            savemat(args.output_dir / file.name, dict(bmode_native=predicted,
                residual=predicted-image, valid=valid.astype(np.uint8),
                x_mm=data["x_mm"], z_mm=data["z_mm"], method=args.method, view=args.view,
                protocol=PROTOCOL_VERSION, source_manifest_sha256=checkpoint["source_manifest_sha256"]))
    (args.output_dir / "inference.json").write_text(json.dumps(dict(
        view=args.view, method=args.method,
        source_manifest_sha256=checkpoint["source_manifest_sha256"],
        model_selection="source_validation_only", target_optimization=False,
        scope="cross_device_same_view" if args.view in ("A2C", "A4C") else "exploratory_unseen_view",
        interpretation="edge enhancement, physical resolution unproven"), indent=2))


if __name__ == "__main__":
    main()
