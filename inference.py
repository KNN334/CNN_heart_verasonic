"""Run the authors' pretrained complex CNN and reproduce their single-frame demo.

The input is three beamformed complex IQ images on the depth-by-angle grid.
The model does not accept raw channel RF data or log-compressed B-mode images.
"""

import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "author" / "model" / "model.onnx"
INPUT_SHAPE = (480, 192)


class Reconstructor:
    """Keep a single ONNX session for the whole sequence."""

    def __init__(self):
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(MODEL), options, providers=providers)
        self.real, self.imag = [item.name for item in self.session.get_inputs()]

    def predict(self, iq: np.ndarray) -> np.ndarray:
        """Map [3, depth, angle] to [depth, angle] complex64 without gain changes."""
        iq = np.asarray(iq)
        if iq.ndim != 3 or iq.shape[0] != 3 or not np.iscomplexobj(iq):
            raise ValueError("Expected three complex IQ images with shape (3, h, w)")
        h, w = iq.shape[1:]
        rows, cols = INPUT_SHAPE
        if not (0 < h <= rows and 0 < w <= cols):
            raise ValueError(f"Image shape {(h, w)} is outside the trained grid {INPUT_SHAPE}")
        iq = iq.astype(np.complex64, copy=False)
        if not np.isfinite(iq).all():
            raise ValueError("IQ contains NaN or infinity")

        # author/utils.py mirrors the edge samples themselves. Only the deep
        # end is extended axially, and the extra column for odd gaps is right.
        left = (cols - w) // 2
        padding = ((0, 0), (0, rows - h), (left, cols - w - left))
        data = np.pad(iq, padding, mode="symmetric")[None]
        feed = {self.real: np.ascontiguousarray(data.real),
                self.imag: np.ascontiguousarray(data.imag)}
        real, imag = self.session.run(None, feed)
        output = real[0, 0, :h, left:left + w] + 1j * imag[0, 0, :h, left:left + w]
        if output.shape != (h, w) or not np.isfinite(output).all():
            raise RuntimeError("Unexpected shape or non-finite values in CNN output")
        return output


def bmode(iq: np.ndarray, dr: float = 60) -> np.ndarray:
    """Match the demo's 8-bit display, normalizing each image to its own peak."""
    if dr <= 0:
        raise ValueError("Dynamic range must be positive")
    amplitude = np.abs(iq)
    peak = amplitude.max()
    if peak == 0:
        return np.zeros(amplitude.shape, dtype=np.uint8)
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(amplitude / peak) + dr
    return (255 * np.clip(db, 0, dr) / dr).astype(np.uint8)


def run_demo():
    """Evaluate the single supplied simulation against its frozen 31-DW image."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    def load(name):
        with h5py.File(ROOT / "author" / "data" / f"{name}.h5", "r") as f:
            return f["data"][:]

    iq = load("data_iq_3dw")
    ref = load("data_iq_ref")
    standard = iq.mean(axis=0)
    model = Reconstructor()
    start = perf_counter()
    cnn = model.predict(iq)
    elapsed = perf_counter() - start

    reference = bmode(ref) / 255.0
    report = {
        "reference": "Author demo, one simulated frame, frozen 31-DW compounding",
        "evaluation": "60 dB B-mode, independent image peaks, uint8 / 255, full polar grid, 7x7 SSIM",
        "shape": list(ref.shape),
        "input_real_equals_imag": np.array_equal(iq.real, iq.imag),
        "reference_real_equals_imag": np.array_equal(ref.real, ref.imag),
        "provider": model.session.get_providers()[0],
        "inference_seconds": elapsed,
    }
    for label, frame in (("standard", standard), ("cnn", cnn)):
        image = bmode(frame) / 255.0
        report[label] = {
            "psnr_db": float(peak_signal_noise_ratio(reference, image, data_range=1)),
            "ssim": float(structural_similarity(reference, image, data_range=1, win_size=7)),
        }

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "author_demo.npz", standard=standard, cnn=cnn,
                        ref=ref, grid_x=load("grid_x"), grid_z=load("grid_z"))
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / "author_demo.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return report


if __name__ == "__main__":
    run_demo()
