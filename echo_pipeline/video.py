"""Render only saved display PNGs and existing frame metrics, with no intensity remapping."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat

METHODS = ("DAS", "CF", "DCF", "JCF")
COLORS = dict(zip(METHODS, ("#126597", "#C75508", "#008368", "#86529C")))
FPS, COUNT = 5, 20
PREVIEW_WIDTH = 912
WIDTH, AXIS, TITLE, FOOT = 720, 72, 60, 62
INK = "#172736"
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


@lru_cache(None)
def font(size, bold=False):
    for name in ("msyhbd.ttc" if bold else "msyh.ttc", "NotoSansCJK-Regular.ttc",
                 "NotoSansSC-VF.ttf", "PingFang.ttc", "simhei.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise OSError("Install Microsoft YaHei or Noto Sans CJK for Chinese annotations")


def read_sequence(base):
    run = json.loads((base / "stage2_raw/run.json").read_text())
    if tuple(run["methods"]) != METHODS or run["metadata"]["frames"] != COUNT:
        raise ValueError("Expected four ordered 20-frame sequences")
    source = base / "stage4_bmode"
    refs = [json.loads((source / m / "display.json").read_text()) for m in METHODS]
    ref = refs[0]
    if (any(r != ref for r in refs) or ref["reference_policy"] != "shared_DAS_sequence_99.5_percentile"
            or ref["dynamic_range_db"] != 60 or ref["display_upsampling"] != 5
            or not 0 < ref["reference"] < np.inf):
        raise ValueError("Expected fixed 60 dB display and one DAS sequence reference")
    floor = {}
    with (base / "stage1_beamform/metrics.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["method"], int(row["frame"]))
            if (row["case"] != base.name or float(row["reference"]) != ref["reference"]
                    or key in floor or not 0 <= float(row["floor_fraction"]) <= 1):
                raise ValueError("Metrics or reference mismatch")
            floor[key] = float(row["floor_fraction"])
    if set(floor) != {(m, i) for m in METHODS for i in range(1, COUNT + 1)}:
        raise ValueError("Incomplete frame metrics")
    fields = ["x_mm", "z_mm", "reference", "dynamic_range_db", "frame", "method", "input_sha256"]
    grid = None
    for method in METHODS:
        for i in range(1, COUNT + 1):
            d = loadmat(source / method / f"frame_{i:04d}.mat", variable_names=fields, squeeze_me=True)
            if grid is None:
                grid = d["x_mm"], d["z_mm"]
            if (d["frame"] != i or d["method"] != method or d["reference"] != ref["reference"]
                    or d["dynamic_range_db"] != 60 or d["input_sha256"] != run["metadata"]["input_sha256"]
                    or not all(np.array_equal(d[k], v) for k, v in zip(fields[:2], grid))):
                raise ValueError(f"Shared display grid or source mismatch: {base.name} {method} {i}")
    return grid, floor


def render_frame(base, index, grid, floor, methods=METHODS, columns=2):
    """Layout accepts other ordered panel lists in future. No model runs here."""
    x, z = grid
    span = x[-1] - x[0]
    height = 2 * round(WIDTH * (z[-1] - z[0]) / span / 2)
    cell_w, cell_h = WIDTH + AXIS, TITLE + height
    rows = (len(methods) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * cell_w, rows * cell_h + FOOT), "white")
    draw = ImageDraw.Draw(canvas)
    for j, method in enumerate(methods):
        left, top = j % columns * cell_w, j // columns * cell_h
        x0, y0 = left + AXIS, top + TITLE
        draw.rectangle((left+12, top+16, left+18, top+43), COLORS.get(method, INK))
        draw.text((left+32, top+29), f"{base.name} ｜ {method} ｜ 31 TX",
                  font=font(25, True), anchor="lm", fill=INK)
        frac = floor[method, index]
        if frac > .5:
            draw.text((left+cell_w-16, top+29), f"高触底比例  high display floor: {frac:.1%}",
                      font=font(18), anchor="rm", fill="#9F3D00")
        path = base / "stage4_bmode" / method / f"frame_{index:04d}.png"
        with Image.open(path) as image:
            if image.size != (5 * len(x), 5 * len(z)):
                raise ValueError(f"Unexpected display dimensions in {path}")
            canvas.paste(image.resize((WIDTH, height), LANCZOS), (x0, y0))
        draw.text((left+AXIS/2, y0+18), "探头侧", anchor="mm", font=font(18), fill=INK)
        draw.text((left+AXIS/2, y0+45), "↓ mm", anchor="mm", font=font(17), fill=INK)
        for depth in range(20, int(z[-1])+1, 20):
            y = y0 + round((height-1)*(depth-z[0])/(z[-1]-z[0]))
            draw.line((x0-10, y, x0-1, y), INK, width=2)
            draw.text((x0-17, y), str(depth), anchor="rm", font=font(18), fill=INK)
        draw.text((left+AXIS/2, y0+height-16), "远场", anchor="mm", font=font(18), fill=INK)
        a, b = x0 + 24, y0 + height - 24
        length = round(20*(WIDTH-1)/span)
        draw.line((a, b, a+length, b), "white", width=5)
        draw.text((a+length/2, b-26), "20 mm", anchor="mm", font=font(21, True), fill="white")
    y = canvas.height-FOOT
    draw.rectangle((0, y, canvas.width, canvas.height), "#EDF3F7")
    draw.text((canvas.width/2, y+FOOT/2),
              f"帧 {index:02d}/20 ｜ 回放 5 fps ｜ 共享 DAS 参考 ｜ −60 ~ 0 dB ｜ 序列第 99.5 百分位",
              anchor="mm", font=font(24 if columns > 1 else 17), fill=INK)
    return canvas


def render(base, out):
    grid, floor = read_sequence(base)
    out.mkdir(exist_ok=True, parents=True)
    path = out / (base.name + "_comparison.mp4")
    first = render_frame(base, 1, grid, floor)
    first.save(path.with_suffix(".png"))
    preview = []
    writer = imageio_ffmpeg.write_frames(str(path), first.size, fps=FPS, codec="libx264",
             macro_block_size=1, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=9)
    writer.send(None)
    try:
        for i in range(1, COUNT + 1):
            frame = first if i == 1 else render_frame(base, i, grid, floor)
            writer.send(frame.tobytes())
            if base.name.endswith("-01"):
                small = frame.resize((PREVIEW_WIDTH, round(PREVIEW_WIDTH*frame.height/frame.width)), LANCZOS)
                preview.append(small.quantize(colors=96, dither=0))
    finally:
        writer.close()
    decoded = imageio_ffmpeg.read_frames(str(path))
    meta = next(decoded)
    if meta["size"] != first.size or meta["fps"] != FPS or first.width % 2 or (first.height-FOOT) % 2:
        raise ValueError("Unequal tiles or playback format")
    # Lossy H.264 has small rounding errors. Check each decoded tile separately.
    diff = np.abs(np.frombuffer(next(decoded), np.uint8).reshape(first.height, first.width, 3)
                  - np.asarray(first, dtype=np.int16))
    errors = [tile.mean() for row in np.split(diff[:-FOOT], 2) for tile in np.hsplit(row, 2)]
    if max(errors) > 3 or 1 + sum(1 for _ in decoded) != COUNT:
        raise ValueError("Decoded first frame or frame count mismatch")
    if preview:
        gif = path.with_suffix(".gif")
        preview[0].save(gif, save_all=True, append_images=preview[1:], duration=200, loop=0)
        with Image.open(gif) as check:
            if check.n_frames != COUNT or check.info["loop"] or check.info["duration"] != 200:
                raise ValueError("Invalid preview playback")
    print(path.name, meta["size"], "20 frames, maximum tile MAE", round(max(errors), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    for f in sorted(root.glob("*/*/stage2_raw/run.json")):
        render(f.parent.parent, root / "videos")
