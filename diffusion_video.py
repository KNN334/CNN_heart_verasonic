"""CPU-only, paired review of 31-DW B-mode inputs and diffusion outputs.

Render MP4s and lossless first-frame contact sheets. No model is loaded and
no frame-wise normalization or histogram matching is applied here.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion, map_coordinates

from cine import coords, display, records
from device_match import load_device, match_device


ROOT = Path(__file__).resolve().parent / "results"
SOURCE = ROOT / "segmentation_inputs"
CANDIDATE = ROOT / "diffusion"
WIDTH, HEIGHT, PW, PH = 1920, 1080, 456, 376
FPS, GAIN = 4, 8
LINEAR = getattr(Image, "Resampling", Image).BILINEAR
# Fixed physical rectangle matching the other A4C detail videos.
ROI = (-38, 70, 26, 122)
WHITE, MUTED, MINT, GOLD = "#f4f7fb", "#bbcbd9", "#79e7d0", "#ffc579"


@lru_cache(None)
def font(size, bold=False):
    for path in ("msyhbd.ttc" if bold else "msyh.ttc", "msyh.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/System/Library/Fonts/PingFang.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK")


def read_gray(path, shape):
    with Image.open(path) as image:
        if image.mode != "L" or image.size[::-1] != tuple(shape):
            raise ValueError(f"Expected aligned 8-bit grayscale frame: {path.name}")
        return np.array(image)


def compose(label, idx, total, frames, crop, device=None):
    base, candidate, cnn = frames
    # Take the absolute difference BEFORE resampling in signed precision.
    delta = np.abs(candidate.astype(np.int16) - base)
    difference = np.minimum(GAIN*delta, 255).astype(np.uint8)
    panels = [base, candidate, difference, cnn]
    title = [("常规 31 角", "输入", WHITE), ("扩散增强", "研究候选", MINT),
             ("绝对灰度差", f"放大 ×{GAIN}", GOLD), ("原论文 CNN", "3 角输入", WHITE)]
    if device is not None:
        raw, rf, slot, corr = device
        panels = [raw, base, candidate, cnn]
        title = [("设备原图", f"槽位 {slot}", GOLD), title[0], title[1], title[3]]
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#0a121c")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, value, size, color=WHITE, bold=False, right=False):
        draw.text((x, y), value, font=font(size, bold), fill=color,
                  anchor="rm" if right else "lm")

    text(24, 41, label, 33, MINT, True)
    heading = "扩散处理前后对照" if device is None else f"设备配对   /   RF 第 {rf} 帧    相关 {corr:.3f}"
    text(210, 41, "心尖四腔心   /   "+heading, 32, WHITE, True)
    text(WIDTH-24, 41, ("推断帧序" if device is None else "配对图")+f"    {idx:02d}  /  {total:02d}", 28, MINT, True, True)
    text(24, 543, "局部放大  ×2.5", 25, MINT, True)
    text(240, 543, "横向 −38 至 26 mm    ·    深度 70 至 122 mm", 22, MUTED)
    scale = "三个影像共用 60 dB 灰度标尺" if device is None else "设备用自身峰值    ·    其余共用 31 角峰值    ·    60 dB"
    text(WIDTH-24, 543, scale, 22, MUTED, right=True)
    for col, data in enumerate(panels):
        x = 24 + 472*col
        name, sub, color = title[col]
        draw.rectangle((x, 83, x+PW-1, 134), fill="#162536")
        text(x+14, 109, name, 26, color, True)
        text(x+PW-14, 109, sub, 22, color if col == 2 else MUTED, right=True)
        image = Image.fromarray(data)
        canvas.paste(image.resize((PW, PH), LINEAR), (x, 135))
        rx = PW / image.width
        rz = PH / image.height
        box = (x+round(rx*crop[0]), 135+round(rz*crop[1]),
               x+round(rx*crop[2]), 135+round(rz*crop[3]))
        draw.rectangle(box, outline=MINT, width=2)
        detail = image.crop(crop)
        panel_height = round(PW * detail.height / detail.width)
        canvas.paste(detail.resize((PW, panel_height), LINEAR),
                     (x, 577))
        # Draw scale bars in the margin, leaving local tissue unoccluded.
        if col == 0:
            length = round(10 * PW / (ROI[2]-ROI[0]))
            draw.line((x, 970, x+length, 970), fill=WHITE, width=3)
            text(x+length+12, 970, "10 mm", 19)
    note = (f"灰度差 = |扩散输出 − 31 角输入| × {GAIN}，超过 255 显示为白色"
            if device is None else "按图像相关性推断配对，未记录同步时间戳")
    text(WIDTH-24, 970, note, 21, GOLD, right=True)
    draw.rectangle((24, 997, WIDTH-24, 1000), fill="#314254")
    draw.rectangle((24, 997, 24+round((WIDTH-48)*idx/total), 1000), fill=MINT)
    text(24, 1037, "差异亮度只表示修改幅度，不能证明新增结构真实。" if device is None
         else "扩散处理以常规 31 角为输入，增强纹理未经解剖验证。", 23, MUTED)
    text(WIDTH-24, 1037, f"每秒 {FPS} 帧仅供慢放    ·    未按实际采集时间定标" if device is None
         else "仅显示通过筛选的配对图    ·    画面不连续", 22, MUTED, right=True)
    return canvas


def quality_panel(label, idx, total, frames, masks):
    canvas = Image.new("RGB", (1400, 766), "#0a121c")
    draw = ImageDraw.Draw(canvas)
    draw.text((30,18), label+"    /    左室分割迁移质检", fill=WHITE, font=font(29, True))
    draw.text((1370,21), f"推断帧序   {idx:02d} / {total:02d}", fill=MINT, font=font(25), anchor="rt")
    for col, (name, code, color) in enumerate((("常规 31 角", "comp31", MINT),
                                              ("扩散增强", "diffusion", GOLD))):
        x = 40+680*col
        mask = masks[code][idx-1]
        border = binary_dilation(mask) ^ binary_erosion(mask)
        tile = Image.fromarray(frames[col]).convert("RGB")
        tile.paste(color, (0, 0, tile.width, tile.height), Image.fromarray(border))
        draw.text((x,76), name+"    /    模型预测", fill=color, font=font(23))
        canvas.paste(tile, (x,117))
    draw.text((40,666), "两栏共用同一 CAMUS 分割模型。彩线为模型预测，未经人工确认，不能用作摆正或测量依据。",
              fill=WHITE, font=font(23))
    draw.text((40,712), "请观察轮廓是否断裂、遗漏或跳动。影像未逐帧调节亮度，每秒 4 帧仅供慢放。",
              fill=MUTED, font=font(21))
    return canvas


def render(source, candidate, out, pair_path=None, qc=False):
    label = source.name
    meta = json.loads((source/"grid.json").read_text(encoding="utf8"))
    total, shape = int(meta["frames"]), tuple(meta["shape_zx"])
    if (total < 1 or meta["dynamic_range_db"] != 60 or
            meta["spacing_xz_mm"] != [.25, .25] or
            meta["origin_xz_mm"] != [-80, 0] or shape != (529, 641)):
        raise ValueError("Unexpected sector grid. Check cine.py --export-inputs.")
    crop = tuple(round((p-o)/.25) for p, o in zip(ROI, [-80, 0]*2))
    folders = [source/"comp31", candidate/"diffusion", source/"cnn"]
    frames = [[read_gray(folder/f"{i:02d}.png", shape) for folder in folders]
              for i in range(1, total+1)]
    out.mkdir(exist_ok=True, parents=True)
    mode, fps = "diffusion", FPS
    numbers = list(range(1, total+1))
    devices = [None]*total
    size = (WIDTH, HEIGHT)
    if qc:
        mode, size = "qc", (1400, 766)
        with np.load(candidate/"unverified_predictions.npz") as data:
            masks = {key: data[key] for key in ("comp31", "diffusion")}
        if any(m.shape != (total, *shape) for m in masks.values()):
            raise ValueError("Predicted masks on a different grid")
    if pair_path is not None:
        indices, scores = match_device(pair_path)
        matched = np.flatnonzero(indices >= 0)
        if not len(matched):
            return None
        raw, x, z = load_device(ROOT.parent/"原始数据"/(pair_path.parent.name+".mat"))
        xx, zz = np.meshgrid(np.arange(shape[1])*.25-80., np.arange(shape[0])*.25)
        rc = coords((z, x), xx, zz, device=True)
        peak = raw.max()
        devices = [(display(map_coordinates(raw[indices[j]], rc, order=1), peak),
                    j+1, indices[j]+1, scores[j]) for j in matched]
        frames = [frames[j] for j in matched]
        numbers = (matched+1).tolist()
        mode, fps, total = "paired", 1, len(frames)
    path = out/f"{label}_{mode}.mp4"
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    with TemporaryDirectory(dir=out) as tmp:
        movie = Path(tmp)/path.name
        still = movie.with_suffix(".png")
        command = [exe, "-nostdin", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps),
                   "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-threads", "3", "-movflags", "+faststart", "-crf", "14",
                   "-preset", "veryfast", "-g", "1", "-map_metadata", "-1", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for idx, values in enumerate(frames, 1):
                panel = (quality_panel(label, idx, total, values, masks) if qc
                         else compose(label, idx, total, values, crop, devices[idx-1]))
                if panel.size != size:
                    raise ValueError("Panel size mismatch")
                if idx == 1:
                    panel.save(still)
                proc.stdin.write(panel.tobytes())
        if proc.returncode:
            raise RuntimeError("Video encoding failed")
        count, duration = imageio_ffmpeg.count_frames_and_secs(str(movie))
        if count != total or abs(duration-total/fps) > .05:
            raise RuntimeError(f"Unexpected video length: {count} frames, {duration} s")
        movie.replace(path)
        still.replace(path.with_suffix(".png"))
    print(path.name, count, "frames", duration, "s", flush=True)
    return dict(scan=label, mode=mode, path=path.name, fps=fps, frames=numbers)


def preview(out):
    """Publishable excerpt limited to the first eight frames of A4C-01."""
    prefix = out/"A4C-01_diffusion_preview"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y"]
    mp4, gif = prefix.with_suffix(".mp4"), prefix.with_suffix(".gif")
    subprocess.run(cmd + ["-i", str(out/"A4C-01_diffusion.mp4"), "-frames:v", "8",
                          "-vf", "scale=960:540:flags=lanczos", "-an", "-c:v", "libx264",
                          "-pix_fmt", "yuv420p", "-threads", "3", "-movflags", "+faststart",
                          "-crf", "14", "-g", "1", "-map_metadata", "-1", str(mp4)], check=True)
    count, duration = imageio_ffmpeg.count_frames_and_secs(str(mp4))
    if count != 8 or abs(duration-8/FPS) > .05:
        raise RuntimeError("Invalid A4C-01 preview length")
    palette = "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none"
    subprocess.run(cmd + ["-i", str(mp4), "-filter_complex", palette,
                          "-loop", "0", "-map_metadata", "-1", str(gif)], check=True)
    with Image.open(gif) as image:
        if image.n_frames != 8 or image.size != (960, 540):
            raise RuntimeError("Invalid A4C-01 GIF preview")
    print(mp4.name, gif.name, count, "frames", duration, "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", choices=["A4C-01", "A4C-02", "A4C-03"])
    parser.add_argument("--paired", action="store_true", help="Include accepted ImgData pairs from MAT")
    parser.add_argument("--qc", action="store_true", help="Include unverified masks from lv_transfer.py")
    parser.add_argument("--preview", action="store_true",
                        help="Also export first eight frames of A4C-01 at 960x540")
    args = parser.parse_args()
    if args.preview and args.scan not in (None, "A4C-01"):
        parser.error("Only A4C-01 has a preview")
    selected = [args.scan] if args.scan else ["A4C-01", "A4C-02", "A4C-03"]
    items = []
    out = CANDIDATE/"videos"
    for scan in selected:
        items.append(render(SOURCE/scan, CANDIDATE/scan, out))
        if args.qc:
            items.append(render(SOURCE/scan, CANDIDATE/scan, out, qc=True))
        if args.paired:
            row = render(SOURCE/scan, CANDIDATE/scan, out, dict(records())[scan])
            if row:
                items.append(row)
    if not args.scan:
        manifest = ROOT/"videos"/"manifest.json"
        if manifest.exists():
            for row in json.loads(manifest.read_text(encoding="utf8")):
                if row["scan"] in selected and (manifest.parent/row["path"]).is_file():
                    items.append(dict(row, path="../../videos/"+row["path"]))
        template = (ROOT.parent/"video_template.html").read_text(encoding="utf8")
        (out/"index.html").write_text(template.replace("__VIDEOS__", json.dumps(items)), encoding="utf8")
    if args.preview:
        preview(CANDIDATE/"videos")


if __name__ == "__main__":
    main()
