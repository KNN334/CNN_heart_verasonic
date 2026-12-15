"""CPU-only A4C comparisons. Run after constrained reconstruction and probe inference.

The videos use the stored 8-bit display values without gain normalization.
Only the A4C-01 zoom excerpt is intended for the project's public preview.
"""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion

from diffusion_video import font, read_gray, LINEAR, MINT, GOLD, MUTED, WHITE

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "constrained" / "videos"
SCANS = ("A4C-01", "A4C-02", "A4C-03")
N, FPS, SHAPE = 20, 4, (529, 641)
ORIGIN, PITCH = (-80., 0.), .25
ROI = (-38., 70., 26., 122.)
CROP = tuple(round((x - a)/PITCH) for x, a in zip(ROI, ORIGIN*2))
WIDTH = 1920
BG, BAND = "#0a121c", "#162536"
MASK_KEYS = ("base_comp31", "dg_comp31", "dg_full")
LABELS = (
    ("常规 31 角", "输入基线", WHITE),
    ("单帧扩散", "上一版", WHITE),
    ("域泛化扩散", "单帧", WHITE),
    ("域泛化 + RF", "射频约束", WHITE),
    ("域泛化 + 运动", "时序约束", WHITE),
    ("三项联合", "域泛化 + RF + 运动", MINT),
)
# The HTML template also recognizes the legacy "device", "paired" and "rf" modes.
VIEWS = {
    "methods": ("六路增强", "上排为常规 31 角、上一版单帧扩散与域泛化扩散。"
                "下排分别加入 RF 约束、运动约束和两种约束。各栏整段使用相同灰度标尺。"),
    "zoom": ("局部与差异", "下排放大上排标框区域。右栏将联合输出与常规 31 角的绝对灰度差放大 8 倍。"
             "亮度只表示模型的修改幅度，无法证实解剖细节。"),
    "probe": ("轮廓质检", "左、中两栏对同一输入更换分割模型，中、右两栏固定域泛化分割模型更换输入。"
              "实测没有人工标签，预测轮廓只供检查误检、断裂与跳动，不能用于测量。"),
}


def inputs(scan):
    """Validate the grid once, then load exactly the same frame numbers for all six methods."""
    source = RESULTS/"segmentation_inputs"/scan
    run = RESULTS/"constrained"/scan
    meta = json.loads((source/"grid.json").read_text(encoding="utf8"))
    if (tuple(meta["origin_xz_mm"]) != ORIGIN or meta["spacing_xz_mm"] != [PITCH, PITCH]
            or meta["axis_order"] != ["depth_z", "lateral_x"] or meta["frames"] != N
            or tuple(meta["shape_zx"]) != SHAPE or meta["dynamic_range_db"] != 60):
        raise ValueError("Expected 20 frames on the 0.25 mm Cartesian display grid from cine.py")
    folders = (source/"comp31", RESULTS/"diffusion"/scan/"diffusion",
               run/"dg", run/"rf", run/"temporal", run/"full")
    with np.load(run/"probe.npz", allow_pickle=False) as npz:
        masks = [npz[key] for key in MASK_KEYS]
    for mask in masks:
        if mask.shape != (N, *SHAPE) or not np.isin(mask, [0, 1]).all():
            raise ValueError("Expected binary probe outputs on the same frame and spatial grid")
    frames = [[read_gray(d/f"{i:02d}.png", SHAPE) for d in folders] for i in range(1, N+1)]
    return frames, np.array(masks, dtype=bool)


def text(draw, x, y, msg, size, color=WHITE, bold=False, right=False):
    draw.text((x, y), msg, font=font(size, bold), fill=color, anchor="rm" if right else "lm")


def panel(scan, i, title, height):
    canvas = Image.new("RGB", (WIDTH, height), BG)
    draw = ImageDraw.Draw(canvas)
    text(draw, 30, 40, scan, 33, MINT, True)
    text(draw, 224, 40, title, 31, WHITE, True)
    text(draw, WIDTH-30, 40, f"推断帧序    {i:02d}  /  {N}", 28, MINT, True, True)
    y = height-78
    draw.rectangle((30, y, WIDTH-30, y+3), fill="#314254")
    draw.rectangle((30, y, 30+round((WIDTH-60)*i/N), y+3), fill=MINT)
    text(draw, WIDTH-30, y+38, "每秒 4 帧仅供慢放    ·    未按采集时间定标", 22, MUTED, right=True)
    return canvas, draw


def strip(draw, x, y, width, label):
    name, subtitle, color = label
    draw.rectangle((x, y, x+width-1, y+49), fill=BAND)
    text(draw, x+15, y+25, name, 27, color, True)
    text(draw, x+width-15, y+25, subtitle, 22, color if color != WHITE else MUTED, right=True)


def methods(scan, i, frames, masks):
    canvas, draw = panel(scan, i, "心尖四腔心   /   六种处理结果", 1280)
    for j, img in enumerate(frames):
        x, y = 32 + 628*(j % 3), 80 + 564*(j // 3)
        strip(draw, x, y, 600, LABELS[j])
        canvas.paste(Image.fromarray(img).resize((600, 495), LINEAR), (x, y+50))
    text(draw, 30, 1240, "同一 RF 帧    ·    共用常规 31 角整段峰值与 60 dB 灰度标尺    ·    研究性增强", 23, MUTED)
    return canvas


def zoom(scan, i, frames, masks):
    canvas, draw = panel(scan, i, "心尖四腔心   /   深部局部与改动位置", 1080)
    # Signed subtraction on the original grid, before cropping or resizing.
    diff = np.abs(frames[5].astype(np.int16) - frames[0])
    delta = np.minimum(8*diff, 255).astype(np.uint8)
    columns = [(frames[0], LABELS[0]), (frames[1], LABELS[1]),
               (frames[5], ("三项联合", "研究候选", MINT)), (delta, ("绝对灰度差", "放大 ×8", GOLD))]
    for j, (img, label) in enumerate(columns):
        x, y = 24 + 472*j, 132
        strip(draw, x, 82, 456, label)
        tile = Image.fromarray(img)
        canvas.paste(tile.resize((456, 376), LINEAR), (x, y))
        box = tuple(round(a+b*c/d) for a, b, c, d in
                    zip((x, y)*2, CROP, (456, 376)*2, tile.size*2))
        draw.rectangle(box, outline=MINT, width=2)
        canvas.paste(tile.crop(CROP).resize((456, 370), LINEAR), (x, 577))
    text(draw, 24, 542, "局部放大  ×2.5", 25, MINT, True)
    text(draw, 255, 542, "横向 −38 至 26 mm    ·    深度 70 至 122 mm", 22, MUTED)
    text(draw, WIDTH-24, 542, "前三栏共用 60 dB 灰度标尺", 22, MUTED, right=True)
    draw.line((24, 973, 24+round(10*456/(ROI[2]-ROI[0])), 973), fill=WHITE, width=3)
    text(draw, 108, 973, "10 mm", 19)
    text(draw, WIDTH-24, 973, "灰度差 = |三项联合 − 常规 31 角| × 8，最大显示为 255", 22, GOLD, right=True)
    text(draw, 30, 1040, "差异亮度只表示改动幅度，不能证明新增结构真实。", 23, MUTED)
    return canvas


def probe(scan, i, frames, masks):
    canvas, draw = panel(scan, i, "左室分割质检   /   未经人工验证的预测轮廓", 796)
    titles = [("常规 31 角", "原分割模型", GOLD), ("常规 31 角", "域泛化分割模型", MINT),
              ("三项联合", "域泛化分割模型", MINT)]
    for j, (img, label) in enumerate(zip((frames[0], frames[0], frames[5]), titles)):
        x = 32 + 628*j
        strip(draw, x, 80, 600, label)
        tile = Image.fromarray(img).convert("RGB")
        mask = masks[j, i-1]
        border = binary_dilation(mask) ^ binary_erosion(mask)
        tile.paste(label[2], (0, 0, *tile.size), Image.fromarray(border))
        canvas.paste(tile.resize((600, 495), LINEAR), (x, 130))
        if not mask.any():
            text(draw, x+10, 161, "预测为空", 23, GOLD)
    text(draw, 32, 674, "左栏与中栏比较分割模型， 中栏与右栏比较输入图像。请留意轮廓断裂、漏分和位置跳动。", 25, WHITE)
    text(draw, 30, 756, "缺少实测人工标注，彩线仅供质检，不能作为测量依据。", 23, MUTED)
    return canvas


def check_video(path, length, fps):
    count, duration = ff.count_frames_and_secs(str(path))
    if count != length or abs(duration-length/fps) > .05:
        raise RuntimeError(f"{path.name}: unexpected {count} frames in {duration} seconds")


FF = [ff.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error"]
ENC = ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "3", "-g", "1",
       "-movflags", "+faststart", "-crf", "14", "-preset", "veryfast", "-map_metadata", "-1"]


def encode(scan, frames, masks, renderer, out):
    mode = renderer.__name__
    path = out/f"{scan}_{mode}.mp4"
    with TemporaryDirectory(dir=out) as tmp:
        movie = Path(tmp)/path.name
        still = movie.with_suffix(".png")
        first = renderer(scan, 1, frames[0], masks)
        first.save(still)
        args = FF + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{first.width}x{first.height}",
                     "-r", str(FPS), "-i", "-"] + ENC + [str(movie)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for i, frame in enumerate(frames, 1):
                p = first if i == 1 else renderer(scan, i, frame, masks)
                if p.size != first.size or p.mode != "RGB":
                    raise ValueError("Inconsistent frame geometry")
                proc.stdin.write(p.tobytes())
        if proc.returncode:
            raise RuntimeError("Video encoding failed for "+mode)
        check_video(movie, N, FPS)
        movie.replace(path)
        still.replace(path.with_suffix(".png"))
    print(path.name, N, "frames", flush=True)
    return dict(scan=scan, mode=mode, path=path.name, fps=FPS, frames=list(range(1, N+1)))


def preview(out):
    """Export only the first eight zoom panels of A4C-01 at half size."""
    with TemporaryDirectory(dir=out) as tmp:
        movie = Path(tmp)/"A4C-01_constrained_preview.mp4"
        gif = movie.with_suffix(".gif")
        subprocess.run(FF + ["-i", str(out/"A4C-01_zoom.mp4"), "-frames:v", "8",
                             "-vf", "scale=960:540:flags=lanczos"] + ENC + [str(movie)], check=True)
        check_video(movie, 8, FPS)
        palette = "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none"
        subprocess.run(FF + ["-i", str(movie), "-filter_complex", palette, "-loop", "0",
                             "-map_metadata", "-1", str(gif)], check=True)
        with Image.open(gif) as im:
            if im.n_frames != 8 or im.size != (960, 540):
                raise ValueError("Invalid preview GIF")
        movie.replace(out/movie.name)
        gif.replace(out/gif.name)
    print(movie.name, gif.name, "8 frames", flush=True)


def existing_tracks(scans):
    """Use only the frame numbers recorded by the original review pipeline."""
    manifest = RESULTS/"videos"/"manifest.json"
    if not manifest.exists():
        return
    for row in json.loads(manifest.read_text(encoding="utf8")):
        scan, mode = row["scan"], row["mode"]
        if scan not in scans or mode not in ("rf", "device", "detail"):
            continue
        if row["path"] != f"{scan}_{mode}.mp4":
            raise ValueError("Unexpected file name in video manifest")
        if row["frames"] != sorted(set(row["frames"])) or not set(row["frames"]) <= set(range(1, N+1)):
            raise ValueError("Unexpected RF frame numbers")
        path = manifest.parent/row["path"]
        if path.is_file():
            check_video(path, len(row["frames"]), row["fps"])
            yield dict(row, path="../../videos/"+path.name)
        # Use the original device pair indices for the optional diffusion comparison.
        paired = RESULTS/"diffusion"/"videos"/f"{scan}_paired.mp4"
        if mode == "device" and paired.is_file():
            check_video(paired, len(row["frames"]), row["fps"])
            yield dict(row, mode="paired", path="../../diffusion/videos/"+paired.name)


def viewer(items, out):
    html = (ROOT/"video_template.html").read_text(encoding="utf8")
    for marker, value in [("const names={", 0), ("const descriptions={", 1)]:
        if html.count(marker) != 1:
            raise ValueError("Unexpected viewer template")
        fields = json.dumps({k: v[value] for k, v in VIEWS.items()}, ensure_ascii=False)[1:-1]
        html = html.replace(marker, marker+fields+",")
    if html.count("__VIDEOS__") != 1:
        raise ValueError("Missing video metadata placeholder")
    content = json.dumps(items, ensure_ascii=True)
    html = html.replace("__VIDEOS__", content).replace('rf:"全扇区"', 'rf:"原六路重建"')
    html = html.replace('detail:"局部放大"', 'detail:"原六路局部"')
    html = html.replace("心脏超声 · 重建对比", "心尖四腔心 · 扩散与轮廓对比")
    (out/"index.html").write_text(html, encoding="utf8")
    (out/"manifest.json").write_text(content, encoding="utf8")
    print(out/"index.html", len(items), "tracks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Also make the short A4C-01 preview")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    items = []
    for scan in SCANS:
        frames, masks = inputs(scan)
        for renderer in (methods, zoom, probe):
            items.append(encode(scan, frames, masks, renderer, OUTPUT))
        if scan == "A4C-03":
            # Show the two largest adjacent changes of the joint model in context.
            sheet = Image.new("RGB", (WIDTH, 3*658))
            for j in range(3):
                view = probe(scan, 16+j, frames[15+j], masks)
                sheet.paste(view.crop((0, 0, WIDTH, 658)), (0, j*658))
            sheet.save(OUTPUT/"A4C-03_frames16-18.png")
    items.extend(existing_tracks(SCANS))
    viewer(items, OUTPUT)
    if args.preview:
        preview(OUTPUT)


if __name__ == "__main__":
    main()
