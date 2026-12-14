"""Render offline same-RF comparisons and a separate ImgData matched gallery."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

from device_match import load_device, match_device

ROOT = Path(__file__).resolve().parent
RES = ROOT/'results'
OUT = RES/'videos'
METHODS = ('comp31', 'standard', 'cnn', 'moco31', 'edge', 'edge_soft')
LABELS = dict(comp31='常规 31 角', standard='常规 3 角', cnn='作者 CNN',
              moco31='相位补偿 31 角', edge='边缘加权 31 角',
              edge_soft='边缘 + 温和相干', device='设备原图  ImgData')
SUB = dict(comp31='RF 基线', standard='CNN 同输入', cnn='3 角输入',
           moco31='MoCo31', edge='Edge31', edge_soft='Edge + Soft')
VIEWS = ('A4C', 'A2C', 'PLAX', 'PSAX')
W, H = 1800, 1192
PW, PH = 576, 468
WHITE, MUTED, MINT, ORANGE = '#f3f7fa', '#b8c7d9', '#69e5c7', '#ffbf75'
DR = 60.


def records():
    counts = Counter()
    for path in sorted(RES.glob('*/iq.npz')):
        view = path.parent.name.split('_')[-1].upper()
        view = view if view in VIEWS else 'SCAN'
        counts[view] += 1
        yield f'{view}-{counts[view]:02d}', path


def sources(path):
    """Return linear envelopes on their own grids. Check time before comparing."""
    with np.load(path) as src:
        slots = src['slot']
        native = (src['radius_mm'], src['theta_rad'])
        signals = {key: (abs(src[key]), native) for key in METHODS[:4]}
    with np.load(RES/'aperture'/path.parent.name/'dense.npz') as edge:
        np.testing.assert_array_equal(slots, edge['slot'])
        fine = (edge['radius_mm'], edge['theta_rad'])
        base = edge['moco31']
        signals['edge'] = abs(base), fine
        signals['edge_soft'] = abs(.5*(base + edge['cf31'])), fine
    if not all(len(env) == len(slots) and np.isfinite(env).all()
               for env, _ in signals.values()):
        raise ValueError('Invalid time dimension or amplitude')
    return signals


def coords(grid, x, z, device=False):
    a, b = grid
    v, u = (z, x) if device else (np.hypot(x, z), np.arctan2(x, z))
    return np.stack([(v-a[0])/(a[1]-a[0]), (u-b[0])/(b[1]-b[0])])


def display(env, peak):
    if peak <= 0:
        raise ValueError('Missing reference')
    db = 20*np.log10(np.maximum(env/peak, 1.e-6))
    return np.clip(np.rint(255*(1 + db/DR)), 0, 255).astype('uint8')


@lru_cache(None)
def font(size, bold=False):
    for name in (('msyhbd.ttc' if bold else 'msyh.ttc'), 'msyh.ttc',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                 '/System/Library/Fonts/PingFang.ttc'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError('Install Microsoft YaHei or Noto Sans CJK to label the videos')


def video_writer(path, fps):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-loglevel', 'error', '-y',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps),
           '-i', '-', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
           '-threads', '4', '-movflags', '+faststart', '-crf', '15', '-preset',
           'veryfast', '-g', '1', '-map_metadata', '-1', str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def gif_preview(video):
    """Build a silent, reduced-size README preview from the rendered excerpt."""
    import imageio_ffmpeg
    colors = ('scale=960:-2:flags=lanczos,split[a][b];'
              '[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error',
                    '-nostdin', '-y', '-i', str(video), '-filter_complex',
                    colors, '-loop', '0', str(video.with_suffix('.gif'))], check=True)


def export_inputs(label, signals):
    """Unlabelled same-coordinate 8-bit images, never a segmentation ground truth."""
    folder = RES/'segmentation_inputs'/label
    folder.mkdir(parents=True, exist_ok=True)
    x = np.arange(-80.,80.01,.25)
    z = np.arange(0.,132.01,.25)
    xx,zz = np.meshgrid(x,z)
    radius,theta = np.hypot(xx,zz),np.arctan2(xx,zz)
    peak = float(signals['comp31'][0].max())
    valid = np.ones_like(xx, dtype=bool)
    for key in METHODS:
        env,(r,t) = signals[key]
        valid &= (radius>=r[0]) & (radius<=r[-1]) & (theta>=t[0]) & (theta<=t[-1])
    Image.fromarray(valid.astype('uint8')*255).save(folder/'sector.png')
    for key in METHODS:
        out = folder/key
        out.mkdir(exist_ok=True)
        env,grid = signals[key]
        rc = coords(grid,xx,zz)
        for k,frame in enumerate(env,1):
            mapped = map_coordinates(frame,rc,order=1)
            mapped[~valid] = 0
            Image.fromarray(display(mapped,peak)).save(out/f'{k:02d}.png')
    meta = dict(origin_xz_mm=[x[0], z[0]],spacing_xz_mm=[.25,.25],
                shape_zx=[len(z),len(x)], axis_order=['depth_z','lateral_x'],
                dynamic_range_db=DR, peak_comp31=peak, methods=METHODS,
                frames=len(signals['comp31'][0]),
                labels='None. sector.png is a field of view mask only.')
    (folder/'grid.json').write_text(json.dumps(meta, indent=2),encoding='utf8')


def render(label, signals, mode, indices, scores, dest=OUT, subset=None):
    device = mode == 'device'
    methods = ('device','comp31','cnn','standard','moco31','edge') if device else METHODS
    frames = (np.flatnonzero(indices >= 0) if device
              else np.arange(len(signals['comp31'][0])))
    if subset is not None:
        frames = frames[:subset]
    if not len(frames):
        return None
    fps = 1 if device else 4
    title = {'rf':'同一帧 RF 的六种重建', 'detail':'深部局部对照',
             'device':'设备原图与重建  /  图像推断配对'}[mode]
    path = dest/f'{label}_{mode}.mp4'
    detail = mode == 'detail'
    step = (64. if detail else 164.)/PW
    x, z = np.meshgrid((np.arange(PW)+.5-PW/2)*step + (-6 if detail else 0),
                       (np.arange(PH)+.5)*step + (70 if detail else 0))
    maps = {key:coords(signals[key][1], x, z, key=='device') for key in methods}
    peak = float(signals['comp31'][0].max())
    device_peak = float(signals['device'][0].max()) if device else None
    with video_writer(path, fps) as proc:
        for idx in frames:
            canvas = Image.new('RGB', (W,H), '#09111c')
            draw = ImageDraw.Draw(canvas)

            def text(x0, y0, msg, size, color=WHITE, bold=False, right=False):
                draw.text((x0,y0), msg, fill=color, font=font(size,bold),
                          anchor='rm' if right else 'lm')

            text(24, 39, label, 31, MINT, True)
            text(199, 39, title, 31, WHITE, True)
            if device:
                text(W-26,39, f'RF {idx+1:02d}    /    设备槽 {indices[idx]+1:02d}    /    r = {scores[idx]:.3f}',
                     25, ORANGE, right=True)
            else:
                text(W-26,39,f'推断帧序   {idx+1:02d}  /  {len(signals["comp31"][0]):02d}',
                     25, MINT, True, True)
            for j, key in enumerate(methods):
                left, top = 24 + 588*(j%3), 80 + 528*(j//3)
                color = MINT if key=='cnn' else ORANGE if key=='device' else WHITE
                draw.rectangle((left,top,left+PW-1,top+47),fill='#172637')
                text(left+16,top+24,LABELS[key],25,color,True)
                subtitle = '原检测缓冲' if key=='device' else SUB[key]
                text(left+PW-14,top+24,subtitle,20,MUTED,right=True)
                k = indices[idx] if key=='device' else idx
                env = map_coordinates(signals[key][0][k],maps[key],order=1,mode='constant')
                panel = Image.fromarray(display(env,device_peak if key=='device' else peak))
                canvas.paste(panel,(left,top+48))
                bar = int(round(10/step))
                draw.rectangle((left+7,top+475,left+bar+103,top+510),fill='#09111c')
                draw.line((left+15,top+493,left+15+bar,top+493),fill=WHITE,width=3)
                text(left+bar+22,top+493,'10 mm',18)
            note = ('仅显示高相关配对  ·  非连续时序  ·  原图独立定标' if device else
                    'x −38 至 26 mm   ·   深度 70 至 122 mm' if detail else
                    '同源 RF   ·   连续重建   ·   4 帧/秒仅供回放')
            text(24,1159,note,22,MUTED)
            text(W-24,1159,'60 dB   /   RF 共用整段常规 31 角峰值',22,MUTED,right=True)
            if not device:
                draw.rectangle((24,1128,24+int((W-48)*(idx+1)/len(signals['comp31'][0])),1131),fill=MINT)
            proc.stdin.write(canvas.tobytes())
            if idx == frames[0]:
                canvas.resize((1080,715),Image.LANCZOS).save(dest/f'{path.stem}.png')
    if proc.returncode:
        raise RuntimeError('FFmpeg failed: '+path.name)
    return dict(scan=label,mode=mode,path=path.name,fps=fps,frames=(frames+1).tolist())


def build(label, path, excerpt=False):
    signals = sources(path)
    indices,scores = match_device(path)
    if np.any(indices >= 0):
        img, x, z = load_device(ROOT/'原始数据'/(path.parent.name+'.mat'))
        signals['device'] = img, (z, x)
    modes = ['rf','device'] + (['detail'] if label.startswith('A4C') else [])
    dest = OUT/'excerpt' if excerpt else OUT
    dest.mkdir(parents=True,exist_ok=True)
    for mode in modes:
        if excerpt and mode == 'detail':
            continue
        row = render(label,signals,mode,indices,scores,dest,8 if excerpt else None)
        if row:
            if excerpt:
                gif_preview(dest/row['path'])
            print(row['path'],len(row['frames']),flush=True)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--excerpt',action='store_true',help='A4C-01 preview clips only')
    parser.add_argument('--export-inputs',action='store_true',
                        help='Export clean A2C/A4C B-mode PNGs only')
    args = parser.parse_args()
    if args.export_inputs:
        selected = [(k,p) for k,p in records() if k.startswith(('A4C-', 'A2C-'))]
        if not selected or args.excerpt:
            parser.error('Use --export-inputs alone with reconstructed A2C or A4C data')
        for label,path in selected:
            export_inputs(label,sources(path))
            print(label,flush=True)
        return
    videos = []
    for label,path in sorted(records(),key=lambda p: ('A4C' not in p[0],p[0])):
        if args.excerpt and label != 'A4C-01':
            continue
        videos.extend(build(label,path,args.excerpt))
    if not videos:
        raise FileNotFoundError('Run reconstruct.py and enhance.py --edge first')
    if not args.excerpt:
        content = json.dumps(videos,ensure_ascii=True,allow_nan=False)
        template = (ROOT/'video_template.html').read_text('utf8')
        if template.count('__VIDEOS__') != 1:
            raise ValueError('Invalid viewer template')
        (OUT/'index.html').write_text(template.replace('__VIDEOS__',content),encoding='utf8')
        (OUT/'manifest.json').write_text(content,encoding='utf8')


if __name__ == '__main__':
    main()
