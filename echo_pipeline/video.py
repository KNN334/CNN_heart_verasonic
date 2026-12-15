"""Synchronized shared-scale comparison. Five stored frames per playback second."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat


def render(base, out):
    run = json.loads((base / 'stage2_raw/run.json').read_text())
    methods = run['methods']
    source = base / 'stage4_bmode'
    refs = [json.loads((source / m / 'display.json').read_text()) for m in methods]
    if any(r != refs[0] for r in refs) or refs[0]['reference_policy'] != 'shared_DAS_sequence_99.5_percentile':
        raise ValueError('Expected shared DAS scale')
    d = loadmat(source / 'DAS/frame_0001.mat', variable_names=['x_mm','z_mm'], squeeze_me=True)
    span = d['x_mm'][-1] - d['x_mm'][0]
    w = 672
    h = 2 * round(w * (d['z_mm'][-1] - d['z_mm'][0]) / span / 2)
    columns = 2 if len(methods) == 4 else len(methods)
    rows = len(methods) // columns
    size = (w * columns, rows * (h + 42) + 42)
    out.mkdir(exist_ok=True, parents=True)
    path = out / (base.name + '_comparison.mp4')
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=5, codec='libx264',
             macro_block_size=1, pix_fmt_in='rgb24', pix_fmt_out='yuv420p', quality=9)
    font = ImageFont.truetype('arial.ttf', 21)
    small = ImageFont.truetype('arial.ttf', 17)
    count = run['metadata']['frames']
    writer.send(None)
    try:
        for i in range(1, count + 1):
            canvas = Image.new('RGB', size, '#101b26')
            draw = ImageDraw.Draw(canvas)
            for j, method in enumerate(methods):
                left, top = j % columns * w, j // columns * (h + 42)
                draw.text((left+22,top+10), f'{base.name}     {method}     |     31 TX', font=font, fill='white')
                with Image.open(source / method / f'frame_{i:04d}.png') as image:
                    canvas.paste(image.resize((w,h), getattr(Image, "Resampling", Image).LANCZOS), (left,top+42))
                draw.line((left+24, top+h+12, left+24+round(20*w/span), top+h+12), fill='white', width=3)
                draw.text((left+24, top+h-14), '20 mm', fill='white', font=small)
            draw.text((22,size[1]-32), f'Stored frame {i:02d} / {count}     |     Playback 5 fps     |     Shared DAS reference     |     -60 to 0 dB', fill='white', font=small)
            if i == 1:
                canvas.save(path.with_suffix('.png'))
            writer.send(canvas.tobytes())
    finally:
        writer.close()
    decoded = imageio_ffmpeg.read_frames(str(path))
    assert next(decoded)['size'] == size and sum(1 for _ in decoded) == count
    print(path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    for f in sorted(root.glob('*/*/stage2_raw/run.json')):
        render(f.parent.parent, root / 'videos')
