"""Build the offline viewer and a Chinese overview, including all local scans."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate import OUT, Cartesian, METHODS, STEP
from inference import ROOT, bmode

LANCZOS = getattr(Image, 'Resampling', Image).LANCZOS

LABELS = ['常规复合 · 3 角', '复数 CNN · 3 角', '常规复合 · 31 角', '相位补偿 · 31 角']
COLORS = ['#375997', '#007b71', '#4f5a6b', '#4f5a6b']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def mean_row(rows):
    if not rows:
        return None
    result = {}
    for key in rows[0]:
        if 'ssim' in key or 'mepd' in key:
            values = [r[key] for r in rows if r[key] is not None]
            result[key] = float(np.mean(values)) if values else None
    return result


def groups_for(records):
    """Only include sequences with measured frame pairs in motion comparisons."""
    scans = [r['summary'] for r in records]
    active = [s for s in scans if not s['near_static'] and s['pairs']]
    a4c = [s for s in active if s['view'].upper() == 'A4C']
    return {'a4c': a4c, 'dynamic': active, 'all': scans}


def triptych():
    with np.load(OUT/'author_demo.npz') as d:
        x, z = d['grid_x']*1000, d['grid_z']*1000
        grid = Cartesian(np.hypot(x[:, 0],z[:, 0]), np.arctan2(x[0],z[0]))
        images = [bmode(grid.envelope(d[k])) for k in ('standard','cnn','ref')]
    Image.fromarray(np.hstack(images)).save(OUT/'author_demo.png')
    return images


def render_scan(folder):
    summary = json.loads((folder/'summary.json').read_text(encoding='utf8'))
    meta = json.loads((folder/'metadata.json').read_text(encoding='utf8'))
    record = dict(summary=summary, frames=read_csv(folder/'frames.csv'), vectors=[])
    record['events'] = meta['input_events']
    with np.load(folder/'iq.npz') as data:
        grid = Cartesian(data['radius_mm'],data['theta_rad'])
        record['radii'] = data['radius_mm'][[0,-1]].tolist()
        seqs = [data[k] for k in METHODS]
    for i, frames in enumerate(zip(*seqs)):
        # Log-compression uses each polar image's own peak. The black
        # surround is outside the evaluated grid and excluded from metrics.
        images = []
        for a in frames:
            env = grid.envelope(a)
            db = 20*np.log10(np.maximum(env/abs(a).max(),1e-5))
            images.append((255*np.clip(1+db/60,0,1)).astype('uint8'))
        Image.fromarray(np.hstack(images)).save(folder/f'bmode_{i+1:02d}.png', compress_level=3)
    record['size'] = [len(grid.x), len(grid.z)]
    if summary['pairs']:
        record['pairs'] = read_csv(folder/'pairs.csv')
        with np.load(folder/'motion.npz') as d:
            x, z = [(d[axis+'_mm']-coord[0])/STEP for axis,coord in (('x',grid.x),('z',grid.z))]
            vec = np.stack([x[None].repeat(summary['pairs'], axis=0),
                            z[None].repeat(summary['pairs'], axis=0)] +
                           [d[m+'_'+a+'_mm']/STEP for m in METHODS for a in ('dx','dz')], axis=-1)
            for i, use in enumerate(d['common_valid']):
                record['vectors'].append(vec[i][use].astype(float).round(3).tolist())
    else:
        record['pairs'] = []
    print('Rendered', folder.name, flush=True)
    return record


def font(size, bold=False):
    for name in (('msyhbd.ttc' if bold else 'msyh.ttc'), 'NotoSansCJK-Regular.ttc',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','simhei.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError('Install Microsoft YaHei or Noto Sans CJK for the summary figure.')


def figure(groups, demo, images):
    rows = groups['a4c'] or groups['dynamic'] or groups['all']
    summary = mean_row(rows)
    first = rows[0]['scan']
    all_rows = groups['all']
    count, frames = len(all_rows), sum(s['frames'] for s in all_rows)
    group_label = '动态 A4C' if groups['a4c'] else ('动态序列' if groups['dynamic'] else '实测序列')
    board = Image.new('RGB',(1760,1250),'#f6f8fb')
    draw = ImageDraw.Draw(board)
    navy, gray, teal = '#10273f', '#445970', '#00786c'
    def txt(x,y,text,size=25,col=navy,bold=False,anchor='lt'):
        draw.text((x,y),text,fill=col,font=font(size,bold),anchor=anchor)
    def rule(y):
        draw.line((60,y,1700,y),fill='#cdd8e3',width=2)
    txt(60,44,'心脏发散波重建与散斑追踪',47,navy,True)
    txt(1698,59,f'Verasonics   /   {count} 组实测序列   /   {frames} 帧',25,gray,False,'rt')
    rule(126)
    txt(60,157,'01    作者公开仿真示例',31,navy,True)
    txt(510,166,'单帧  ·  与冻结时刻 31 角参考图比较  ·  60 dB',24,gray)
    for i, (name, im) in enumerate(zip(['常规复合 · 3 角','复数 CNN · 3 角','冻结参考 · 31 角'],images)):
        x = 60 + i*365
        board.paste(Image.fromarray(im).resize((349,286),LANCZOS),(x,218))
        txt(x+175,523,name,24,COLORS[i],True,'mt')
    txt(1198,253,'方法',23,gray)
    txt(1485,253,'PSNR',23,gray,False,'rt')
    txt(1686,253,'SSIM',23,gray,False,'rt')
    for i, label in enumerate(['standard','cnn']):
        y = 322+i*63
        txt(1198,y,['常规','CNN'][i],27,COLORS[i],True)
        txt(1485,y,f"{demo[label]['psnr_db']:.2f} dB",27,navy,True,'rt')
        txt(1686,y,f"{demo[label]['ssim']:.3f}",27,navy,True,'rt')
    txt(1198,459,'仅反映作者提供的单帧。',23,gray)
    rule(587)
    txt(60,622,'02    本地'+group_label,31,navy,True)
    txt(1698,629,f'示图取自报告中第 {all_rows.index(rows[0])+1} 组的推断首帧  ·  60 dB',24,gray,False,'rt')
    with Image.open(OUT/first/'bmode_01.png') as im:
        w = im.width//4
        for i, caption in enumerate(LABELS):
            x = 60+i*414
            tile = im.crop((w*i,0,w*(i+1),im.height)).resize((398,327),LANCZOS)
            board.paste(tile,(x,684))
            txt(x+199,1031,caption,24,COLORS[i],True,'mt')
    a,b = [summary[m+'_ssim_vs_moco31'] for m in ('standard','cnn')]
    u,v = [summary[m+'_mepd_mm_vs_moco31'] for m in ('standard','cnn')]
    motion = (f'位移端点平均差分别为 {u:.3f} 和 {v:.3f} mm。'
              if u is not None and v is not None else '未计算帧间位移。')
    txt(60,1103,f'{len(rows)} 组{group_label}均值    |    常规与 CNN 的 SSIM 分别为 {a:.3f} 和 {b:.3f}，'+motion,28,navy,True)
    txt(60,1171,'本地对照来自同帧 31 角相位补偿。两项指标只反映方法间的一致性，无法判断真实心肌位移误差。',25,gray)
    board.save(OUT/'overview.png')


def simulation_section():
    """Keep the local experiment separate from the author model and in vivo data."""
    folder = OUT / 'camus94_earlystop'
    if not all((folder/name).is_file() for name in ('evaluation.json','training.json','examples.npz')):
        return ''
    result = json.loads((folder/'evaluation.json').read_text(encoding='utf8'))
    log = json.loads((folder/'training.json').read_text(encoding='utf8'))
    metrics = result['metrics']
    with np.load(folder/'examples.npz') as examples:
        patches = examples['images']
    # The first three test cases are displayed in file order, without ranking.
    board = Image.new('RGB', (1460, 670), '#f6f8fb')
    draw = ImageDraw.Draw(board)
    navy, gray, teal = '#10273f', '#445970', '#00786c'
    def txt(x,y,text,size=22,col=navy,bold=False,anchor='lt'):
        draw.text((x,y),text,fill=col,font=font(size,bold),anchor=anchor)
    txt(34,32,'测试病例的首帧图块',28,navy,True)
    for j,name in enumerate(('常规 3 角','局部 CNN','冻结 31 角')):
        txt(200+174*j,95,name,22,gray,False,'mt')
    for i,case in enumerate(patches):
        y = 134+i*173
        txt(32,y+69,log['cases']['test'][i][-4:],21,gray)
        for j,patch in enumerate(case):
            board.paste(Image.fromarray(patch).resize((163,163), Image.NEAREST), (118+j*174,y))
    txt(722,32,'训练与验证误差',28,navy,True)
    txt(722,91,'复数 I/Q 均方误差  ·  对数刻度',21,gray)
    history = log['history']
    mse = np.log10(np.maximum([[r['train_mse'],r['val_mse']] for r in history], 1e-12))
    lo,hi = int(np.floor(mse.min())), int(np.ceil(mse.max()))
    hi = max(hi, lo+1)
    def cy(y):
        return 530 - (y-lo)*376/(hi-lo)
    def cx(i):
        return 840+543*i/max(1, len(mse)-1)
    for y in range(lo,hi+1):
        draw.line((840,cy(y),1383,cy(y)),fill='#cdd8e3',width=2)
        txt(823,cy(y),f'10^{y}',20,gray,False,'rm')
    for j,col in enumerate(('#375997',teal)):
        draw.line([(cx(i),cy(y)) for i,y in enumerate(mse[:,j])],fill=col,width=3)
        x=830+170*j
        draw.line((x,626,x+35,626),fill=col,width=5)
        txt(x+48,626,['训练集','验证集'][j],20,col,False,'lm')
    for i in np.linspace(0,len(history)-1,5).round().astype(int):
        txt(cx(i),548,str(i+1),20,gray,False,'mt')
    txt(1383,626,'轮次',20,gray,False,'rm')
    board.save(folder/'comparison.png')
    table=''
    for method, name in (('standard','常规 3 角'),('cnn','局部 CNN'),('reference','冻结 31 角')):
        table+=f'<tr><td>{name}</td>'
        for suffix, digits in (('psnr_db',2),('ssim',3),('mepe_mm',3)):
            entry=metrics.get(method+'_'+suffix)
            val='—' if not entry or entry['mean'] is None else f"{entry['mean']:.{digits}f}"
            table+=f'<td>{val}</td>'
        table+='</tr>'
    counts = {k: len(v) for k,v in log['cases'].items()}
    arch = '论文表 I' if log['architecture'] == 'paper' else '公开权重的卷积核配置'
    delta = result['paired_cnn_minus_standard']['mepe_mm']
    note = '有位移估计的测试病例不足两例，未计算病例配对重采样区间。'
    if delta:
        low, high = delta['percentile_95']
        note = (f"局部 CNN 在 {delta['improved_cases']}/{delta['cases']} 例的 MEPE 更小。"
                f"CNN 减去常规复合的均值差为 {delta['mean']:.4f} mm，"
                f"按病例配对重采样的 95% 区间为 {low:.4f} 至 {high:.4f} mm。")
        if low <= 0 <= high:
            note += '区间包含零，尚不能确认追踪误差稳定降低。'
    links = [('simulation.md','仿真与复跑'), ('results/camus94_earlystop/test_frames.csv','测试帧指标'),
             ('results/camus94_earlystop/test_motion.csv','测试位移误差'),
             ('results/camus94_earlystop/training.json','训练记录'), ('datasets/camus/audit.json','数据核对')]
    links = ''.join(f'<a href="../{file}">{caption}</a>' for file,caption in links if (ROOT/file).is_file())
    return f"""<section>
<h2>CAMUS 心肌局部仿真与重新训练</h2>
<p>使用 {sum(counts.values())} 例 CAMUS 模板生成 {sum(log['frames'].values())} 组动态三角度输入与冻结 31 角参考配对。
图像尺寸为 {patches.shape[-2]}×{patches.shape[-1]}。按病例分为 {counts['train']} 例训练、{counts['val']} 例验证、{counts['test']} 例测试。</p>
<p>按{arch}从头训练 {len(history)} 轮，采用验证误差最低的第 {result['best_epoch']} 轮权重。实测序列仍使用作者发布的模型。</p>
<img src="camus94_earlystop/comparison.png" alt="测试病例首帧的三种图像及训练和验证曲线">
<div class="scroll"><table><thead><tr><th>局部仿真</th><th>PSNR (dB) ↑</th><th>SSIM ↑</th><th>MEPE (mm) ↓</th></tr></thead>
<tbody>{table}</tbody></table></div>
<p>{note}</p>
<p class="help">图像指标对 {result['test_frames']} 帧取均值。位移端点平均误差（MEPE）以施加的心肌散射体位移为真值，在 {result['usable_pairs']} 对相邻帧的 {result['common_vectors']} 个共同有效测点上计算，按帧对等权平均。该项只反映局部仿真，实测 MEPD 使用的是方法间位移差。</p>
<div class="links">{links}</div>
</section>"""


def main():
    folders = sorted((x.parent for x in OUT.glob('*/summary.json') if (x.parent/'iq.npz').exists()),
                     key=lambda p: ('A4C' not in p.stem, p.stem))
    if not folders:
        raise FileNotFoundError('No evaluated sequences. Run reconstruct.py and evaluate.py first.')
    records = [render_scan(folder) for folder in folders]
    demo = json.loads((OUT/'author_demo.json').read_text(encoding='utf8'))
    groups = groups_for(records)
    avg = {key: mean_row(rows) for key,rows in groups.items()}
    counts = {key: dict(scans=len(rows), frames=sum(s['frames'] for s in rows),
                        pairs=sum(s['pairs'] for s in rows)) for key,rows in groups.items()}
    (OUT/'averages.json').write_text(json.dumps(avg,indent=2),encoding='utf8')
    figure(groups, demo, triptych())
    page = (ROOT/'report_template.html').read_text(encoding='utf8').replace('<!--CAMUS-->', simulation_section())
    payload = json.dumps(dict(records=records, averages=avg, counts=counts, demo=demo,
                              sensitivity=(OUT/'sensitivity.csv').is_file(),
                              training=(ROOT/'training.md').is_file()),
                         ensure_ascii=False, allow_nan=False, separators=(',',':')).replace('<',r'\u003c')
    (OUT/'index.html').write_text(page.replace('/*DATA*/',payload),encoding='utf8')


if __name__ == '__main__':
    main()
