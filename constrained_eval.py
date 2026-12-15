"""Matched evaluation of displayed 31-angle cine and constrained candidates."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from constrained_recon import read_stack, METHODS, SCANS
from diffusion_measured import INPUT, read_frames
from diffusion_clarity import strip_indices, measure
from dg_diffusion import OUT, write_table
from lv_transfer import component_stats


def read(path):
    with path.open(encoding='utf8') as fp:
        return list(csv.DictReader(fp))


def temporal_metrics(frames, residual, grid, mask):
    """Forward adjacent pairs on the common sector, not confidence-filtered."""
    def sample(arr):
        src=torch.from_numpy(arr[1:].astype(np.float32))[:,None]
        return F.grid_sample(src, grid[:-1,1],align_corners=False)[:,0].numpy()
    def avg(arr, valid):
        return np.array([float(a[v].mean()) for a,v in zip(arr,valid)])
    valid = (sample(np.broadcast_to(mask,frames.shape))>.999)&mask
    image_error = avg(abs(frames[:-1]-sample(frames)),valid)
    change_error = avg(abs(residual[:-1]-sample(residual)),valid)
    abs_change = avg((abs(residual[:-1])+sample(abs(residual)))/2,valid)
    return image_error, change_error, abs_change


def evaluate(scan, config):
    src,dest=INPUT/scan,OUT/scan
    base,mask=read_frames(src)
    meta=json.loads((src/'grid.json').read_text(encoding='utf8'))
    rc=strip_indices(meta,config[scan],mask)
    gate=np.load(dest/"support.npy")
    channel={(r["method"],int(r["frame"])):r for r in read(dest/'channel.csv')}
    support=read(dest/'support.csv')
    with np.load(dest/'motion.npz') as motion:
        grid=torch.from_numpy(motion['grid'])
        wt=motion['weight'][:-1,1][:,mask].mean(1)
    rows=[]
    with np.load(dest/'probe.npz') as data:
        probes={k:data[k] for k in data.files}
    ref=[measure(b,rc) for b in base]
    for method in METHODS:
        folder=Path("results/diffusion")/scan if method=="diffusion" else dest
        frames=base if method=="comp31" else read_stack(folder/method)
        residual=frames.astype(np.float32)-base
        image_err,change_err,den=temporal_metrics(frames,residual,grid,mask)
        for j,frame in enumerate(frames):
            q=measure(frame,rc)
            if q["midpoint_mm"] is None or ref[j]["midpoint_mm"] is None:
                raise ValueError("Expected all methods to share 60 valid strip fits")
            info=channel[method,j+1]
            shift=abs(q["midpoint_mm"]-ref[j]["midpoint_mm"])
            prev=(abs(q["midpoint_mm"]-last_mid) if j else None)
            last_mid=q["midpoint_mm"]
            amp=abs(residual[j])
            weak=mask&(gate[j]<.2)
            row=dict(scan=scan,method=method,frame=j+1, **q, shift_mm=shift,
                     step_mm=prev, channel_ratio=float(info["channel_ratio"]),
                     scale=float(info["scale"]),gray_mae=amp[mask].mean(),
                     weak_mae=amp[weak].mean(),strong_mae=amp[mask&~weak].mean(),
                     changed_fraction=(amp[mask]>0).mean(),
                     input_support=support[j]['mean_support'],
                     iq_error=support[j]['relative_iq_error'],
                     flow_weight=wt[j] if j<len(wt) else None,
                     image_warp_mae=image_err[j] if j<len(wt) else None,
                     residual_warp_mae=change_err[j] if j<len(wt) else None,
                     residual_scale=den[j] if j<len(wt) else None)
            for kind in ('base','dg'):
                pr=probes[kind+'_'+method][j]
                n,frac,nparts=component_stats(pr)
                row.update({kind+'_area_px':n, kind+'_largest_fraction':frac,
                            kind+'_multiple':int(nparts>=2),kind+'_empty':int(n==0)})
            rows.append(row)
    return rows


def summarize(rows):
    summary=[]
    def mean(group,k):
        values=[float(r[k]) for r in group if r[k] is not None and r[k]!='']
        return float(np.mean(values))
    for scan in (*SCANS,'all'):
        for m in METHODS:
            g=[r for r in rows if r["method"]==m and (scan=="all" or scan==r["scan"])]
            if len(g) != (60 if scan=="all" else 20):
                raise ValueError("Missing frames")
            info=dict(scan=scan,method=m,frames=len(g))
            for k in g[0]:
                if k in ('scan','method','frame'):
                    continue
                if k.endswith(('_multiple','_empty')):
                    info[k]=sum(int(r[k]) for r in g)
                else:
                    info[k]=mean(g,k)
            info["channel_max"]=max(float(r["channel_ratio"]) for r in g)
            info["normalized_change"]=info["residual_warp_mae"]/info["residual_scale"] if info["residual_scale"] else None
            summary.append(info)
    return summary


if __name__=="__main__":
    torch.set_num_threads(2)
    config=json.loads(Path('a4c_roi.json').read_text(encoding="utf-8-sig"))
    rows=sum((evaluate(scan,config) for scan in SCANS),[])
    write_table("measured_frames.csv",rows)
    write_table("measured_summary.csv",summarize(rows))
