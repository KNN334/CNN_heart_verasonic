"""Sensitivity checks without changing the selected 2% research setting."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
import torch

from beamform import DAS, grid
from cine import coords, display
from constrained_recon import generate, SCANS, to_tensor
from diffusion_clarity import strip_indices, measure
from diffusion_measured import INPUT, as_image
from diffusion_point import X, Z, DX, DEPTH, GAPS, valley
from dg_diffusion import DEVICE, OUT, model, write_table, SEED
from psf_benchmark import geometry, main_width, point_rf
from rf_constraint import RFConstraint, load_scan, support


@torch.no_grad()
def sensitivity(net):
    cfg=json.loads(Path("a4c_roi.json").read_text(encoding="utf-8-sig"))
    rows=[]
    for i,scan in enumerate(SCANS,1):
        base,mask,gate,rf,_=load_scan(scan)
        y=to_tensor(base)
        meta=json.loads((INPUT/scan/"grid.json").read_text(encoding="utf8"))
        rc=strip_indices(meta,cfg[scan],mask)
        with np.load(OUT/scan/"motion.npz") as f:
            flow={k: torch.as_tensor(f[k],device=DEVICE) for k in ("grid","weight")}
        result=generate(net,y,mask,SEED+i,gate,flow)
        no_gate=generate(net,y,mask,SEED+i,None,flow)
        for name,budget in (("full",.02),("full",.05),("full",.10),("cap_only",.02)):
            out,ratio,scale=rf.constrain(y,no_gate if name=="cap_only" else result,budget)
            imgs=as_image(out[:,0])
            for j,(a,b) in enumerate(zip(base,imgs)):
                diff=abs(b.astype(float)-a)
                weak=mask & (gate[j,0].cpu().numpy()<.2)
                q=measure(b,rc)
                rows.append(dict(scan=scan,frame=j+1,method=name,budget=budget,ratio=float(ratio[j]),
                    scale=float(scale[j]),mae=diff[mask].mean(),weak_mae=diff[weak].mean(),
                    strong_mae=diff[mask&~weak].mean(),gcnr=q["gcnr"],width_mm=q["transition_mm"],
                    shift_mm=abs(q["midpoint_mm"]-measure(a,rc)["midpoint_mm"])))
            print(scan,name,budget,float(ratio.mean()),flush=True)
        del rf
    write_table("budget.csv",rows)


@torch.no_grad()
def points(net):
    """Stationary targets. Identical neighbouring frames give zero motion innovation."""
    m=geometry()
    r,th=grid(132.)
    xp,zp=r[:,None]*np.sin(th),r[:,None]*np.cos(th)
    das=DAS(m,xp,zp,device=DEVICE)
    x,z=np.meshgrid(X,Z)
    ij=coords((r,th),x,z)
    mask=(np.hypot(x,z)>=r[0]) & (np.hypot(x,z)<=r[-1]) & (abs(np.arctan2(x,z))<=th[-1])
    env,raw_iq,gates=[],[],[]
    for gap in [0.,*GAPS]:
        sig=(point_rf(m,DEPTH) if not gap else point_rf(m,DEPTH,-gap/2)+point_rf(m,DEPTH,gap/2))
        iq=das(sig)
        raw_iq.append(iq.mean(0))
        env.append(map_coordinates(abs(raw_iq[-1]),ij,order=1)*mask)
        gates.append(map_coordinates(support(iq),ij,order=1)*mask)
    # Batch independent static experiments. Treating different gaps as a cine is invalid.
    rf=RFConstraint(das,xp,zp,np.stack(raw_iq),mask.shape,DEVICE)
    gate=torch.tensor(np.stack(gates), device=DEVICE)[:,None]
    rows=[]
    for lvl in (-6,-18):
        y=to_tensor(display(np.stack(env),env[0].max()*10**(-lvl/20)))
        for method in ("comp31","dg","rf_static"):
            if method=="comp31":
                out=y
            elif method=="dg":
                out=generate(net,y,mask,SEED+1)
            else:
                pred=generate(net,y,mask,SEED+1,gate)
                out,_,_=rf.constrain(y,pred)
            profiles=as_image(out[:,0])[:,int(DEPTH/DX)].astype(float)*60./255-60.
            for gap,db in zip([0.,*GAPS],profiles):
                rows.append(dict(level_db=lvl,method=method,gap_mm=gap,
                    width_mm=None if gap else main_width(X,10.**(db/20)),
                    dip_db=valley(db,gap) if gap else None))
            print(lvl,method,min((r['gap_mm'] for r in rows if r['level_db']==lvl and
                r['method']==method and r['gap_mm'] and r['dip_db']<=-6),default=None),flush=True)
    write_table("static_points.csv",rows)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--points-only",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(3)
    net=model()
    points(net)
    if not args.points_only:
        sensitivity(net)
