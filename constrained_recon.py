"""Offline A4C factorial comparison: style-randomized DDIM, RF, motion, both."""
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from a4c_diffusion import SCALE, SEED, limit
from cardiac_motion import temporal_update
from dg_diffusion import DEVICE, OUT, model, write_table
from diffusion_measured import feather, as_image
from rf_constraint import load_scan
from lv_probe import get_probe, predict
from dg_probe import get_dg_probe, predict_dg

SCANS = ("A4C-01","A4C-02","A4C-03")
METHODS = ("comp31","diffusion","dg","rf","temporal","full")


def read_stack(folder, n=20):
    return np.stack([np.asarray(Image.open(folder/f"{j:02d}.png")) for j in range(1,n+1)])


@torch.no_grad()
def guided_ddim(net, y, start, gate=None, motion=None, steps=6, batch=2):
    """Use neighbours' simultaneous predicted residuals at every reverse step."""
    x = start.expand_as(y)
    for j in range(steps,0,-1):
        a = math.pi/2*j/steps
        b = math.pi/2*(j-1)/steps
        t = y.new_full((len(y),1,1,1),j/steps)
        with torch.autocast("cuda",enabled=y.is_cuda):
            clean = torch.cat([net(x[k:k+batch],y[k:k+batch],t[k:k+batch])
                               for k in range(0,len(y),batch)]).clamp(-4.,4.)
        if motion is not None:
            clean = temporal_update(clean,**motion)
        if gate is not None:
            # Quadratic shrinkage where angular agreement is poor.
            clean = clean/(1.+(1.-gate))
        eps = (x-math.cos(a)*clean)/math.sin(a)
        x = math.cos(b)*clean+math.sin(b)*eps
    return x*SCALE


def generate(net, y, mask, seed, gate=None, motion=None):
    gen = torch.Generator(device=y.device).manual_seed(seed)
    z = torch.randn((2,1,1,*mask.shape),device=y.device,generator=gen)
    total = torch.zeros_like(y)
    for field in z:
        for sign in (1,-1):
            total += guided_ddim(net,y,sign*field,gate,motion)
    change = limit(total/4)
    if gate is not None:
        # Local final cap after removing the broad brightness component.
        bound = (2.+10.*gate)/255.
        change = torch.maximum(-bound,torch.minimum(change,bound))
    return y+feather(mask,y.device)*((y+change).clamp(0.,1.)-y)


def to_tensor(images):
    return torch.tensor(images,device=DEVICE,dtype=torch.float32)[:,None]/255


@torch.no_grad()
def run_scan(scan, seed, net, base_probe, domain_probe):
    dest = OUT/scan
    start=time.time()
    imgs, mask, gate, rf, support_rows = load_scan(scan)
    with np.load(dest/"motion.npz") as motion_file:
        motion={k:torch.as_tensor(motion_file[k],device=DEVICE) for k in ("grid","weight")}
    y=to_tensor(imgs)
    print(scan, "RF loaded", time.time()-start,flush=True)
    stats, predictions = [], {}
    for name in METHODS:
        t0=time.time()
        use_rf = name in ("rf","full")
        use_motion = name in ("temporal","full")
        scale=y.new_ones(len(y))
        if name == "comp31":
            pred = y
        elif name == "diffusion":
            pred = to_tensor(read_stack(Path("results/diffusion")/scan/"diffusion"))
        else:
            pred = generate(net,y,mask,seed,gate if use_rf else None,motion if use_motion else None)
        if use_rf:
            pred, ratio, scale = rf.constrain(y,pred)
        else:
            pred = torch.round(pred*255)/255.
            ratio = rf.ratio(pred-y)
        result = as_image(pred[:,0])
        if result[:,~mask].any() or np.abs(result.astype(int)-imgs).max()>12:
            raise ValueError("Display constraints violated")
        if name not in ("comp31","diffusion"):
            folder=dest/name
            folder.mkdir(exist_ok=True)
            for j,arr in enumerate(result,1):
                Image.fromarray(arr).save(folder/f"{j:02d}.png")
        predictions["base_"+name]=predict(base_probe,pred)
        predictions["dg_"+name]=predict_dg(domain_probe,pred)
        elapsed=time.time()-t0
        for j in range(len(imgs)):
            stats.append(dict(scan=scan,method=name,frame=j+1,
                              channel_ratio=float(ratio[j]),scale=float(scale[j]),series_seconds=elapsed))
        print(scan,name,"mean/max ratio",ratio.mean().item(),ratio.max().item(),
              "scale",scale.mean().item(),"seconds",elapsed,flush=True)
    np.savez_compressed(dest/"probe.npz",**predictions)
    write_table(scan+"/channel.csv",stats)
    write_table(scan+"/support.csv",support_rows)


if __name__=="__main__":
    torch.set_num_threads(3)
    networks = model(),get_probe(),get_dg_probe()
    for i,scan in enumerate(SCANS,1):
        run_scan(scan,SEED+i,*networks)
