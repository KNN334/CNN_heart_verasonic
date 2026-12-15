"""CAMUS-only residual diffusion under randomized B-mode imaging conditions."""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from a4c_diffusion import (DEVICE, SEED, SCALE, augment, blur, degrade, diffuse, make_net,
                           patch_bank, restore, get_net, cases)
from dg_probe import heldout_styles

OUT = Path('results/constrained')


def write_table(filename, rows):
    with (OUT/filename).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def random_style(x, rng):
    """Vary the desired display itself before corrupting it. No target images."""
    n, _, h, w = x.shape
    def u():
        return torch.rand((n,1,1,1), device=x.device, generator=rng)
    z = torch.linspace(-.5,.5,h,device=x.device)[None,None,:,None]
    gain = (.55+.85*u()) * torch.exp((u()-.5)*1.1*z)
    texture = torch.randn((n,1,h,w//4), generator=rng, device=x.device)
    texture = F.interpolate(texture, size=(h,w), mode="bilinear", align_corners=False)
    # With probability 1/4 retain the source style.
    styled = gain*x.pow(.72+.78*u())*(1.+.09*u()*texture)
    return torch.where(u()<.25, x, styled.clamp(0.,1.))


def model(device=DEVICE):
    net = make_net(device)
    net.load_state_dict(torch.load(OUT/"dg_diffusion.pt", map_location=device, weights_only=True))
    return net.eval()


@torch.no_grad()
def validate(net, val, obs, noises):
    pred = torch.cat([restore(net, v, z)[0] for v, z in zip(obs.split(16), noises.split(16, 1))])
    return -10*math.log10(F.mse_loss(pred, val).item())


def train(steps=3000, batch=24, device=DEVICE):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    style_rng = torch.Generator(device=device).manual_seed(SEED+47)
    net = make_net(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00008)
    scaler = torch.amp.GradScaler("cuda", enabled=device=="cuda", init_scale=1024)
    bank = patch_bank('train', 6, device, SEED)
    val = patch_bank('val', 1, device, SEED+1)[::4,:,24:-24,24:-24].float()/255.
    yv = degrade(val, torch.randn_like(val))
    zv = torch.randn((2,)+val.shape, device=device)
    val_style = random_style(val, style_rng)
    y_style = degrade(val_style, torch.randn(val.shape, device=device, generator=style_rng),
                      2.15,.6,.017)
    best = -float('inf')
    start, prev = time.time(), 0
    loss_sum = torch.zeros((), device=device)
    rows = []
    for it in range(1,steps+1):
        net.train()
        x = random_style(augment(bank,batch), style_rng)
        y = degrade(x, torch.randn_like(x), float(rng.choice([1.,1.65,2.3])),
                    float(rng.choice([.5,.75,1.])), rng.uniform(0.,.022))
        # Occasional signal-dependent noise in the observation only.
        xi = torch.randn(y.shape, generator=style_rng, device=device)
        y = (y + y*xi*torch.rand((batch,1,1,1),device=device,generator=style_rng)*.045).clamp(0.,1.)
        t = torch.rand(batch,1,1,1,device=device)
        r = (x-y)/SCALE
        xt = diffuse(r, torch.randn_like(r), t)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=device=="cuda"):
            loss = F.mse_loss(net(xt,y,t),r)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        loss_sum += loss.detach()
        if it==50 or it%250==0 or it==steps:
            net.eval()
            native = validate(net,val,yv,zv)
            style = validate(net,val_style,y_style,zv)
            score = .5*(native+style)
            if score>best:
                best = score
                torch.save(net.state_dict(),OUT/'dg_diffusion.pt')
            rows.append(dict(step=it, loss=loss_sum.item()/(it-prev), native_db=native,
                             style_db=style, selection_db=score, seconds=time.time()-start))
            print(rows[-1],flush=True)
            write_table('dg_diffusion_training.csv',rows)
            loss_sum.zero_()
            prev=it


@torch.no_grad()
def test(device=DEVICE):
    from diffusion_eval import candidate, synthetic, fidelity
    nets = {"original":get_net(device), "dg":model(device)}
    rows = []
    for n,x,labels,info in cases("test"):
        indices = [int(info[p])-1 for p in ("ED","ES")]
        images = torch.tensor(x[indices],device=device,dtype=torch.float32)[:,None]/255
        for name, styled in heldout_styles(images):
            seed=SEED+200+n
            y=synthetic(styled,torch.Generator(device=device).manual_seed(seed))
            for key, out in [('input',y)] + [(k,candidate(net,y,seed+100)) for k,net in nets.items()]:
                for j,p in enumerate(("ED","ES")):
                    roi=np.isin(labels[indices[j]],(1,2))
                    psnr,ssim=fidelity(styled[j,0].cpu().numpy(),out[j,0].cpu().numpy(),roi)
                    rows.append(dict(case=n,phase=p,style=name,model=key,psnr_db=psnr,ssim=ssim))
        print("CAMUS",n,flush=True)
    write_table('dg_diffusion_test.csv',rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    test() if args.evaluate else train()
