"""Test the frozen DG prior on adjacent real CAMUS end-frame pairs with synthetic degradation."""
import numpy as np
import torch

from a4c_diffusion import cases, SEED
from cardiac_motion import estimate
from constrained_recon import guided_ddim
from dg_diffusion import DEVICE, OUT, model, write_table
from dg_probe import get_dg_probe, predict_dg
from diffusion_eval import synthetic, fidelity
from lv_probe import boundary_scores
from a4c_diffusion import limit


@torch.no_grad()
def main():
    net,probe=model(),get_dg_probe()
    rows=[]
    for n,images,labels,info in cases("test"):
        ed,es=(int(info[k])-1 for k in ("ED","ES"))
        direction=1 if ed<es else -1
        if abs(ed-es)<3:
            raise ValueError("Need distinct adjacent pairs")
        for p,(label,idx,step) in enumerate([("ED",ed,direction),("ES",es,-direction)]):
            x=torch.tensor(images[[idx,idx+step]],device=DEVICE,dtype=torch.float32)[:,None]/255.
            y=synthetic(x,torch.Generator(device=DEVICE).manual_seed(SEED+1000+2*n+p))
            h,w=images.shape[-2:]
            # The full padded image is available. Neither flow nor generation uses labels.
            fields=estimate(y[:,0].cpu().numpy(),np.ones((h,w),bool))
            motion={k:torch.as_tensor(v,device=DEVICE) for k,v in fields.items()}
            z=torch.randn((2,1,1,h,w),device=DEVICE,
                          generator=torch.Generator(device=DEVICE).manual_seed(SEED+300+n))
            for method,m in (("dg",None),("temporal",motion)):
                change=sum(guided_ddim(net,y,sgn*v,motion=m,batch=1)
                           for v in z for sgn in (1,-1))/4
                out=(y+limit(change)).clamp(0,1)
                mask=predict_dg(probe,out)[0]
                d,hd=boundary_scores(mask,labels[idx]==1)
                psnr,ssim=fidelity(x[0,0].cpu().numpy(),out[0,0].cpu().numpy(),
                                    np.isin(labels[idx],(1,2)))
                rows.append(dict(case=n,phase=label,method=method,psnr_db=psnr,ssim=ssim,
                                 dice=d,hd95_mm=hd))
        print(n,flush=True)
    write_table("temporal_test.csv",rows)


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
