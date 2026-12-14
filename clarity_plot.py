"""A4C deep strip locations and observed per-record differences."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.ndimage import map_coordinates

from cine import ROOT, RES, METHODS, coords, records

OUT = RES/'clarity'
TEAL, NAVY, GOLD, PALE = '#007f73','#284e80','#b35b21','#b4bec8'
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.titleweight':'bold',
                     'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#aab8c7','axes.labelcolor':'#30475e',
                     'axes.titlecolor':'#132d43','pdf.fonttype':42})


def plot(config):
    files = dict(records())
    with (OUT/'clarity_frames.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    labels = sorted(config)
    if len(labels) != 3:
        raise ValueError('This panel design expects three configured A4C scans')
    fig,axs = plt.subplots(2,3, figsize=(11.5,6.8))
    fig.subplots_adjust(left=.071,right=.979,bottom=.12,top=.905,hspace=.48,wspace=.32)
    x,z = np.meshgrid(np.arange(-50.,40.,.2),np.arange(53.,125.,.2))
    for ax,label in zip(axs[0],labels):
        with np.load(files[label]) as d:
            grid = d['radius_mm'],d['theta_rad']
            seq = abs(d['comp31'])
        env = map_coordinates(seq.mean(0),coords(grid,x,z),order=1)
        ax.imshow(20*np.log10(np.maximum(env/seq.max(),.001)),cmap='gray',
                  vmin=-60,vmax=0,extent=(-50,40,125,53))
        b, s = config[label]['depth_mm'],config[label]['slope']
        for lo,hi,color in [(-22.,-14.,'#51ebd8'),(-3.,3.,'#ffb75b')]:
            u = np.array([-22,-6,-6,-22])
            v = b+s*(u+14) + np.array([lo,lo,hi,hi])*np.hypot(1,s)
            ax.add_patch(Polygon(np.stack([u,v],axis=-1),fill=False,lw=1.4,edgecolor=color))
        ax.set(title=label,xlabel='Lateral position (mm)',ylabel='Depth (mm)')
    short = ['31 DW','3 DW','CNN','MoCo','Edge','Soft']
    for ax,key,title,ylabel in zip(axs[1],['lateral_mm','contrast_db','transition_mm'],
        ['a   Lateral texture','b   Bright vs dark strip','c   Local transition'],
        ['ACF width (mm)','Median difference (dB)','20–80% width (mm)']):
        vals = np.array([[np.mean([float(r[key]) for r in rows if r['scan']==label
                       and r['method']==m and r[key]]) for m in METHODS] for label in labels])
        ax.grid(axis='y',lw=.6,color='#dae3eb')
        ax.set_axisbelow(True)
        for i,series in enumerate(vals):
            ax.plot(range(6),series,'o-',ms=3,lw=.9,color=PALE,alpha=.92)
        ax.plot(range(6),vals.mean(axis=0),color=NAVY,lw=1.6)
        ax.scatter(range(6),vals.mean(axis=0),s=26,c=[NAVY,NAVY,TEAL,NAVY,NAVY,NAVY],zorder=4)
        ax.set_xticks(np.arange(6),short,rotation=32,ha='right')
        ax.set(title=title,ylabel=ylabel,xlim=(-.3,5.32))
    for ext in ('png','pdf'):
        fig.savefig(OUT/('a4c_clarity.'+ext),dpi=300)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roi-config',type=Path,required=True)
    plot(json.loads(parser.parse_args().roi_config.read_text('utf-8-sig')))
