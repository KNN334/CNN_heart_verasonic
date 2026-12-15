"""Descriptive plots by view, with frame indices preserved, no ranking."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import VIEWS

COLORS = ['#176687', '#BC531E', '#247B58', '#855995']


def plot(rows, view, out, qa):
    cases = sorted({r['case'] for r in rows})
    methods = list(dict.fromkeys(r['method'] for r in rows))
    if methods != ['DAS', 'CF', 'DCF', 'JCF'] or len(cases) != 3:
        raise ValueError('Four methods and three recordings are required per view')
    keys = ('lateral_sharpness_per_mm','axial_sharpness_per_mm','floor_fraction')
    def series(case, method):
        subset = [r for r in rows if r['case']==case and r['method']==method]
        if [int(r['frame']) for r in subset] != list(range(1,21)):
            raise ValueError('Expected 20 ordered paired frames')
        return [[float(r[k]) for r in subset] for k in keys]
    raw = np.array([[series(case, m) for m in methods] for case in cases])
    mean = raw.mean(-1)
    sharp = mean[:,:,:2]
    cv = raw[:,:,:2].std(-1) / sharp
    fig, grid = plt.subplots(2,3,figsize=(7.2,4.6))
    fig.subplots_adjust(left=.095,right=.97,bottom=.105,top=.85,wspace=.5,hspace=.64)
    heat, radar, box = grid[0]
    heat.imshow(mean[:,:,2]*100, vmin=0, vmax=100, cmap='Blues', aspect='auto')
    heat.set_xticks(range(len(methods)), methods)
    heat.set_yticks(range(len(cases)), cases)
    heat.set_title('Display floor (%)')
    for (i,j), f in np.ndenumerate(mean[:,:,2]):
        heat.text(j,i,f'{100*f:.1f}',fontsize=6,ha='center',va='center',color='white' if f>.6 else 'black')
    # Within-recording ratios, then median across recordings. No area score.
    score = np.concatenate([sharp/sharp.max(1, keepdims=True), 1-cv],2)
    axes = np.array([[0,.92],[.92,0],[0,-.92],[-.92,0],[0,.92]])
    for radius in [.5,1]:
        radar.plot(*(radius*axes).T, color='.7', lw=.55)
    for pt,label in zip(axes,['X','Z','1 - CV(X)','1 - CV(Z)']):
        radar.text(*(pt*np.array([1.64,1.24])),label,ha='center',va='center',fontsize=6)
    for j,m in enumerate(methods):
        v = np.median(score[:,j],0)
        radar.plot(*(axes * np.r_[v,v[0]][:,None]).T,color=COLORS[j],lw=1.1,marker=['o','s','^','D'][j],ms=2.5)
    radar.set(xlim=(-1.75,1.75),ylim=(-1.5,1.5),title='Median profile')
    radar.axis('off')
    # Descriptive paired recordings: avoid conflating between-recording
    # differences with within-recording variation.
    deviations = 100 * (raw[:,:,:2] / sharp[...,None] - 1)
    for j,m in enumerate(methods):
        bp = box.boxplot(deviations[:,j].transpose(0,2,1).reshape(-1,2), positions=np.array([1,2])+(j-(len(methods)-1)/2)*.2,
                         widths=.16,patch_artist=True,flierprops=dict(marker=".",markersize=2,markeredgecolor=COLORS[j]),medianprops={'color':'black'})
        for artist in bp['boxes']:
            artist.set_facecolor(COLORS[j])
    box.axhline(0, color='.6', lw=.5, zorder=0)
    box.set_xticks([1,2], ['Lateral','Axial'])
    box.set(xlim=(.5,2.5),ylabel='Deviation (%)',title='Frame variation')
    limit = raw[:,:,:2].max()*1.12

    for i,ax in enumerate(grid[1]):
        for j,m in enumerate(methods):
            for k,ls in enumerate(['-','--']):
                ax.plot(np.arange(1,21),raw[i,j,k],color=COLORS[j],ls=ls,lw=1,
                        label=m+(' X' if k==0 else ' Z'))
        ax.set(xticks=[1,5,10,15,20],xlabel='Stored frame index',ylim=(0,limit),
               ylabel='Sharpness (1/mm)',title=cases[i])
    fig.legend(*grid[1,0].get_legend_handles_labels(),loc='upper right',
               bbox_to_anchor=(.98,.99),ncol=len(methods),frameon=False,fontsize=6.5,columnspacing=1.4,labelspacing=.3)
    fig.suptitle(view+'   |   31 transmissions',x=.04,y=.97,ha='left',fontsize=10)
    for label,ax in zip('abcdef',grid.flat):
        ax.text(-.22,1.12,label,transform=ax.transAxes,fontweight='bold',fontsize=9)
        ax.tick_params(width=.6,labelsize=6,length=2.5)
    out.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    if qa:
        sys.path.insert(0,str(qa))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=out/(view+'.alignment.json'),
                                          tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    for ext in ('png','svg','pdf'):
        fig.savefig(out / (view+'_comparison.'+ext),dpi=450)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--qa-directory',type=Path)
    args = p.parse_args()
    plt.rcParams.update({'font.family':'Arial','font.size':7,'axes.titlesize':8,'axes.linewidth':.6,
                         'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    with (args.root/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for view in VIEWS:
        plot([r for r in rows if r['view']==view],view,args.root/'figures',args.qa_directory)
