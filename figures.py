"""Render analysis figures from local analysis outputs. No data downloads.

Default: synthetic benchmarks only. --camus and --measured select specific
experiments. --full runs all. Review every derived figure before sharing it.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent
RES = ROOT/'results'
OUT = RES/'figures'
CAM = RES/'camus94_earlystop'
BASE, EDGE = RES/'resolution', RES/'aperture'
NAVY, TEAL, RUST, GRAY = '#284e80','#007f72','#b35224','#455567'
COLS = [NAVY,TEAL,RUST]
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial'],
    'svg.fonttype':'none','font.size':9,'axes.titlesize':10,
    'axes.titleweight':'bold','axes.titlepad':9,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#8b99a4','axes.labelcolor':GRAY,
    'axes.titlecolor':'#162f49','xtick.color':GRAY,'ytick.color':GRAY,
    'legend.frameon':False,'legend.fontsize':8,'pdf.fonttype':42,
    'axes.linewidth':.7,'lines.linewidth':1.65,'savefig.facecolor':'white'})


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def numbers(rows,key):
    return np.array([float(r[key] or 'nan') for r in rows])


def save(fig, name, axes):
    fig.canvas.draw()
    if os.environ.get('CHECK_PANELS'):
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,axes=list(np.ravel(axes)),
                                            json_out=OUT/(name+'.layout.json'))
    fig.savefig(OUT/(name+'.png'),dpi=300)
    fig.savefig(OUT/(name+'.pdf'),dpi=300)
    fig.savefig(OUT/(name+'.svg'),dpi=300)
    plt.close(fig)
    print(name,flush=True)


def frame(ax, title, x, y):
    ax.set(title=title,xlabel=x,ylabel=y)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe6ed',lw=.6)


def psf():
    fig,axs=plt.subplots(2,2,figsize=(9.2,6))
    fig.subplots_adjust(left=.095,right=.98,top=.86,bottom=.09,wspace=.33,hspace=.56)
    a,b,c,d=axs.flat
    for root,key,name,color,style in [(BASE,'comp31','Uniform',NAVY,'-'),
                (EDGE,'comp31','Edge',TEAL,'--'),(EDGE,'soft31','Edge + soft',RUST,'-.')]:
        with np.load(root/'psf_profiles.npz') as data:
            i=list(data['methods']).index(key)
            y=data['lateral'][2,i]
            a.plot(data['lateral_mm'],20*np.log10(np.maximum(y,1e-5)),style,color=color,label=name)
        rows=[q for q in read(root/'psf_metrics.csv') if q['method']==key]
        depth=numbers(rows,'depth_mm')
        b.plot(depth,numbers(rows,'lateral_fwhm_mm'),style+'o',color=color,ms=4)
        c.plot(depth,numbers(rows,'lateral_psl_db'),style+'o',color=color,ms=4)
        rows=[q for q in read(root/'psf_two_points.csv') if q['method']==key and float(q['depth_mm'])==100]
        sep = numbers(rows,'separation_mm')
        shown = (sep >= 3) & (sep <= 6)
        d.plot(sep[shown],numbers(rows,'center_db')[shown],style,color=color)
    a.set(xlim=(-10,10),ylim=(-55,1))
    d.set(xlim=(3,6),ylim=(-30,2))
    for ax in (a,d):
        ax.axhline(-6,color='#737c83',lw=.9,ls=':')
    for ax in (b,c):
        ax.set_xticks(depth)
    frame(a,'a    Lateral response at 100 mm','Lateral offset (mm)','Amplitude (dB)')
    frame(b,'b    Isolated point','Depth (mm)','Width at −6 dB (mm)')
    frame(c,'c    Strongest lateral sidelobe','Depth (mm)','Level (dB)')
    frame(d,'d    Equal in-phase points at 100 mm','Point separation (mm)','Center / weaker peak (dB)')
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,.99))
    save(fig,'point_targets',axs)


def disk():
    rows=read(RES/'phantom/curves.csv')
    fig,axs=plt.subplots(2,2,figsize=(8.6,5.4))
    fig.subplots_adjust(left=.11,right=.975,top=.9,bottom=.105,wspace=.37,hspace=.64)
    for ax,key,title,unit in zip(axs.flat,['cnr_db','gcnr','mepe_mm','rave_pct'],
                                ['a    Cyst contrast','b    Histogram separation',
                                 'c    Displacement error','d    Angular velocity error'],
                                ['CNR (dB)','gCNR','MEPE (mm)','RAVE (%)']):
        x=numbers(rows,'omega_rad_s')
        y,sd=numbers(rows,key),numbers(rows,key+'_sd')
        ax.fill_between(x,y-sd,y+sd,color=TEAL,alpha=.16)
        ax.plot(x,y,'o-',color=TEAL,ms=3.5)
        ax.set_xticks(np.arange(0,13,2))
        ax.set_xlim(-.25,12.25)
        ax.ticklabel_format(axis='y',useOffset=False)
        frame(ax,title,'Angular velocity (rad/s)',unit)
    save(fig,'disk_curves',axs)
    with np.load(RES/'phantom/examples.npz') as src:
        data={k:src[k] for k in src.files}
    fig,axs=plt.subplots(2,4,figsize=(10,5.35))
    fig.subplots_adjust(left=.085,right=.98,top=.89,bottom=.15,wspace=.075,hspace=.12)
    x,z=data['x_mm'],data['z_mm']
    for col,s in enumerate((3,6,9,12)):
        a,b=axs[:,col]
        a.set_title(f'{s} rad/s')
        a.imshow(data['bmode0'][s],cmap='gray',vmin=0,vmax=255,extent=(-56,56,56,-56))
        use=data['valid'][s] & (np.indices(x.shape)%3==0).all(axis=0)
        a.quiver(x[use],z[use],12*data['dx_mm'][s][use],12*data['dz_mm'][s][use],
                 angles='xy',scale_units='xy',scale=1,color='#6cfff5',width=.006)
        b.set_facecolor('#ecf1f5')
        im=b.pcolormesh(x,z,data['epe_mm'][s],shading='nearest',cmap='magma',vmin=0,vmax=.05,rasterized=True)
        for ax in (a,b):
            ax.set(aspect='equal',xlim=(-52,52),ylim=(52,-52),xticks=[],yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
    axs[0,0].set_ylabel('Motion ×12')
    axs[1,0].set_ylabel('Endpoint error')
    fig.colorbar(im,cax=fig.add_axes([.32,.092,.42,.022]),orientation='horizontal',
                 label='Endpoint error (mm)')
    save(fig,'disk_motion',axs)


def matched_grid(data, bounds):
    r,t=data['radius_mm'],data['theta_rad']
    x0,x1,z1,z0=bounds
    x,z=np.meshgrid(np.linspace(x0,x1,720),np.linspace(z0,z1,600))
    return np.array([(np.hypot(x,z)-r[0])/(r[1]-r[0]),(np.arctan2(x,z)-t[0])/(t[1]-t[0])])


def db(image,peak):
    return 20*np.log10(np.maximum(image/peak,.001))


def measured():
    paths=sorted(BASE.glob('*_A4C/dense.npz'))
    with np.load(paths[0]) as a,np.load(EDGE/paths[0].parent.name/'dense.npz') as b:
        ref=a['moco31'][0]
        edge=b['moco31'][0]
        soft=.5*(edge+b['cf31'][0])
        fig,axs=plt.subplots(2,3,figsize=(10.3,5.95))
        fig.subplots_adjust(left=.074,right=.977,top=.9,bottom=.092,wspace=.092,hspace=.125)
        roi=(-44,4,120,80)
        for row,bounds in enumerate(((-80,80,132,0),roi)):
            coord=matched_grid(a,bounds)
            for col,(img,name) in enumerate(zip([ref,edge,soft],['Uniform receive','Edge receive','Edge + soft CF'])):
                ax=axs[row,col]
                env=map_coordinates(abs(img),coord,order=1,mode='constant')
                ax.imshow(db(env,abs(edge).max()),vmin=-60,vmax=0,cmap='gray',extent=bounds,aspect='auto')
                ax.tick_params(length=2,labelsize=8)
                if not row:
                    ax.set_title(name)
                    ax.add_patch(Rectangle((roi[0],roi[3]),48,40,fill=False,edgecolor='#62ecd7',lw=1.1))
                    ax.set_xticks([])
                else:
                    ax.set_xlabel('Lateral position (mm)')
                if col:
                    ax.set_yticks([])
                else:
                    ax.set_ylabel('Depth (mm)')
    save(fig,'measured_detail',axs)
    fig,axs=plt.subplots(1,3,figsize=(10.1,3.05))
    fig.subplots_adjust(left=.075,right=.983,top=.86,bottom=.2,wspace=.37)
    rows=[read(p/'summary.csv') for p in (BASE,EDGE)]
    assert [d['scan'] for d in rows[0]]==[d['scan'] for d in rows[1]]
    active=np.array([d['near_static']=='False' for d in rows[0]])
    a4c=np.array([d['view']=='A4C' for d in rows[0]])[active]
    for i,(key,ylabel,title) in enumerate([('lateral_mm','Width (mm)','a    Lateral texture'),
                                         ('axial_mm','Width (mm)','b    Axial texture')]):
        v=np.array([numbers(rows[0],'moco31_'+key),numbers(rows[1],'moco31_'+key),
                    numbers(rows[1],'soft31_'+key)])[:,active]
        for j in range(v.shape[1]):
            axs[i].plot(range(3),v[:,j],'-o',ms=3,lw=1.15,color=TEAL if a4c[j] else '#b3bdc9')
        axs[i].set_xticks(range(3),['Uniform','Edge','Edge + soft'],fontsize=8)
        axs[i].set_xlim(-.25,2.4)
        frame(axs[i],title,'',ylabel)
    paired=read(EDGE/'paired.csv')
    for name,color,label in [('edge',NAVY,'Edge'),('edge_soft',RUST,'Edge + soft')]:
        included = {r['scan'] for r in rows[0] if r['near_static']=='False'}
        group=[r for r in paired if r['method']==name and r['scan'] in included]
        for i,key in enumerate(('weak_db','strong_db')):
            values=[numbers([r for r in group if r['scan']==scan],key).mean()
                    for scan in sorted(set(r['scan'] for r in group))]
            pos=i+(-.12 if name=='edge' else .12)
            axs[2].scatter(pos+np.linspace(-.05,.05,len(values)),sorted(values),s=13,
                           color=color,label=label if i==0 else None)
    axs[2].axhline(0,color=GRAY,ls=':',lw=.8)
    axs[2].set_xticks([0,1],['Weak','Strong'])
    axs[2].set(xlim=(-.38,1.38),ylim=(-5,3.7))
    axs[2].legend(ncol=2,loc='upper center',fontsize=7.5,handletextpad=.25,columnspacing=.5)
    frame(axs[2],'c    Echo change','','Relative to uniform (dB)')
    save(fig,'measured_metrics',axs)


def in_vivo():
    scans=sorted(f.parent for f in RES.glob('*_A4C/iq.npz'))
    methods=['standard','cnn','moco31']
    fig,axs=plt.subplots(2,3,figsize=(9.7,5.55))
    fig.subplots_adjust(left=.06,right=.98,top=.91,bottom=.055,wspace=.055,hspace=.105)
    with np.load(scans[0]/'iq.npz') as f, np.load(scans[0]/'motion.npz') as motion:
        bounds=(-80,80,132,0)
        coord=matched_grid(f,bounds)
        use=motion['common_valid'][0]
        for j,m in enumerate(methods):
            iq=abs(f[m][0])
            bg=db(map_coordinates(iq,coord,order=1),iq.max())
            for i in (0,1):
                ax=axs[i,j]
                ax.imshow(bg,vmin=-60,vmax=0,cmap='gray',extent=bounds)
                ax.set(xticks=[],yticks=[])
                if i==0:
                    ax.set_title(['Standard 3 DW','Released CNN','Phase-corrected 31 DW'][j])
                else:
                    ax.quiver(motion['x_mm'][use],motion['z_mm'][use],motion[m+'_dx_mm'][0][use]*4,
                              motion[m+'_dz_mm'][0][use]*4,color='#5affdf',angles='xy',scale_units='xy',
                              scale=1,width=.004)
    axs[0,0].set_ylabel('B-mode')
    axs[1,0].set_ylabel('Motion ×4')
    save(fig,'a4c_motion',axs)
    fig,axs=plt.subplots(1,2,figsize=(9,3.1))
    fig.subplots_adjust(left=.09,right=.98,top=.78,bottom=.19,wspace=.3)
    for i,(file,metric,unit,title) in enumerate([('frames','ssim','SSIM','a    Image agreement'),
                           ('pairs','mepd_mm','MEPD (mm)','b    Displacement difference')]):
        for j,method in enumerate(methods[:2]):
            values=np.array([numbers(read(p/(file+'.csv')),method+'_'+metric+'_vs_moco31') for p in scans])
            x=np.arange(1,values.shape[1]+1)
            axs[i].fill_between(x,values.min(0),values.max(0),color=COLS[j],alpha=.12)
            axs[i].plot(x,values.mean(0),color=COLS[j],label=['Standard 3 DW','Released CNN'][j])
        axs[i].set_xticks([1,5,10,15,len(x)])
        frame(axs[i],title,['Inferred frame','Start frame of pair'][i],unit)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2)
    save(fig,'a4c_curves',axs)


def camus():
    with np.load(CAM/'examples.npz') as d:
        images=d['images']
    fig,axs=plt.subplots(3,3,figsize=(6.4,6.25))
    fig.subplots_adjust(left=.095,right=.98,bottom=.03,top=.92,wspace=.055,hspace=.055)
    for i,j in np.ndindex(3,3):
        ax=axs[i,j]
        ax.imshow(images[i,j],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set(xticks=[],yticks=[])
        if i==0:
            ax.set_title(['Standard 3 DW','Local CNN','Frozen 31 DW'][j])
        if j==0:
            ax.set_ylabel('Case '+str(76+i))
    save(fig,'simulation_images',axs)
    with np.load(CAM/'example_motion.npz') as d:
        fig,axs=plt.subplots(1,3,figsize=(9.6,3.4))
        fig.subplots_adjust(left=.08,right=.985,bottom=.26,top=.85,wspace=.08)
        for i,ax in enumerate(axs):
            img=d['images'][i]
            ax.imshow(db(img,img.max()),cmap='gray',vmin=-60,vmax=0,
                      extent=(d['x'][0],d['x'][-1],d['z'][-1],d['z'][0]))
            m=ax.scatter(d['u'],d['v'],s=15,c=d['errors'][i],vmin=0,vmax=.5,cmap='plasma',
                         edgecolor='white',linewidth=.3)
            ax.set_title(['Standard 3 DW','Local CNN','Frozen 31 DW'][i])
            if i:
                ax.set_yticks([])
            else:
                ax.set_ylabel('Local depth (mm)')
        fig.colorbar(m,cax=fig.add_axes([.34,.121,.37,.035]),orientation='horizontal',
                     label='Endpoint error (mm)')
    save(fig,'simulation_motion',axs)
    fig,axs=plt.subplots(1,3,figsize=(10,3.2))
    fig.subplots_adjust(left=.075,right=.98,bottom=.21,top=.825,wspace=.39)
    for i,(key,ylabel,title) in enumerate([('psnr_db','PSNR (dB)','a    Peak signal-to-noise'),
                     ('ssim','SSIM','b    Structural similarity'),('mepe_mm','MEPE (mm)','c    Tracking error')]):
        rows=read(CAM/('test_motion.csv' if i==2 else 'test_frames.csv'))
        methods=['standard','cnn']+(['reference'] if i==2 else [])
        cases = sorted({row['case'] for row in rows})
        vals=np.array([[numbers([r for r in rows if r['case']==case], m+'_'+key).mean()
                        for case in cases] for m in methods])
        for col in vals.T:
            axs[i].plot(range(len(col)),col,lw=.8,color='#b6c2cc',alpha=.85)
        for j,v in enumerate(vals):
            axs[i].scatter(np.full(len(v),j),v,s=11,color=COLS[j])
        axs[i].set_xticks(range(len(vals)),['3 DW','CNN','Frozen'][:len(vals)])
        axs[i].set_xlim(-.27,len(vals)-.73)
        frame(axs[i],title,'',ylabel)
    save(fig,'simulation_scores',axs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--camus',action='store_true',help='Render the local simulation only')
    parser.add_argument('--measured',action='store_true',help='Render RF and A4C comparisons')
    parser.add_argument('--camus-dir',type=Path,default=CAM,help='Output of evaluate_simulation.py')
    args=parser.parse_args()
    CAM=args.camus_dir
    OUT.mkdir(parents=True,exist_ok=True)
    if args.full or not (args.camus or args.measured):
        psf()
        disk()
    if args.full or args.camus:
        camus()
    if args.full or args.measured:
        measured()
        in_vivo()
