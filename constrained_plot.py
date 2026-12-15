"""Rebuild the comparison chart using either published or local tables."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

OUT=Path("results/constrained")
BLUE,TEAL,GREY,RUST="#2d547c","#007e71","#567186","#aa531f"


def draw(published=False):
    def read(name):
        file=Path("docs/data")/("constrained_"+name+".csv") if published else OUT/(name+".csv")
        with file.open(encoding="utf8") as fp:
            return list(csv.DictReader(fp))
    data=read("measured_summary")
    s=read("dg_probe_summary")
    table={r["method"]:r for r in data if r["scan"]=="all"}
    cn=any(f.name in ("Microsoft YaHei","Noto Sans CJK SC") for f in mpl.font_manager.fontManager.ttflist)
    if cn:
        mpl.rcParams["font.family"]=["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"][:1] if any(
            f.name=="Microsoft YaHei" for f in mpl.font_manager.fontManager.ttflist) else ["Noto Sans CJK SC"]
    def t(a,b):
        return a if cn else b
    mpl.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"text.color":"#173349","axes.edgecolor":"#9badb8","axes.unicode_minus":False})
    fig,axes=plt.subplots(2,3,figsize=(13,7.4))
    fig.subplots_adjust(left=.091,right=.965,top=.81,bottom=.155,hspace=.76,wspace=.48)
    fig.text(.04,.922,t("心尖四腔心    /    RF 约束、时序融合与域泛化","A4C    /    RF constraint, motion and domain generalization"),
             fontsize=19,weight="bold")
    fig.text(.04,.865,t("上排比较 3 组实测的 60 帧。下排分别检查模拟域变化、实测分割连通性与预测面积。",
        "Top row  /  60 measured frames from 3 recordings. Bottom row  /  CAMUS stress tests and unlabelled predictions."),color=GREY)
    names=["diffusion","dg","rf","temporal","full"]
    labs=t(["原扩散","域泛化","加 RF","加运动","三项联合"],["Original","DG","DG + RF","DG + flow","All"])
    labels=[("channel_ratio",100,t("a   通道回投改动比 (%)","a   Adjoint change (%)")),
            ("residual_warp_mae",1,t("b   配准后残差变化 (灰阶)","b   Warped residual (gray)")),
            ("shift_mm",1,t("c   过渡中点位移 (mm)","c   Midpoint shift (mm)"))]
    for ax,(key,scale,title) in zip(axes.flat,labels):
        vals=[float(table[m][key])*scale for m in names]
        ax.set_axisbelow(True)
        ax.grid(axis="x",lw=.6,c="#dee6ed")
        ax.barh(range(5),vals,height=.54,color=[BLUE,BLUE,TEAL,TEAL,TEAL])
        ax.set(yticks=range(5),yticklabels=labs,xlim=(0,max(vals)*1.3))
        ax.invert_yaxis()
        for j,v in enumerate(vals):
            ax.text(v+.025*max(vals),j,f"{v:.3f}" if key=="shift_mm" else f"{v:.2f}",va="center",fontsize=9)
        if key=="channel_ratio":
            ax.axvline(2,ls="--",color=RUST,lw=1.2)
        ax.set_title(title,loc="left",fontsize=11,weight="bold",pad=10)
    ax=axes[1,0]
    for model,color in (("baseline",BLUE),("domain",TEAL)):
        vals=[float(next(r["mean"] for r in s if r["metric"]=="dice" and r["model"]==model
                      and r["style"]==style)) for style in ["native","low_log5","ripple_s6"]]
        ax.plot(range(3),vals,"o-",color=color,lw=2)
    ax.set(ylim=(.90,.94),xticks=[0,1,2],xticklabels=t(["原生","低增益","增益起伏"],["Native","Low gain","Ripple"]))
    ax.set_title(t("d   CAMUS 留出 19 例 Dice","d   CAMUS Dice, 19 cases"),loc="left",weight="bold",fontsize=11)
    ax.grid(axis="y",c="#dee6ed")
    for j,(key,title) in enumerate([("multiple",t("e   多块预测帧数 / 20","e   Fragmented frames / 20")),
                      ("area_px",t("f   模型预测前景 (千像素)","f   Foreground (1,000 px)"))],1):
        ax=axes[1,j]
        ax.set_title(title,loc="left",weight="bold",fontsize=11)
        for k,(probe,col) in enumerate([("base",BLUE),("dg",TEAL)]):
            vals=[float(r[probe+"_"+key])/(1000 if j==2 else 1) for r in data
                  if r["scan"]!="all" and r["method"]=="comp31"]
            bars=ax.bar(np.arange(3)+.18*(2*k-1),vals,width=.34,color=col)
            ax.bar_label(bars,fmt="%.1f" if j==2 else "%d",padding=2,fontsize=9)
        ax.set(xticks=range(3),xticklabels=["A4C-01","A4C-02","A4C-03"],ylim=(0,20 if j==1 else 52))
    for ax in axes.flat:
        ax.tick_params(length=0,pad=5,labelsize=9,colors=GREY)
    fig.text(.044,.068,t("下排蓝色为原分割模型，绿色为域泛化分割模型。e、f 共用常规 31 角图像，实测尚无左室人工标注。",
        "Lower row  /  Blue = original probe, green = DG probe. Panels e and f share the 31-angle input. No measured LV labels."),color=GREY)
    fig.text(.044,.028,t("a 的虚线为 2% 研究设置。只要减小改动，上排三个数值就可能下降，不能由此认定分辨率提高。",
        "The dashed line marks the 2% setting. Smaller edits can reduce all three top-row metrics without improving resolution."),color=GREY)
    OUT.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT/"comparison.png",dpi=210)
    plt.close(fig)
    contour_plot(read("contour_pairs"), t)


def contour_plot(rows, t):
    """Keep the three cines separate. The x coordinate is the earlier frame."""
    fig, axes = plt.subplots(2,3,figsize=(13,6.6),sharex=True,sharey="row")
    fig.subplots_adjust(left=.083,right=.97,top=.776,bottom=.20,hspace=.22,wspace=.14)
    fig.text(.041,.926,t("左室预测轮廓   /   相邻帧配准后的一致性",
                         "LV predictions   /   Agreement after motion alignment"),
             weight="bold",fontsize=18)
    methods = [
        ("comp31", BLUE, t("常规 31 角", "31 angles"), "o"),
        ("full", RUST, t("三项联合", "Combined"), "x"),
    ]
    for col in range(3):
        scan = f"A4C-{col+1:02d}"
        axes[0,col].set_title(scan,loc="left",weight="bold",fontsize=11)
        for row,key in enumerate(["warped_iou","warped_boundary95_mm"]):
            ax = axes[row,col]
            ax.grid(axis="y",lw=.7,c="#dee6ed")
            ax.tick_params(length=0,pad=6,colors=GREY)
            if col==2:
                ax.axvspan(15.65,17.35,facecolor="#fce7ce",zorder=0)
            for name,color,label,marker in methods:
                sel = sorted((r for r in rows if r["method"]==name and r["scan"]==scan),
                             key=lambda r:int(r["frame"]))
                if [int(r["frame"]) for r in sel] != list(range(1,20)):
                    raise ValueError("Missing or duplicated contour comparison")
                ax.plot(range(1,20),[float(r[key]) for r in sel],color=color,label=label,
                        marker=marker,ms=5,markerfacecolor="white",lw=1.6 if name=="comp31" else 1,
                        ls="-" if name=="comp31" else "--")
            ax.set(xticks=[1,4,7,10,13,16,19], xlim=(.6,19.4))
    axes[0,0].set(ylabel=t("预测交并比", "Prediction IoU"),ylim=(.5,1.))
    axes[1,0].set_ylabel(t("边界距离 P95 (mm)", "Boundary P95 (mm)"))
    axes[1,0].set_ylim(bottom=0)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",
               bbox_to_anchor=(.98,.974),ncol=2,frameon=False)
    fig.text(.043,.087,t("横轴为每对相邻帧的前一帧序号。浅色区标出 A4C-03 第 16 至 18 帧，两种输入都出现较大变化。",
                         "Each x value is the first frame of a pair. Shading marks frames 16 to 18 of A4C-03."),color=GREY)
    fig.text(.043,.038,t("两条曲线大部分重合。所有预测来自同一个域泛化分割模型，评估未使用人工轮廓。",
                         "Curves mostly overlap. All predictions use the same DG segmentation model. No manual labels."),color=GREY)
    fig.savefig(OUT/"contours.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--published",action="store_true")
    draw(p.parse_args().published)
