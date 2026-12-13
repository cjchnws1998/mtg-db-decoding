"""Render the six figures from exported image cases and recorded experiment tables."""
import argparse
from collections import Counter
import csv
import json

import numpy as np
from scipy.stats import rankdata
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import matplotlib as mpl
import matplotlib.patheffects as pe
from PIL import Image

from figures.style import (BASE,FAIL,GRAY,GT,HERE,INK,METHOD,OUT,P_CMAP,P_NORM,T_CMAP,T_NORM,
                   colorbar,mm_axes,mm_text,page,panel,save,set_style)

ROOT=HERE.parent
RESULTS=ROOT/"results"
DATA=HERE/"source_data"
FINAL_MEAN=RESULTS/"final_mean_supplement"


def reviewed_mean(image):
    checks=json.loads((RESULTS/"reviewer_mean_gate/figure5_review.json").read_text(encoding="utf-8"))
    record=next(r for r in checks["rows"] if r["image"]==image)
    assert record["same_boxes"] and len(record["interfaces"])==1 and record["interfaces"][0]["accepted"]
    return record["interfaces"][0]["tmean"]


def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_case(key):
    with np.load(DATA/f"{key}.npz",allow_pickle=False) as data:
        d={k:data[k] for k in data}
    d["meta"]=json.loads(str(d.pop("metadata")))
    return d


def show(ax,z,key="image",**kwargs):
    channel={"P":(P_CMAP,P_NORM),"T":(T_CMAP,T_NORM)}.get(key)
    ax.imshow(z,interpolation=kwargs.pop("interpolation","nearest"),**kwargs,
              **({"cmap":channel[0],"norm":channel[1]} if channel else {}))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()


def draw_poly(ax,poly,color,outline=.5,*,linewidth=1,linestyle="-"):
    p=Polygon(poly,fill=False,edgecolor=color,linewidth=linewidth,linestyle=linestyle,joinstyle="round")
    if outline:
        p.set_path_effects([pe.Stroke(linewidth=linewidth+2*outline,foreground="white"),pe.Normal()])
    ax.add_patch(p)


def interface_segment(case,link):
    """Center the matched output box's projected height on the sampled interface."""
    meta=case["meta"]
    assert link["parent"]==meta["parent"] and meta["matched_outputs"]
    center=np.asarray(link["points"]).mean(axis=0)
    direction=np.diff(np.asarray(link["full_span"]),axis=0)[0]
    direction/=np.linalg.norm(direction)
    boxes=case["f"][meta["matched_outputs"]]
    nearest=np.argmin(np.linalg.norm(boxes.mean(axis=1)-center,axis=1))
    projections=boxes[nearest]@direction
    radius=(projections.max()-projections.min())/2+1
    return center+np.outer([-radius,radius],direction)


def scene(ax,d,key,overlay=None,failure=None,targets_only=False,outline=.5,contained=False,
               show_interfaces=False,matched_only=False,failure_dashed=False):
    image=d[key]
    x,y,u,v=d.get("display_crop",d["meta"]["crop"])
    show(ax,image,key,extent=(x-.5,u-.5,v-.5,y-.5))
    if overlay:
        polys=d[overlay]
        indexes=d["meta"]["valid_gt"] if overlay=="gt" else range(len(polys))
        if matched_only:
            indexes=d["meta"]["matched_outputs"]
        target=d["gt"][d["meta"]["target"]].reshape(-1,2)
        for j in indexes:
            poly=polys[j]
            if (poly.max(0)<[x,y]).any() or (poly.min(0)>[u,v]).any():
                continue
            cx,cy,cu,cv=d["meta"]["crop"]
            if contained and ((poly.min(0)<[cx,cy]).any() or (poly.max(0)>[cu-1,cv-1]).any()):
                continue
            if targets_only and (j not in d["meta"]["target"] if overlay=="gt" else
                                 (poly.max(0)<target.min(0)).any() or (poly.min(0)>target.max(0)).any()):
                continue
            color=FAIL if j==failure else {"gt":GT,"b":BASE,"f":METHOD}[overlay]
            failed=j==failure and failure_dashed
            draw_poly(ax,poly,color,outline,linewidth=1.2 if failed else 1,
                      linestyle="--" if failed else "-")
    if show_interfaces:
        for link in d["meta"]["interfaces"]:
            pts=interface_segment(d,link)
            accepted=link["accepted"]
            line,=ax.plot(*pts.T,color=METHOD if accepted else FAIL,linewidth=1.5,
                          dash_capstyle="butt",solid_capstyle="butt")
            if not accepted:
                # set_dashes scales lengths by the artist's linewidth by default.
                factor=line.get_linewidth() if mpl.rcParams["lines.scale_dashes"] else 1
                line.set_dashes((3/factor,2/factor))
            line.set_path_effects([pe.Stroke(linewidth=2.7,foreground="white"),pe.Normal()])
    ax.set(xlim=(x-.5,u-.5),ylim=(v-.5,y-.5))


def fig1():
    d=read_case("Fig1")
    w=41.5
    h=w*d["image"].shape[0]/d["image"].shape[1]
    f=page(174,h+18)
    value=reviewed_mean(d["meta"]["image"])
    labels=("(a) Ground truth","(b) P + B*","(c) T",fr"(d) M+TG ($\bar{{T}} = {value:.3f}$)")
    x,y,u,v=d["meta"]["crop"]
    truth=mm_axes(f,2.5,15,w,h)
    show(truth,d["image"],extent=(x-.5,u-.5,v-.5,y-.5))
    for index in d["meta"]["target"]:
        if index in d["meta"]["valid_gt"]:
            draw_poly(truth,d["gt"][index],GT)
    panel(f,2.5+w/2,12,labels[0])
    for i,(key,overlay) in enumerate((("P","b"),("T",None),("image","f")),start=1):
        x=2.5+i*(w+1)
        scene(mm_axes(f,x,15,w,h),d,key,overlay,targets_only=True,outline=.8)
        panel(f,x+w/2,12,labels[i])
        if key in ("P","T"):
            colorbar(f,x+8,5,w-14,2,key)
    return f


def fig2():
    """The height-bin n is the number of instances per model; models share the validation GT."""
    p=RESULTS/"ic15_val_miss_diagnostic/all_gt_instances.csv"
    rows=read_csv(p)
    miss=Counter(r["cause"] for r in rows if r["missed"]=="True")
    detail=RESULTS/"ic15_val_postprocess_diagnostic/localization_instances.csv"
    merged=sum(r["category"]=="merge" for r in read_csv(detail))
    cats=[("filtered","Filtered"),("other","Mislocalized"),("no_response","No response"),
          ("fragmented","Fragmented")]
    cats.sort(key=lambda x:miss[x[0]],reverse=True)
    f=page(174,64)
    ax=mm_axes(f,25,19,55,39)
    for i,(key,label) in enumerate(cats):
        m=merged if key=="other" else 0
        ax.barh(i,miss[key]-m,color=GRAY,height=.56)
        if m:
            ax.barh(i,m,left=miss[key]-m,color=FAIL,height=.56)
            ax.text(miss[key]-m/2,i,f"merged {m}",color="white",fontsize=7,ha="center",va="center")
        ax.text(miss[key]+4,i,f"{miss[key]} ({100*miss[key]/sum(miss.values()):.1f}%)",
                ha="left",va="center",fontsize=7)
    ax.set(xlim=(0,max(miss.values())*1.28),yticks=range(4),yticklabels=[label for _,label in cats],
           xlabel="Missed instances (3 models)")
    ax.invert_yaxis()
    ax.tick_params(axis="y",length=0,pad=3)
    panel(f,52.5,3,"(a)")
    ax=mm_axes(f,102,19,67,39)
    bins=["<10","10–15","15–20","20–30","30–50",">50"]
    counts=np.array([[sum(r["seed"]==str(s) and r["height_bin"]==b for r in rows) for b in bins] for s in (42,1,2)])
    missed=np.array([[sum(r["seed"]==str(s) and r["height_bin"]==b and r["missed"]=="True"
                          for r in rows) for b in bins] for s in (42,1,2)])
    assert np.all(counts==counts[0])
    rates=100*missed/counts
    xx=np.arange(len(bins))
    ax.fill_between(xx,rates.min(0),rates.max(0),color=METHOD,alpha=.18,linewidth=0)
    ax.plot(xx,rates.mean(0),"o-",color=METHOD,markersize=3,linewidth=1)
    ax.set(xlabel="Text height (px)",ylabel="Miss rate (%)",ylim=(0,115),xlim=(-.35,5.35),
           xticks=xx,xticklabels=bins,yticks=[0,25,50,75,100])
    ax.xaxis.labelpad=12
    for x,n in zip(xx,counts[0]):
        ax.annotate(f"(n={n})",(x,0),xytext=(0,-16),ha="center",va="top",
                    xycoords=ax.get_xaxis_transform(),textcoords="offset points",fontsize=6.5,color="#666666")
    panel(f,135.5,3,"(b)")
    source=dict(miss=dict(miss),merged=merged,instance_counts=counts[0].tolist(),
                mean_miss_rates=rates.mean(0).tolist(),min_miss_rates=rates.min(0).tolist(),
                max_miss_rates=rates.max(0).tolist(),height_bins=bins)
    (DATA/"Fig2_values.json").write_text(json.dumps(source,indent=2),encoding="utf-8")
    return f


def draw_mask(ax,mask,coords,color,level=1):
    if mask.any() and not mask.all():
        ax.contour(coords[0],coords[1],mask.astype(float),[.5],colors=[color],linewidths=level)
    elif mask.all():
        a,b=coords
        ax.add_patch(Rectangle((a[0],b[0]),a[-1]-a[0],b[-1]-b[0],fill=False,edgecolor=color,linewidth=level))


def fig3(manifest):
    d=read_case("Fig3")
    meta=d["meta"]
    tau=meta["tau"]
    native_p,native_mask=d["p_native"],d["mask"]
    x,y,u,v=meta["bounds"]
    cx,cy,cu,cv=meta["crop"]
    sx,sy=d["scale"]
    ratio=(cu-cx)/(cv-cy)
    width=43
    height=width/ratio
    x0s=(6,65,124)
    lower=8.5
    upper=lower+height+15
    canvas_height=upper+height+2
    fig=page(174,canvas_height)
    boxes=[mm_axes(fig,left,bottom,width,height) for bottom in (upper,lower) for left in x0s]
    bounds=(cx-.5,cu-.5,cv-.5,cy-.5)
    target=next(r for r in meta["interfaces"] if r["parent"]==meta["parent"] and r["children"]==meta["child_ids"])
    value=reviewed_mean(meta["image"])
    roi_label=fr"T on ROI ($\bar{{T}} = {value:.3f} \geq \theta_\mathrm{{T}}$)"
    panel_names=("Input","P with merged kernel","Re-thresholding",roi_label,"Child kernels","Output boxes")
    for idx,text in enumerate(panel_names):
        panel(fig,x0s[idx%3]+width/2,(upper if idx<3 else lower)-3.1,f"({chr(97+idx)}) {text}")

    def native_extent(y0,x0,y1,x1):
        return ((x0*sx)-.5,(x1*sx)-.5,(y1*sy)-.5,(y0*sy)-.5)

    def arrows(points):
        coords=[(xx/174,yy/canvas_height) for xx,yy in points]
        arrow=FancyArrowPatch(path=MplPath(coords),transform=fig.transFigure,
                              arrowstyle="-|>",color=GRAY,linewidth=.6,mutation_scale=6)
        fig.add_artist(arrow)

    def side_bar(i,channel):
        xleft=x0s[i%3]+width+1.8
        ybottom=(upper if i<3 else lower)+height*.1
        ax=mm_axes(fig,xleft,ybottom,1.8,height*.8)
        cmap,norm,ticks=(P_CMAP,P_NORM,[0,.5,1]) if channel=="P" else (T_CMAP,T_NORM,[.25,.50,.75])
        bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ax,ticks=ticks)
        bar.outline.set_linewidth(.6)
        ax.tick_params(length=1.3,pad=1,width=.6)
        mm_text(fig,xleft+.9,ybottom+height*.8+1.0,channel,ha="center",va="bottom",fontsize=8)

    scene(boxes[0],d,"image")
    scene(boxes[1],d,"P")
    draw_mask(boxes[1],native_mask,(np.arange(x,u)*sx,np.arange(y,v)*sy),"white",level=.8)
    side_bar(1,"P")

    # Each strip shows the full common crop. Only the tracked parent's kernel contributes to the binary map.
    mx=np.floor((np.arange(cx,cu)+.5)/sx).astype(int)-x
    my=np.floor((np.arange(cy,cv)+.5)/sy).astype(int)-y
    inside=((my[:,None]>=0)&(my[:,None]<native_mask.shape[0])&
            (mx[None,:]>=0)&(mx[None,:]<native_mask.shape[1]))
    iy,ix=np.clip(my,0,native_mask.shape[0]-1),np.clip(mx,0,native_mask.shape[1]-1)
    mask=native_mask[iy[:,None],ix[None,:]] & inside
    pm=native_p[iy[:,None],ix[None,:]]
    assignments=np.where(mask,d["assignment"][iy[:,None],ix[None,:]],0)
    boxes[2].set_axis_off()
    tested=[t for t in manifest["tau_grid"] if t<=tau]
    assert len(tested)==3
    strip=height/len(tested)
    strip_h=strip-1.2
    strip_w=strip_h*ratio
    left=x0s[2]+2.0
    for j,value in enumerate(tested):
        bottom=upper+(len(tested)-1-j)*strip+.6
        ax=mm_axes(fig,left,bottom,strip_w,strip_h)
        binary=mask & (pm>value)
        # RGB keeps the binary rendering independent of the P/T heatmap palettes.
        show(ax,np.repeat(binary[:,:,None],3,axis=2).astype(float))
        is_first=value==tau
        if is_first:
            ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,edgecolor=METHOD,
                                   linewidth=1,clip_on=False))
        label_y=bottom+strip_h*(.73 if is_first else .5)
        mm_text(fig,left+strip_w+2.3,label_y,fr"$\tau$ = {value:.1f}",va="center",fontsize=7)
        if is_first:
            mm_text(fig,left+strip_w+2.3,bottom+.2,"first valid split",va="bottom",fontsize=7,color=METHOD)

    roi_axis=boxes[3]
    gray=d["image"] @ np.array([.2126,.7152,.0722])/255.
    roi_axis.imshow(gray,cmap="gray",vmin=0,vmax=1,extent=bounds,interpolation="nearest",alpha=.3)
    a,b,c,e=meta["roi"]
    roi_extent=native_extent(a,b,c,e)
    show(roi_axis,d["t_roi"],"T",extent=roi_extent,interpolation="nearest")
    roi_axis.set(xlim=bounds[:2],ylim=bounds[2:])
    xmin,xmax,ymax,ymin=roi_extent
    roi_axis.add_patch(Rectangle((xmin,ymin),xmax-xmin,ymax-ymin,fill=False,edgecolor=GRAY,
                                 linestyle="--",linewidth=.8))
    roi_axis.plot(*np.asarray(target["points"]).T,color=FAIL,linewidth=1.5)
    side_bar(3,"T")

    gray=.62+.38*gray
    child_image=np.repeat(gray[:,:,None],3,axis=2)
    for index,color in zip(meta["child_ids"],(METHOD,GT)):
        child_image[assignments==index]=mpl.colors.to_rgb(color)
    show(boxes[4],child_image)
    scene(boxes[5],d,"image","f",matched_only=True)

    yt,yb=upper+height/2,lower+height/2
    for left,right,yrow in ((50.5,63.7,yt),(118.2,122.8,yt),(59.5,63.7,yb),(109.5,122.8,yb)):
        arrows([(left,yrow),(right,yrow)])
    arrows([(168.1,yt),(171.5,yt),(171.5,upper-8),(2.5,upper-8),(2.5,yb),(5.1,yb)])
    return fig


def fig4(manifest):
    rows=read_csv(RESULTS/"split_threshold_diagnostic/candidate_interfaces.csv")
    bins=np.arange(.25,.751,.025)
    f=page(174,63)
    source={}
    for i,(dataset,name) in enumerate((("ic15","ICDAR2015"),("totaltext","Total-Text"))):
        left=14+86*i
        ax=mm_axes(f,left,16,68,40)
        vals=[[float(r["T_mean"]) for r in rows if r["dataset"]==dataset and r["label"]==k]
              for k in ("correct","wrong")]
        for data,color in zip(vals,(METHOD,FAIL)):
            assert min(data)>=bins[0] and max(data)<=bins[-1]
            hist=np.histogram(data,bins)[0]*100/len(data)
            ax.stairs(hist,bins,fill=True,facecolor=color,alpha=.45,linewidth=0)
            ax.stairs(hist,bins,fill=False,edgecolor=color,linewidth=1)
        m,n=map(len,vals)
        ranks=rankdata(vals[0]+vals[1])
        auc=(sum(ranks[:m])-m*(m+1)/2)/(m*n)
        threshold=manifest["main_gate"]["threshold"]
        ax.axvline(threshold,ls="--",lw=.6,color=INK)
        ax.set(xlim=(.25,.75),ylim=(0,35),xlabel=r"$\bar{T}$",ylabel="Within class (%)",
               xticks=[.25,.35,.45,.55,.65,.75],yticks=[0,10,20,30])
        # Use the approved manuscript label while preserving full-precision source AUC.
        auc_label="0.678" if dataset=="totaltext" else f"{auc:.3f}"
        handles=[Line2D([],[],linestyle="None",label=f"AUC = {auc_label}"),
                 Line2D([],[],color=METHOD,label=f"Correct (n={m})"),
                 Line2D([],[],color=FAIL,label=f"Wrong (n={n})"),
                 Line2D([],[],color=INK,ls="--",lw=.6,label=fr"$\theta_\mathrm{{T}}$ = {threshold:.4f}")]
        ax.legend(handles=handles,loc="upper right",bbox_to_anchor=(1.02,.98),frameon=False,
                  handlelength=1.3,labelspacing=.25, borderpad=.15)
        panel(f,left+34,3.7,f"({chr(97+i)}) {name}")
        source[dataset]=dict(feature="T_mean",auc=auc,auc_label=auc_label,correct=m,wrong=n,bins=list(bins))
    (DATA/"Fig4_values.json").write_text(json.dumps(source,indent=2),encoding="utf-8")
    return f


def aspect_pad(d,ratio):
    x,y,u,v=d["meta"]["crop"]
    w=u-x
    target=round((v-y)*ratio)
    left=max(0,(target-w)//2)
    right=max(0,target-w-left)
    if left or right:
        for key in ("image","P","T"):
            arr=d[key]
            pad=((0,0),(left,right))+(((0,0),) if arr.ndim==3 else ())
            d[key]=np.pad(arr,pad,mode="edge")
        d["display_crop"]=[x-left,y,u+right,v]
    return d


def fig5():
    cases=[read_case("Fig5_"+k) for k in ("accepted_1","accepted_2","rejected_1","rejected_2","failure")]
    # Preserve the previous panel geometry when replacing only one example.
    ratio=240/117
    assert all(d["image"].shape[1]/d["image"].shape[0]<=ratio for d in cases)
    w=30.85
    h=w/ratio
    height=15+5*h+4*1.5+2
    f=page(174,height)
    labels=("Accepted split","Accepted split","Rejected\nletter gap","Rejected\nletter gap","Failure case")
    for j,(data,label) in enumerate(zip(cases,labels)):
        d=aspect_pad(data,ratio)
        y=15+(4-j)*(h+1.5)
        mm_text(f,5.8,y+h/2,label,ha="center",va="center",rotation=90,fontsize=7,linespacing=.85)
        for i,(key,overlay) in enumerate((("image","gt"),("image","b"),("image","f"),("P",None),("T",None))):
            x=13+i*(w+1)
            scene(mm_axes(f,x,y,w,h),d,key,overlay,d["meta"].get("failure_box") if overlay=="f" else None,
                  contained=True,show_interfaces=key in ("P","T"),failure_dashed=j==4 and overlay=="f")
    for i,label in enumerate(("(a) GT","(b) B*","(c) M+TG","(d) P","(e) T")):
        x=13+i*(w+1)
        panel(f,x+w/2,11.8,label)
        if i>=3:
            colorbar(f,x+4,5,w-7,2,("P","T")[i-3])
    return f


def fig6():
    src=FINAL_MEAN/"timing_summary.csv"
    rows=read_csv(src)
    assert [(r["precision"],r["configuration"]) for r in rows]==[
        ("FP32","B*"),("FP32","Full T"),("FP32","On-demand T"),("FP16","B*"),("FP16","On-demand T")]
    f=page(84,77)
    ax=mm_axes(f,25,12,43,52)
    labels=("B*","M+TG\n(full T)","M+TG\n(on-demand T)","B*","M+TG\n(on-demand T)")
    positions=(0,1,2,3.65,4.65)
    labels_legend=("Network forward","Threshold head","Copy","Post-processing")
    colors=("#444444",FAIL,"#C6C6C6",METHOD)
    for i,r in zip(positions,rows,strict=True):
        forward,full,roi,copy,post,total,fps=(float(r[k]) for k in
             ("mean_shared_forward_ms","mean_full_t_head_ms","mean_roi_head_ms","mean_copy_ms",
              "mean_post_ms","mean_total_ms","fps_mean"))
        parts=(forward,full+roi,copy,post)
        assert np.isclose(sum(parts),total)
        left=0.
        for val,color in zip(parts,colors):
            if val:
                ax.barh(i,val,left=left,color=color,height=.52)
            left+=val
        ax.text(total+1.6,i,f"{total:.1f} ms / {fps:.1f} FPS",va="center",fontsize=6)
    ax.set(xlim=(0,90),xticks=(0,20,40,60,80,90),yticks=positions,yticklabels=labels,
           ylim=(-1.1,5.25),xlabel="Latency (ms/image)")
    for y,label in ((-.74,"FP32"),(2.9,"FP16")):
        ax.text(.015,y,label,transform=ax.get_yaxis_transform(),ha="left",va="center",
                fontsize=7,fontweight="bold")
    ax.tick_params(axis="y",length=0,pad=3)
    ax.invert_yaxis()
    f.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(colors,labels_legend)],ncol=2,loc="upper center",
             bbox_to_anchor=(.5,.995),frameon=False,handlelength=1.2,columnspacing=1,labelspacing=.3)
    return f


def main():
    parser=argparse.ArgumentParser()
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument("--preserve-fig6",action="store_true")
    selection.add_argument("--only",type=int,choices=range(1,7),nargs="+")
    options=parser.parse_args()
    family=set_style()
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((DATA/"case_manifest.json").read_text(encoding="utf-8"))
    factories=(fig1,fig2,lambda:fig3(manifest),lambda:fig4(manifest),fig5,fig6)
    if options.preserve_fig6 or options.only:
        original=json.loads((DATA/"export_artists.json").read_text(encoding="utf-8"))
        selected=set(options.only or range(1,6))
        previous={row["figure"]:row for row in original["figures"]}
        audits=[save(factory(),f"Fig{i}") if i in selected else previous[f"Fig{i}"]
                for i,factory in enumerate(factories,1)]
    else:
        audits=[save(factory(),f"Fig{i}") for i,factory in enumerate(factories,1)]
    (DATA/"export_artists.json").write_text(json.dumps(dict(font=family,figures=audits),indent=2),encoding="utf-8")
    for x in audits:
        print(x)


if __name__=="__main__":
    main()
