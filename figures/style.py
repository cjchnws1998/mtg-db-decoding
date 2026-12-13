"""Shared fixed-size figure style and PDF/TIFF/PNG export."""
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from PIL import Image

HERE=Path(__file__).resolve().parent
OUT=HERE/"out"
GT="#009E73"
BASE="#E69F00"
METHOD="#0072B2"
FAIL="#D55E00"
GRAY="#999999"
INK="#333333"
P_CMAP="viridis"
T_CMAP="magma"
P_NORM=mpl.colors.Normalize(0,1)
T_NORM=mpl.colors.Normalize(.25,.75)


def set_style():
    for family in ("Arial","Helvetica","Liberation Sans"):
        try:
            path=font_manager.findfont(family,fallback_to_default=False)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("Arial, Helvetica and Liberation Sans are unavailable")
    print(f"Figure font: {family} ({path})",flush=True)
    mpl.rcParams.update({
        "font.family":family,"font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
        "legend.fontsize":7,"axes.linewidth":.6,"lines.linewidth":1,"xtick.major.width":.6,
        "ytick.major.width":.6,"xtick.minor.width":.6,"ytick.minor.width":.6,"patch.linewidth":.6,
        "axes.spines.top":False,"axes.spines.right":False,"axes.grid":False,"pdf.fonttype":42,
        "ps.fonttype":42,"savefig.bbox":None,"savefig.facecolor":"white","figure.facecolor":"white",
        "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":INK,"xtick.color":INK,"ytick.color":INK,
        "mathtext.fontset":"custom","mathtext.rm":family,"mathtext.it":f"{family}:italic",
        "mathtext.bf":f"{family}:bold","mathtext.fallback":None,
    })
    return family


def page(width,height):
    assert width in (84,174) and 0<height<=234
    return plt.figure(figsize=(width/25.4,height/25.4))


def mm_axes(fig,x,y,w,h):
    fw,fh=fig.get_size_inches()*25.4
    return fig.add_axes([x/fw,y/fh,w/fw,h/fh])


def mm_text(fig,x,y,text,**kwargs):
    fw,fh=fig.get_size_inches()*25.4
    return fig.text(x/fw,y/fh,text,**kwargs)


def panel(fig,x,y,label):
    mm_text(fig,x,y,label,ha="center",va="center",fontsize=8)


def colorbar(fig,x,y,w,h,channel):
    name,norm=(P_CMAP,P_NORM) if channel=="P" else (T_CMAP,T_NORM)
    cax=mm_axes(fig,x,y,w,h)
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=name),cax=cax,orientation="horizontal",
                     ticks=(0,.5,1) if channel=="P" else (.25,.50,.75))
    bar.outline.set_linewidth(.6)
    cax.tick_params(length=1.4,pad=1,width=.6)
    mm_text(fig,x-1.5,y+h/2,channel,ha="right",va="center",fontsize=8)
    return bar


def save(fig,name):
    OUT.mkdir(exist_ok=True)
    fig.canvas.draw()
    texts=[a.get_fontsize() for a in fig.findobj(Text) if a.get_visible() and a.get_text().strip()]
    lines=[a.get_linewidth() for a in fig.findobj((lambda a:isinstance(a,(Line2D,Patch))))
           if a.get_visible() and a.get_linewidth()>0 and
           (not isinstance(a,Line2D) or a.get_linestyle() not in ("None","none",""))]
    assert texts and min(texts)>=6
    assert lines and min(lines)>=.3
    fig.savefig(OUT/f"{name}.pdf",dpi=600,bbox_inches=None)
    with BytesIO() as buffer, TemporaryDirectory() as folder:
        fig.savefig(buffer,format="png",dpi=600,bbox_inches=None)
        buffer.seek(0)
        with Image.open(buffer) as source:
            raw=Path(folder)/"uncompressed.tif"
            source.convert("RGB").save(raw,dpi=(600,600),compression="raw")
        subprocess.run(["tiffcp","-c","lzw",str(raw),str(OUT/f"{name}.tif")],check=True)
    fig.savefig(OUT/f"{name}_preview.png",dpi=150,bbox_inches=None)
    details=dict(figure=name,width_mm=float(fig.get_figwidth()*25.4),height_mm=float(fig.get_figheight()*25.4),
                 min_font_pt=min(texts),min_line_pt=min(lines))
    plt.close(fig)
    return details
