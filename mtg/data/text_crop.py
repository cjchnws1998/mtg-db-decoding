"""Text-preserving axis-gap crop inspired by DB RandomCropData; no external code dependency."""
import random
import cv2
import numpy as np


def _safe_axes(polygons,h,w):
    occupied_x=np.zeros(w+1,np.uint8);occupied_y=np.zeros(h+1,np.uint8)
    for p in polygons:
        low=np.floor(p.min(0)).astype(int);high=np.ceil(p.max(0)).astype(int)
        occupied_x[max(0,low[0]):min(w,high[0])+1]=1
        occupied_y[max(0,low[1]):min(h,high[1])+1]=1
    return np.flatnonzero(occupied_x==0),np.flatnonzero(occupied_y==0)


def _choose_two(axis):
    regions=np.split(axis,np.flatnonzero(np.diff(axis)>1)+1)
    if len(regions)>1:
        picked=random.sample(range(len(regions)),2)
        values=[int(random.choice(regions[i])) for i in picked]
    else:
        values=[int(random.choice(axis)),int(random.choice(axis))]
    return sorted(values)


def preserving_crop(image,polygons,ignored,size,max_tries=50,min_side_ratio=.1):
    h,w=image.shape[:2]
    cared=[p for p,flag in zip(polygons,ignored) if not flag]
    rectangle=(0,0,w,h);fallback=True;tries=0
    xs,ys=_safe_axes(cared,h,w)
    if cared and len(xs)>=2 and len(ys)>=2:
        for tries in range(1,max_tries+1):
            x0,x1=_choose_two(xs);y0,y1=_choose_two(ys)
            if x1-x0<min_side_ratio*w or y1-y0<min_side_ratio*h:
                continue
            inside=0;cut=False
            for p in cared:
                lo,hi=p.min(0),p.max(0)
                intersects=hi[0]>=x0 and lo[0]<x1 and hi[1]>=y0 and lo[1]<y1
                contained=lo[0]>=x0 and hi[0]<x1 and lo[1]>=y0 and hi[1]<y1
                inside+=int(contained)
                if intersects and not contained:
                    cut=True;break
            if inside and not cut:
                rectangle=(x0,y0,x1,y1);fallback=False;break
    x0,y0,x1,y1=rectangle
    crop=image[y0:y1,x0:x1]
    ch,cw=crop.shape[:2]
    factor=size/max(ch,cw);nh,nw=max(1,round(ch*factor)),max(1,round(cw*factor))
    canvas=np.zeros((size,size,3),np.uint8)
    canvas[:nh,:nw]=cv2.resize(crop,(nw,nh))
    kept=[];flags=[];care_cut=0
    for p,flag in zip(polygons,ignored):
        q=p-[x0,y0]
        if q[:,0].max()<0 or q[:,1].max()<0 or q[:,0].min()>=cw or q[:,1].min()>=ch:
            continue
        partial=bool((q<0).any() or (q[:,0]>=cw).any() or (q[:,1]>=ch).any())
        if not flag and partial: care_cut+=1
        kept.append((q*np.array([nw/cw,nh/ch])).astype(np.float32))
        flags.append(flag or partial)
    assert care_cut==0,'A cared polygon was cut by text-preserving crop'
    return canvas,kept,flags,dict(mode='text_preserving',fallback=fallback,tries=tries,
                                  rectangle=list(rectangle),cared_input=len(cared),cared_cut=care_cut)
