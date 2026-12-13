"""Verify and benchmark crop-local DB threshold maps without changing the gate."""

from collections import Counter

from time import perf_counter

import numpy as np

import torch

from torch import nn

from mtg.diagnose_split_threshold import interfaces, seed_mask

from mtg.ic15_split_postprocess import Components, expand, get_score

from mtg.run_split_tg import (
    COUNTS, GATE, MEMBERS, accuracy, decode_gated, get_model, load_json, pairs, postprocess,
    prepare_eval_tensor, read_csv, sha, write_csv, OUT as TG, ThresholdGate,
)

STRIDE=4

MARGIN=8

def validate_head(model):
    conv,*_,up1,_,_,up2=list(model.threshold_head)
    assert isinstance(conv,nn.Conv2d)
    assert (conv.kernel_size,conv.stride,conv.padding,conv.dilation)==((3,3),(1,1),(1,1),(1,1))
    for up in (up1,up2):
        assert isinstance(up,nn.ConvTranspose2d)
        assert up.kernel_size==up.stride==(2,2)
        assert up.padding==up.output_padding==(0,0) and up.dilation==(1,1)
    assert all(not m.training for m in model.modules())

def probability(model,image):
    """Match the original full-map P path, including a T2P guide when required."""
    fused=model.fused_features(image)
    prefix=None
    if model.t2p is None:
        logits=model.probability_head(fused)
    else:
        p=model.probability_head[:-1](fused)
        if not getattr(model.t2p,"guide_from_probability",False):
            prefix=model.threshold_head[:-1](fused)
        logits=model.probability_head[-1](model.t2p(p,prefix))
    return logits.float().sigmoid(),fused,prefix

def full_threshold(model,fused,prefix):
    logits=model.threshold_head(fused) if prefix is None else model.threshold_head[-1](prefix)
    return logits.float().sigmoid()

class CachedM(Components):
    def split(self,parent,a_min):
        return self.decisions[parent]

class LazyGate(ThresholdGate,CachedM):
    pass

def proposals(p,a_min):
    frame=LazyGate(p,True)
    frame.gate_counts=Counter()
    frame.decisions={}
    boundaries=[]
    for parent in dict.fromkeys(frame.ids):
        split=Components.split(frame,parent,a_min)
        frame.decisions[parent]=split
        if split is None:
            continue
        _,tau=split
        seeds,assigned=seed_mask(frame,parent,tau)
        _,_,x,y=frame.patch(parent)
        boundaries.extend((parent,a,b,yy+y,xx+x) for (a,b),(yy,xx) in interfaces(seeds,assigned).items())
    return frame,boundaries

def crop_groups(boundaries,fused_shape):
    h,w=fused_shape
    merged=[]
    for i,(_,_,_,y,x) in enumerate(boundaries):
        raw=(max(0,(int(y.min())-MARGIN)//STRIDE),max(0,(int(x.min())-MARGIN)//STRIDE),
             min(h,(int(y.max())+MARGIN+STRIDE)//STRIDE),min(w,(int(x.max())+MARGIN+STRIDE)//STRIDE))
        y0,x0,y1,x1=raw
        indexes=[i]
        # Merge intersecting expanded rectangles and retain output coordinates for each boundary.
        j=0
        while j<len(merged):
            (a,b,c,d),others=merged[j]
            if y0<c and a<y1 and x0<d and b<x1:
                y0,x0,y1,x1=min(a,y0),min(b,x0),max(c,y1),max(d,x1)
                indexes.extend(others)
                merged.pop(j)
                j=0
            else:
                j+=1
        merged.append(((y0,x0,y1,x1),indexes))
    return merged

def decode_prepared(frame,p,shape,boundaries,values,cfg):
    if boundaries:
        # Interfaces can share pixels at junctions. Pass their maxima separately.
        frame.threshold=InterfaceMaxima(boundaries,values)
    else:
        frame.threshold=np.zeros((1,1),dtype=np.float32)
    candidates,_=frame.candidates(cfg["a_min"],require_values=False)
    boxes=[]
    for c in candidates:
        if get_score(p,c,cfg["score"])>=cfg["box_thresh"]:
            box=expand(c,cfg["unclip_ratio"],p.shape,shape)
            if box is not None:
                boxes.append(box)
    return boxes

class InterfaceMaxima:
    """Expose exact maxima to the unchanged ThresholdGate in its traversal order."""
    def __init__(self,boundaries,values):
        self.remaining=iter(zip(boundaries,values,strict=True))

    def __getitem__(self,keys):
        if isinstance(keys[0],slice):
            tile=InterfaceMaxima.__new__(InterfaceMaxima)
            tile.remaining=self.remaining
            tile.offset=keys[0].start,keys[1].start
            return tile
        (_,_,_,yy,xx),value=next(self.remaining)
        assert np.array_equal(keys[0]+self.offset[0],yy)
        assert np.array_equal(keys[1]+self.offset[1],xx)
        return np.asarray(value)

def time_cuda(fn):
    torch.cuda.synchronize()
    begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    value=fn()
    end.record()
    torch.cuda.synchronize()
    return value,begin.elapsed_time(end)

def time_cpu(fn):
    start=perf_counter()
    value=fn()
    return value,1000*(perf_counter()-start)
