"""Contour-seeded, ROI-local T-mean gate with an exact-output audit."""

from collections import Counter

from time import perf_counter

import cv2

import numpy as np

import torch

from mtg.evaluate_mean_reviewer import OUT,MEAN_CUT,MAX_CUT

from mtg.reviewer_supplement import (NAMES,Prepared,PRH,COUNTS,decode,gate,accuracy,
                                get_model,pairs,prepare_eval_tensor,read_detection_image,
                                read_reference,settings,write_csv,json_write,seed_all)

from mtg.ic15_split_postprocess import Components,expand,get_score

from mtg.run_split_tg_lazy import (
    InterfaceMaxima,STRIDE,crop_groups,full_threshold,probability,proposals,decode_prepared,time_cpu,time_cuda,
)

class ContourPrepared(Prepared):
    """Use B* contours; recover only contour-associated 8-connected kernels."""
    def __init__(self,p):
        start=perf_counter()
        self.cpu=Counter()
        self.prob=p
        bitmap=np.uint8(p>.30)
        contours,_=cv2.findContours(bitmap*255,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        self.contours=contours[:1000]
        # Each raw contour starts on a foreground pixel. Painting each kernel
        # once preserves identity for multiple contours on the same kernel.
        labels=bitmap.astype(np.float32)
        self.ids=[]
        stats=[]
        self.patches={}
        for contour in self.contours:
            x,y=map(int,contour[0,0])
            parent=int(labels[y,x])
            if parent==1:
                parent=len(stats)+2
                area,_,_,(left,top,w,h)=cv2.floodFill(labels,None,(x,y),float(parent),flags=8)
                stats.append((left,top,w,h,area))
            assert parent>=2
            self.ids.append(parent)
        self.labels=labels
        self.stats=np.asarray([(0,0,0,0,0)]*2+stats,dtype=np.int32)
        self.parents=list(dict.fromkeys(self.ids))
        self.cache={}
        self.box_cache={}
        self.cpu["bitmap_components"]+=perf_counter()-start

def candidates(frame,a_min=.10):
    return [(parent,a,b,yy+y,xx+x) for parent,(_,_,_,links,x,y) in frame.prepare(a_min).items()
            for (a,b),(yy,xx) in links.items()]

def decisions(links,values):
    result={}
    for (parent,a,b,_,_),value in zip(links,values,strict=True):
        result.setdefault(parent,[]).append(bool(value>=MEAN_CUT))
    return result

def complete_decisions(frame,links,values):
    return {**dict.fromkeys(frame.prepare(.10),()),**decisions(links,values)}

def roi_means(model,fused,prefix,groups,links):
    out=[None]*len(links)
    for (y0,x0,y1,x1),indexes in groups:
        if prefix is None:
            logits=model.threshold_head(fused[:,:,y0:y1,x0:x1].contiguous())
        else:
            logits=model.threshold_head[-1](prefix[:,:,2*y0:2*y1,2*x0:2*x1].contiguous())
        local=logits[0,0].float().sigmoid()
        for i in indexes:
            _,_,_,y,x=links[i]
            flat=(y-STRIDE*y0)*(STRIDE*(x1-x0))+(x-STRIDE*x0)
            ix=torch.as_tensor(flat,device=local.device)
            out[i]=local.flatten().index_select(0,ix).mean(dtype=torch.float64)
    return torch.stack(out)

def same(ref,other):
    return len(ref)==len(other) and all(np.array_equal(a,b) for a,b in zip(ref,other))

def measure(model,tensor,shape,base,method,lazy):
    roi_time=0.
    cpu_stages={}
    if not lazy:
        logits,forward=time_cuda(lambda:model(tensor,probability_only=True))
        p,copy=time_cpu(lambda:logits[0,0].cpu().numpy())
        start=perf_counter()
        frame,components=time_cpu(lambda:Components(p,False))
        score_time=unclip_time=0.
        for c in frame.candidates(require_values=False)[0]:
            keep,elapsed=time_cpu(lambda:get_score(p,c,"rect")>=base["box_thresh"])
            score_time+=elapsed
            if keep:
                _,elapsed=time_cpu(lambda:expand(c,base["unclip_ratio"],p.shape,shape))
                unclip_time+=elapsed
        post=1000*(perf_counter()-start)
        cpu_stages=dict(bitmap_components_ms=components,scores_ms=score_time,unclip_ms=unclip_time,
                        other_ms=post-components-score_time-unclip_time)
    else:
        (p_gpu,fused,prefix),forward=time_cuda(lambda:probability(model,tensor))
        p,copy=time_cpu(lambda:p_gpu[0,0].cpu().numpy())
        start=perf_counter()
        frame=ContourPrepared(p)
        links=candidates(frame)
        before=perf_counter()
        groups=crop_groups(links,fused.shape[-2:])
        frame.cpu["roi"]+=perf_counter()-before
        post=1000*(perf_counter()-start)
        vals=[]
        if groups:
            stats,roi_time=time_cuda(lambda:roi_means(model,fused,prefix,groups,links))
            vals,transfer=time_cpu(lambda:stats.cpu().numpy())
            copy+=transfer
        _,finish=time_cpu(lambda:frame.boxes(.10,complete_decisions(frame,links,vals),method,shape))
        post+=finish
        cpu_stages={k+"_ms":v*1000 for k,v in frame.cpu.items()}
        cpu_stages.update(other_ms=post-sum(cpu_stages.values()),total_kernels=len(frame.stats)-2,
                          checked_kernels=len(frame.parents),candidate_interfaces=len(links))
    return dict(forward_ms=forward,roi_head_ms=roi_time,copy_ms=copy,post_ms=post,
                total_ms=forward+roi_time+copy+post,**cpu_stages)
