"""Final locked T-mean sensitivity, transfer, and latency measurements."""

import numpy as np

from mtg.diagnose_split_threshold import interfaces,seed_mask

from mtg.ic15_split_postprocess import get_score

from mtg.mean_lazy_reviewer import ContourPrepared,candidates,complete_decisions,measure

from mtg.reviewer_supplement import NAMES,PRH,A_VALUES,accuracy,decode,gate,settings

from mtg.run_split_tg_lazy import InterfaceMaxima,full_threshold,probability,time_cpu,time_cuda

from mtg.run_split_tg import ThresholdGate

from mtg.validate_locked_postprocess import OUT as TRANSFER,PolygonComponents,expand_polygon,MEMBERS

CUT=.3911

class PolygonMeanGate(ThresholdGate,PolygonComponents):
    """Reuse the locked gate topology with per-interface mean decisions."""

def polygon_decode(p,t,shape,inf,base,a,cut=CUT):
    from collections import Counter
    frame=PolygonMeanGate(p,True,inf)
    frame.gate_counts=Counter()
    links=[]
    for parent in dict.fromkeys(frame.ids):
        proposal=PolygonComponents.split(frame,parent,a)
        if proposal is None:
            continue
        _,tau=proposal
        seeds,assigned=seed_mask(frame,parent,tau)
        _,_,x,y=frame.patch(parent)
        links.extend((parent,i,j,yy+y,xx+x) for (i,j),(yy,xx) in interfaces(seeds,assigned).items())
    frame.threshold=(InterfaceMaxima(links,[t[y,x].mean(dtype=np.float64)>=cut for _,_,_,y,x in links])
                     if links else np.zeros((1,1),np.float32))
    choices,_=frame.candidates(a,require_values=False)
    result=[]
    for c in choices:
        if get_score(p,c,"rect")>=base["box_thresh"]:
            shape_=expand_polygon(c,base["unclip_ratio"],p.shape,shape,inf)
            if shape_ is not None:
                result.append(shape_)
    return result

def full_measure(model,tensor,shape,method):
    (prob,fused,prefix),p_time=time_cuda(lambda:probability(model,tensor))
    threshold,t_time=time_cuda(lambda:full_threshold(model,fused,prefix))
    (p,t),copy=time_cpu(lambda:(prob[0,0].cpu().numpy(),threshold[0,0].cpu().numpy()))
    def process():
        frame=ContourPrepared(p)
        stats=frame.decisions(.10,t,"T_mean")
        return frame.boxes(.10,gate(stats,CUT),method,shape)
    _,post=time_cpu(process)
    return dict(forward_ms=p_time+t_time,shared_forward_ms=p_time,full_t_head_ms=t_time,roi_head_ms=0.,
                copy_ms=copy,post_ms=post,total_ms=p_time+t_time+copy+post)

