"""Read-only ICDAR2015 post-processing diagnostics on the locked validation split."""

import numpy as np

import shapely

from mtg.data.geometry import valid_polygon

def overlap_arrays(gt, boxes, flags):
    """Use the same polygon intersections and ordered matcher as production."""
    pred=np.array([valid_polygon(box) for box in boxes],dtype=object)
    if len(pred)==0:
        return np.zeros((sum(not flag for flag in flags),0),bool),np.zeros(0,bool),np.zeros((len(gt),0))
    raw=shapely.area(shapely.intersection(gt[:,None],pred[None,:]))
    det_area=shapely.area(pred)
    gt_area=shapely.area(gt)
    iou=raw/(gt_area[:,None]+det_area[None,:]-raw)
    flags=np.asarray(flags,dtype=bool)
    ignored=(raw[flags] > .5*det_area).any(0)
    return iou[~flags]>.5,ignored,iou

def score_selection(matchable, ignored, admitted):
    usable=admitted & ~ignored
    remaining=usable.copy()
    tp=0
    for choices in matchable:
        match=np.flatnonzero(choices & remaining)
        if len(match):
            tp+=1
            remaining[match[0]]=False
    return np.array([tp,len(matchable),int(usable.sum()),int((admitted & ignored).sum())],dtype=np.int64)

def accuracy(counts):
    tp,gt,pred,ignored=map(int,counts)
    return dict(tp=tp,gt=gt,pred=pred,ignored=ignored,P=tp/pred if pred else 0.,
                R=tp/gt if gt else 0.,H=2*tp/(gt+pred) if gt+pred else 0.)
