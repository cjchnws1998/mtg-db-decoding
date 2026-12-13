"""Isolated ICDAR2015 decoder prototype with component scores and multi-level splitting."""

from dataclasses import dataclass

import cv2

import numpy as np

import pyclipper

from scipy.ndimage import distance_transform_edt

from mtg.data.geometry import valid_polygon

from mtg.utils.official_inference import mini_box, restore_box

THRESHOLDS = (.4,.5,.6,.7,.8)

@dataclass
class Candidate:
    rect: np.ndarray
    side: float
    parent: int
    values: np.ndarray | None

def rect_score(prob,points):
    from mtg.upstream import representer
    return representer().box_score_fast(prob,np.asarray(points).reshape(-1,2))

def get_score(prob,candidate,mode):
    if mode=="rect":
        return rect_score(prob,candidate.rect)
    values=candidate.values
    if mode=="S1":
        return float(values.mean(dtype=np.float64))
    if mode=="S2":
        return float(np.median(values))
    if mode=="S3":
        return float(np.quantile(values,.8))
    raise ValueError(mode)

class Components:
    def __init__(self,prob,with_labels):
        self.prob=prob
        bitmap=np.uint8(prob>.30)
        contours,_=cv2.findContours(bitmap*255,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        self.contours=contours[:1000]
        self.patches={}
        if with_labels:
            _,self.labels,self.stats,_=cv2.connectedComponentsWithStats(bitmap,connectivity=8)
            self.ids=[]
            for contour in self.contours:
                x,y=contour.reshape(-1,2).T
                ids,counts=np.unique(self.labels[y,x],return_counts=True)
                valid=ids>0
                assert valid.any()
                self.ids.append(int(ids[valid][np.argmax(counts[valid])]))
        else:
            self.ids=[0]*len(self.contours)
        self.with_labels=with_labels

    def patch(self,parent):
        if parent not in self.patches:
            x,y,w,h,_=self.stats[parent]
            mask=self.labels[y:y+h,x:x+w]==parent
            self.patches[parent]=(self.prob[y:y+h,x:x+w],mask,int(x),int(y))
        return self.patches[parent]

    def split(self,parent,a_min):
        crop,mask,x,y=self.patch(parent)
        minimum=a_min*self.stats[parent,cv2.CC_STAT_AREA]
        if self.stats[parent,cv2.CC_STAT_AREA]<2:
            return None
        for tau in THRESHOLDS:
            count,seeds,stats,_=cv2.connectedComponentsWithStats(
                np.uint8(mask & (crop>tau)),connectivity=8)
            if count<3 or np.any(stats[1:,cv2.CC_STAT_AREA]<minimum):
                continue
            seed_boxes=[mini_box(np.column_stack(np.where(seeds==idx)[::-1])) for idx in range(1,count)]
            if any(side<2 for _,side in seed_boxes):
                continue
            nearest=distance_transform_edt(seeds==0,return_distances=False,return_indices=True)
            assignment=seeds[tuple(nearest)]
            children=[]
            for idx in range(1,count):
                child=mask & (assignment==idx)
                points=np.column_stack(np.where(child)[::-1])+[x,y]
                rect,side=mini_box(points)
                children.append(Candidate(rect,float(side),parent,crop[child]))
            return children,tau
        return None

    def candidates(self,a_min=None,require_values=True):
        results,splits=[],{}
        considered=set()
        for contour,parent in zip(self.contours,self.ids):
            if a_min is not None:
                if parent in splits:
                    continue
                if parent not in considered:
                    considered.add(parent)
                    split=self.split(parent,a_min)
                    if split is not None:
                        children,tau=split
                        splits[parent]=(tau,len(children))
                        results.extend(children)
                        continue
            rect,side=mini_box(contour)
            if side<3:
                continue
            values=None
            if require_values:
                crop,mask,_,_=self.patch(parent)
                values=crop[mask]
            results.append(Candidate(rect,float(side),parent,values))
        return results,splits

def expand(candidate,ratio,map_shape,original_shape):
    if candidate.side<3:
        return None
    from mtg.upstream import representer
    try:
        regions=representer().unclip(candidate.rect.tolist(),unclip_ratio=ratio)
    except ValueError:
        return None
    if len(regions)!=1:
        return None
    rect,side=mini_box(np.asarray(regions[0],np.float32))
    if side<5:
        return None
    box=restore_box(rect,map_shape,original_shape)
    try:
        valid_polygon(box)
    except ValueError:
        return None
    return box

def decode(prob,shape,config,*,trace=False):
    with_labels=trace or config["score"]!="rect" or config["a_min"] is not None
    frame=Components(prob,with_labels)
    candidates,splits=frame.candidates(config["a_min"],require_values=config["score"]!="rect")
    boxes,parents=[],[]
    for candidate in candidates:
        if candidate.side<3 or get_score(prob,candidate,config["score"])<config["box_thresh"]:
            continue
        box=expand(candidate,config["unclip_ratio"],prob.shape,shape)
        if box is not None:
            boxes.append(box)
            parents.append(candidate.parent)
    return boxes,parents,splits
