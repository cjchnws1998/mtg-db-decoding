"""Evaluation-only reviewer supplement for the locked ICDAR2015 method."""

from collections import Counter, defaultdict

import json

from pathlib import Path

import re

from time import perf_counter

import cv2

import numpy as np

from scipy.ndimage import distance_transform_edt

import torch

from mtg.audit import RESULTS



from mtg.data.dataset import read_detection_image, read_reference

from mtg.data.geometry import valid_polygon

from mtg.diagnose_split_threshold import interfaces

from mtg.ic15_split_postprocess import Candidate, Components, THRESHOLDS, decode, expand, get_score



from mtg.run_split_tg import (COUNTS, GATE, MEMBERS, accuracy, get_model, pairs, prepare_eval_tensor,
                          read_csv, sha, write_csv, OUT as TG)

from mtg.train_exp0 import json_write

from mtg.utils.common import seed_all

from mtg.utils.metrics import evaluate_image

from mtg.utils.official_inference import mini_box, official_boxes

NAMES=MEMBERS["ic15"]

PRH=("P","R","H")

A_VALUES=(.05,.10,.15,.20)

OFFICIAL={
    "DBNet_R50":(Path("weights/ic15_resnet50"),85.4,"1NiyFjGhy0NEVtE7lbuqR9VlrH_5DZR9l"),
    "DBNet_R18":(Path("weights/ic15_resnet18"),82.3,"1HgWDMYrf-1XqlSMGSu_qxD_IAi9uJ38O"),
    "DBNetPP_R50":(Path(__file__).parent/"work/pretrained/synthtext_finetune_ic15_res50_dcn_fpn_dbv2_thresh0.25",
                   85.4,"1-n8EQfz00wuXgVvrnR-N-E0J1Kk0dqBx"),
    "DBNetPP_R18":(Path(__file__).parent/"work/pretrained/synthtext_finetune_ic15_res18_dcn_fpn_dbv2",
                   83.1,"1-yRnEVR4-OlUzlMupgcd3PXX_m8zPaOG"),
}

def settings():
    lock=json.loads((TG/"ic15/selection_lock.json").read_text())
    assert lock["threshold"]==GATE
    return lock,lock["baseline"],dict(lock["method"],score="rect",box_thresh=.55)

class Prepared(Components):
    """Keep the successful-level seeds for reuse by assignment and interface extraction."""
    def __init__(self,p):
        self.cpu=Counter()
        start=perf_counter()
        super().__init__(p,True)
        self.cpu["bitmap_components"]+=perf_counter()-start
        self.parents=list(dict.fromkeys(self.ids))
        self.cache={}
        self.box_cache={}

    def prepare(self,a_min):
        if a_min in self.cache:
            return self.cache[a_min]
        result={}
        for parent in self.parents:
            crop,mask,x,y=self.patch(parent)
            area=self.stats[parent,cv2.CC_STAT_AREA]
            winner=None
            if area>=2:
                for tau in THRESHOLDS:
                    start=perf_counter()
                    count,seeds,stats,_=cv2.connectedComponentsWithStats(
                        np.uint8(mask & (crop>tau)),connectivity=8)
                    self.cpu["rethreshold_cc"]+=perf_counter()-start
                    if count<3 or np.any(stats[1:,cv2.CC_STAT_AREA]<a_min*area):
                        continue
                    boxes=[mini_box(np.column_stack(np.where(seeds==idx)[::-1])) for idx in range(1,count)]
                    if all(side>=2 for _,side in boxes):
                        winner=(count,seeds)
                        break
            if winner is None:
                continue
            count,seeds=winner
            start=perf_counter()
            nearest=distance_transform_edt(seeds==0,return_distances=False,return_indices=True)
            assigned=seeds[tuple(nearest)]
            children=[]
            for idx in range(1,count):
                child=mask & (assigned==idx)
                rect,side=mini_box(np.column_stack(np.where(child)[::-1])+[x,y])
                children.append(Candidate(rect,float(side),parent,None))
            self.cpu["seed_assignment_children"]+=perf_counter()-start
            start=perf_counter()
            links=interfaces(seeds,np.where(mask,assigned,0))
            self.cpu["interfaces"]+=perf_counter()-start
            result[parent]=(children,mask,assigned,links,x,y)
        self.cache[a_min]=result
        return result

    def decisions(self,a_min,t,feature):
        groups={}
        for parent,(_,_,_,links,x,y) in self.prepare(a_min).items():
            stats=[]
            for (a,b),(yy,xx) in links.items():
                pixels=t[yy+y,xx+x]
                if feature=="T_max":
                    value=pixels.max()
                elif feature=="T_mean":
                    value=pixels.mean(dtype=np.float64)
                else:
                    value=np.quantile(pixels,.9)
                stats.append((a,b,float(value)))
            groups[parent]=stats
        return groups

    def boxes(self,a_min,decisions,method,shape):
        selected=self.prepare(a_min)
        results=[]
        considered=set()
        split_count=0
        for raw,parent in zip(self.contours,self.ids):
            if parent in considered:
                continue
            split=selected.get(parent)
            children=None
            if split is not None:
                children,mask,assigned,links,x,y=split
                if decisions is not None:
                    roots=list(range(len(children)+1))
                    def root(i):
                        while roots[i]!=i:
                            i=roots[i]
                        return i
                    for (a,b),accept in zip(links,decisions[parent],strict=True):
                        if not accept:
                            roots[root(b)]=root(a)
                    groups=defaultdict(list)
                    for i in range(1,len(roots)):
                        groups[root(i)].append(i)
                    if len(groups)<2:
                        children=None
                    elif len(groups)<len(roots)-1:
                        start=perf_counter()
                        merged=[]
                        for group in groups.values():
                            if len(group)==1:
                                merged.append(children[group[0]-1])
                            else:
                                child=mask & np.isin(assigned,group)
                                rect,side=mini_box(np.column_stack(np.where(child)[::-1])+[x,y])
                                merged.append(Candidate(rect,float(side),parent,None))
                        children=merged
                        self.cpu["seed_assignment_children"]+=perf_counter()-start
            if children is None:
                rect,side=mini_box(raw)
                children=[Candidate(rect,float(side),parent,None)] if side>=3 else []
            else:
                considered.add(parent)
                split_count+=1
            for candidate in children:
                cache_key=(candidate.rect.tobytes(),candidate.side,method["box_thresh"],method["unclip_ratio"])
                if cache_key in self.box_cache:
                    box=self.box_cache[cache_key]
                    if box is not None:
                        results.append(box)
                    continue
                start=perf_counter()
                passed=get_score(self.prob,candidate,"rect")>=method["box_thresh"]
                self.cpu["scores"]+=perf_counter()-start
                box=None
                if passed:
                    start=perf_counter()
                    box=expand(candidate,method["unclip_ratio"],self.prob.shape,shape)
                    self.cpu["unclip"]+=perf_counter()-start
                    if box is not None:
                        results.append(box)
                self.box_cache[cache_key]=box
        return results,split_count

def gate(stats,cut):
    return {key:tuple(v>=cut for _,_,v in items) for key,items in stats.items()}

def inspect(gt,flags,boxes):
    result=evaluate_image(gt,flags,boxes,details=True)
    missing=set(result["missed_gt"])
    from shapely import area,intersection
    truth=np.array([valid_polygon(poly) for poly in gt],dtype=object)
    preds=np.array([valid_polygon(poly) for j,poly in enumerate(boxes) if j not in result["ignored_predictions"]],
                   dtype=object)
    valid=np.flatnonzero(~np.asarray(flags,dtype=bool))
    if not (len(preds) and len(valid)):
        return result,missing,0,0
    overlaps=area(intersection(truth[valid,None],preds[None,:]))
    merged=(overlaps/area(truth[valid,None])>.5).sum(axis=0)>=2
    iou=overlaps/(area(truth[valid,None])+area(preds[None,:])-overlaps)
    miss_merges=sum(i in missing and 0<iou[k].max()<=.5 and bool(merged[iou[k].argmax()])
                   for k,i in enumerate(valid))
    return result,missing,int(miss_merges),int(merged.sum())

def official_model(path,arch):
    from mtg.official import load
    return load(path,arch)
