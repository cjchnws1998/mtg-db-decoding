"""Fixed threshold-map gate on the original multilevel split candidates."""

import csv

from collections import Counter

from pathlib import Path

import cv2

import numpy as np

import torch

from mtg.audit import RESULTS

from mtg.author_dbnetpp import load_author_r18

from mtg.compare_strong_latency import load_member

from mtg.data.dataset import image_files, read_detection_image, read_reference, reference_path

from mtg.diagnose_split_threshold import DATA, interfaces, seed_mask

from mtg.diagnose_threshold_ridge import load_json, sha

from mtg.ic15_split_postprocess import Candidate, Components, get_score

from mtg.smoke import prepare_eval_tensor

from mtg.utils.official_inference import mini_box

from mtg.validate_locked_postprocess import (
    COUNTS, PRH, TD500_EXCLUSIONS, OUT as PREVIOUS, accuracy, geometry,
    metadata, PolygonComponents, postprocess, write_csv,
)

OUT = RESULTS / "final_split_tg"

GATE = .4263

MEMBERS = DATA | {"td500": ["td500tr_baseline"]}

TEST_SIZE = {"ic15": 500, "totaltext": 300, "td500": 197}

class ThresholdGate:
    """Keep rejected interfaces joined; preserve the first eligible M level."""

    def split(self, parent, a_min):
        original = super().split(parent, a_min)
        if original is None:
            return None
        children, tau = original
        seeds, assigned = seed_mask(self, parent, tau)
        p, mask, x, y = self.patch(parent)
        t = self.threshold[y:y+mask.shape[0], x:x+mask.shape[1]]
        boundaries = interfaces(seeds, assigned)
        roots = list(range(len(children)+1))

        def root(i):
            while roots[i] != i:
                i = roots[i]
            return i

        accepted = 0
        for (a,b),(yy,xx) in boundaries.items():
            if t[yy,xx].max() >= GATE:
                accepted += 1
            else:
                roots[root(b)] = root(a)
        self.gate_counts.update(candidate_parents=1, interfaces=len(boundaries), passed=accepted)
        if not accepted:
            return None

        groups = {}
        for i in range(1,len(children)+1):
            groups.setdefault(root(i), []).append(i)
        if len(groups)==1:
            return None
        if len(groups)==len(children):
            result=children
        else:
            result=[]
            for group in groups.values():
                if len(group)==1:
                    result.append(children[group[0]-1])
                    continue
                child=np.isin(assigned,group)
                values=p[child]
                if hasattr(self,"inference"):
                    contours,_=cv2.findContours(np.uint8(child),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE,
                                                offset=(x,y))
                    sy,sx=np.argwhere(seeds==group[0])[0]
                    contour=next(c for c in contours if cv2.pointPolygonTest(c,(float(sx+x),float(sy+y)),False)>=0)
                    result.append(self.polygon(contour,parent,values))
                else:
                    rect,side=mini_box(np.column_stack(np.where(child)[::-1])+[x,y])
                    result.append(Candidate(rect,float(side),parent,values))
        self.gate_counts.update(split_parents=1,effective_interfaces=sum(root(a)!=root(b) for a,b in boundaries))
        return result,tau

class GatedRect(ThresholdGate, Components):
    pass

class GatedPolygon(ThresholdGate, PolygonComponents):
    pass

def spatial_frame(p,t,inference):
    frame=GatedPolygon(p,True,inference) if inference.get("is_output_polygon") else GatedRect(p,True)
    frame.threshold=t
    frame.gate_counts=Counter()
    return frame

def decode_gated(p,t,shape,inference,setting):
    frame=spatial_frame(p,t,inference)
    candidates,_=frame.candidates(setting["a_min"],require_values=setting["score"]!="rect")
    _,expand=geometry(p,shape,inference)
    boxes=[]
    for candidate in candidates:
        if get_score(p,candidate,setting["score"])>=setting["box_thresh"]:
            box=expand(candidate,setting["unclip_ratio"])
            if box is not None:
                boxes.append(box)
    return boxes,dict(frame.gate_counts)

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def get_model(dataset,name):
    folder,cfg,val=metadata(dataset,name)
    digest=sha(folder/"best.pt")
    if dataset=="td500":
        assert digest==load_json(folder/"pilot_test_best.json")["sha256"]
        model,_=load_author_r18(RESULTS.parents[1]/cfg["model"]["author_checkpoint"])
        model.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location="cpu")["model"],strict=True)
        model.cuda().eval()
    else:
        model,_=load_member(folder,cfg,"best")
    return model,cfg,val,digest

def pairs(dataset,cfg,val,test=False):
    data=cfg["data"]
    root=Path(data["root"])
    mode=data.get("annotation_format",dataset)
    image_dir=root/data["test_images" if test else "train_images"]
    label_dir=root/data["test_labels" if test else "train_labels"]
    paths=image_files(image_dir) if test else [image_dir/name for name in val]
    if test and dataset=="td500":
        assert len(paths)==200 and TD500_EXCLUSIONS<={p.name for p in paths}
        paths=[p for p in paths if p.name not in TD500_EXCLUSIONS]
    if test:
        assert len(paths)==TEST_SIZE[dataset]
    return [(path,reference_path(label_dir,path,mode),mode) for path in paths]
