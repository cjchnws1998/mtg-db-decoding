"""Read-only validation diagnostic for three ICDAR2015 baseline checkpoints."""

import cv2

import numpy as np

from PIL import Image, ImageDraw, ImageFont

import pyclipper

from mtg.data.geometry import valid_polygon

from mtg.data.kernels import kernel_polygons

from mtg.smoke import prepare_eval_tensor

from mtg.utils.official_inference import mini_box, official_boxes, restore_box

RUNS = {42:"exp0_r18_strong_sgd_restart_s42",1:"ic15_baseline_seed1",2:"ic15_baseline_seed2"}

BINS = ("<10","10–15","15–20","20–30","30–50",">50")

def trace_boxes(prob, shape, cfg):
    """Inspect each stage separately and verify the accepted output against the real decoder."""
    contours,_ = cv2.findContours((prob > cfg["bitmap_thresh"]).astype(np.uint8)*255,
                                  cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    h,w = prob.shape
    result=[]
    for index, contour in enumerate(contours):
        entry=dict(contour=contour,score=None,pre_side=0.,post_side=None,box=None,status="candidate_limit")
        result.append(entry)
        if index >= cfg["max_candidates"]:
            continue
        rect,side=mini_box(contour)
        entry["pre_side"]=float(side)
        if side < cfg["minimum_side_before_unclip"]:
            entry["status"]="small_before"
        else:
            x0,x1=np.clip([int(np.floor(rect[:,0].min())),int(np.ceil(rect[:,0].max()))],0,w-1)
            y0,y1=np.clip([int(np.floor(rect[:,1].min())),int(np.ceil(rect[:,1].max()))],0,h-1)
            mask=np.zeros((y1-y0+1,x1-x0+1),np.uint8)
            cv2.fillPoly(mask,[(rect-[x0,y0]).astype(np.int32)],1)
            entry["score"]=cv2.mean(prob[y0:y1+1,x0:x1+1],mask)[0]
            entry["status"]="score" if entry["score"] < cfg["box_thresh"] else "accepted"
        # Compute a counterfactual box even for size/score rejections where geometry permits.
        try:
            polygon=valid_polygon(rect)
        except ValueError:
            if entry["status"]=="accepted":
                entry["status"]="invalid_geometry"
            continue
        clip=pyclipper.PyclipperOffset()
        clip.AddPath(rect.tolist(),pyclipper.JT_ROUND,pyclipper.ET_CLOSEDPOLYGON)
        expanded=clip.Execute(polygon.area*cfg["unclip_ratio"]/polygon.length)
        if len(expanded)!=1:
            if entry["status"]=="accepted":
                entry["status"]="invalid_geometry"
            continue
        box,final_side=mini_box(np.asarray(expanded[0],np.float32))
        entry["post_side"]=float(final_side)
        if entry["status"]=="accepted" and final_side<cfg["minimum_side_after_unclip"]:
            entry["status"]="small_after"
        box=restore_box(box,prob.shape,shape)
        try:
            entry["box"]=valid_polygon(box)
        except ValueError:
            if entry["status"]=="accepted":
                entry["status"]="invalid_geometry"
        if entry["status"]=="accepted":
            entry["accepted_index"]=sum(e["status"]=="accepted" for e in result)-1
    return result

def inputs(image,path, cfg, model):
    tensor, scale=prepare_eval_tensor(image, cfg["inference"])
    probability=model(tensor, probability_only=True)[0,0].cpu().numpy()
    assert np.isfinite(probability).all() and probability.shape == tuple(tensor.shape[-2:])
    return probability, scale

def geometry(gt, scale, shrink):
    points=(gt/np.asarray(scale,dtype=np.float32)).astype(np.float32)
    _,height=mini_box(points)
    kernels=kernel_polygons(points,shrink_ratio=shrink)
    thickness=0.
    if kernels:
        largest=max(kernels,key=cv2.contourArea)
        thickness=float(min(cv2.minAreaRect(largest)[1]))
    return points,float(height),kernels,thickness

def height_bin(h):
    return int(np.searchsorted([10,15,20,30,50],h,side="right")) if h!=50 else 4

def roi_stats(prob, quad, threshold):
    h,w=prob.shape
    xy=np.rint(quad).astype(np.int32)
    x0,y0=np.maximum(xy.min(axis=0),0)
    x1,y1=np.minimum(xy.max(axis=0),[w-1,h-1])
    assert x1>=x0 and y1>=y0
    mask=np.zeros((y1-y0+1,x1-x0+1),np.uint8)
    cv2.fillPoly(mask,[xy-[x0,y0]],1)
    window=prob[y0:y1+1,x0:x1+1]
    values=window[mask.astype(bool)]
    assert len(values)
    # Match strict > 0.30 in the production contour extractor.
    count,labels=cv2.connectedComponents(np.uint8((window>threshold)&(mask>0)),connectivity=8)
    return float(values.max()),float(values.mean()),count-1,labels,(x0,y0,x1,y1)

def overlaps(trace, labels, roi, gt, ignored_predictions):
    out=[]
    x0,y0,x1,y1=roi
    for entry in trace:
        points=entry["contour"].reshape(-1,2)
        inside=(points[:,0]>=x0)&(points[:,0]<=x1)&(points[:,1]>=y0)&(points[:,1]<=y1)
        # CHAIN_APPROX_SIMPLE can suppress vertices within a long intersecting edge.
        if not inside.any():
            low,high=points.min(axis=0),points.max(axis=0)
            if low[0]>x1 or high[0]<x0 or low[1]>y1 or high[1]<y0:
                continue
        outline=np.zeros(labels.shape,np.uint8)
        cv2.polylines(outline,[points-np.array([x0,y0],dtype=np.int32)],True,1,1)
        ids=set(np.unique(labels[outline>0]))-{0}
        # The contour can fully enclose an interior ROI without crossing its border.
        if not ids:
            nonzero=np.column_stack(np.where(labels>0))
            if not len(nonzero):
                continue
            rect_min=points.min(0)
            rect_max=points.max(0)
            if (np.any(rect_min>[x0,y0]) or np.any(rect_max<[x1,y1])):
                continue
            for label in np.unique(labels[labels>0]):
                iy,ix=np.argwhere(labels==label)[0]
                if cv2.pointPolygonTest(entry["contour"],(float(ix+x0),float(iy+y0)),False)>0:
                    ids.add(label)
        if not ids:
            continue
        polygon=entry["box"]
        if polygon is None:
            iou=0.
        else:
            area=polygon.intersection(gt).area
            iou=area/(polygon.area+gt.area-area)
        status=entry["status"]
        if entry.get("accepted_index") in ignored_predictions:
            status="ignored_box"
        out.append((status,iou,ids))
    return out

def categorize(components, evidence):
    if components==0:
        return "no_response","zero_components"
    filtered={"score","small_before","small_after"}
    accepted=[iou for status,iou,_ in evidence if status=="accepted"]
    rejected=[(status,iou) for status,iou,_ in evidence if status in filtered]
    if max(accepted,default=0.)>.5:
        return "other","matching_conflict"
    if any(iou>.5 for _,iou in rejected):
        return "filtered","rejected_candidate_iou_gt_0.5"
    # An actual split needs multiple disjoint response pieces with candidate
    # geometry. For a single contour spanning several ROI pieces, count it once.
    separate=set()
    for status,iou,ids in evidence:
        if iou>0 and len(ids)==1 and status!="ignored_box":
            separate.update(ids)
    if components>1 and len(separate)>1 and max((iou for _,iou,_ in evidence),default=0.)<=.5:
        return "fragmented","separate_candidates_below_iou"
    if rejected and all(status in filtered for status,_,_ in evidence):
        return "filtered","all_candidates_score_or_size_rejected"
    if accepted:
        return "other","accepted_candidate_iou_le_0.5"
    return "other","no_valid_retained_candidate"

def font(size,bold=False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf",size)

def heat_rgb(prob):
    return cv2.cvtColor(cv2.applyColorMap(np.uint8(np.rint(np.clip(prob,0,1)*255)),
                        cv2.COLORMAP_VIRIDIS),cv2.COLOR_BGR2RGB)
