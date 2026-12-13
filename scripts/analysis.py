"""Run validation-only miss and interface diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import torch
from mtg.pipeline import load_config,load_detector,cases,image_tensor,truth,setup
from mtg.diagnose_ic15_misses import (geometry,roi_stats,trace_boxes,overlaps,categorize,BINS,height_bin)
from mtg.diagnose_split_threshold import feature_rows
from mtg.ic15_split_postprocess import Components
from mtg.data.geometry import valid_polygon
from mtg.utils.metrics import evaluate_image
from mtg.utils.official_inference import official_boxes
from mtg.validate_locked_postprocess import write_csv


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data-root",required=True)
    p.add_argument("--output",type=Path,default=Path("runs/analysis"))
    a=p.parse_args()
    setup()
    cfg=load_config(a.model,a.data_root)
    model=load_detector(a.model,a.checkpoint)
    rows=[]
    for case in cases(cfg,"ic15","val"):
        image,tensor,scale=image_tensor(case,cfg["inference"])
        pred=model(tensor)
        prob=pred["probability"][0,0].cpu().numpy()
        gt,ignored,_=truth(case)
        boxes=official_boxes(prob,scale,image.shape[:2],box_thresh=cfg["inference"]["box_thresh"])
        detail=evaluate_image(gt,ignored,boxes,details=True)
        trace=trace_boxes(prob,image.shape[:2],cfg["inference"])
        for i,g in enumerate(gt):
            if ignored[i]:
                continue
            points,h,kernels,t=geometry(g,scale,.4)
            pmax,pmean,components,cc,roi=roi_stats(prob,points,.30)
            cause=""
            if i in detail["missed_gt"]:
                evidence=overlaps(trace,cc,roi,valid_polygon(g),set(detail["ignored_predictions"])) if components else []
                cause,_=categorize(components,evidence)
            rows.append(dict(model=a.model,image=case[0].name,height_px=h,height_bin=BINS[height_bin(h)],
                             kernel_t_px=t,p_max=pmax,p_mean=pmean,components=components,
                             missed=i in detail["missed_gt"],cause=cause))
    a.output.mkdir(parents=True,exist_ok=True)
    write_csv(a.output/"misses.csv",rows)
    print(len(rows),sum(r["missed"] for r in rows))


if __name__=="__main__":
    main()
