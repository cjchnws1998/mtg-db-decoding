"""Evaluate and select DB decoders on fixed image lists."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from mtg.mean_lazy_reviewer import ContourPrepared, candidates, complete_decisions, roi_means, same
from mtg.pipeline import (AREAS, MANIFEST, ROOT, THETA, baseline, cases, image_tensor,
                          load_config, load_detector, method, setting, setup, truth)
from mtg.reviewer_supplement import accuracy, inspect
from mtg.run_split_tg_lazy import crop_groups, full_threshold, probability, validate_head
from mtg.utils.metrics import evaluate_image
from mtg.validate_locked_postprocess import write_csv

OFFICIAL = {"DBNet_R18": 82.3, "DBNet_R50": 85.4, "DBNetPP_R18": 83.1, "DBNetPP_R50": 85.4}
FIELDS = ("tp", "gt", "pred", "ignored_pred")


def scenarios(mode, dataset):
    base = setting(dataset)
    if mode == "grid":
        return [(f"B* {s:.2f}/{u:.1f}", dict(base, box_thresh=s, unclip_ratio=u), None, None, THETA)
                for s in (.45, .50, .55, .60, .65) for u in (1.2, 1.3, 1.4, 1.5, 1.6)]
    if mode == "sensitivity":
        scans = [(f"theta={i/100:.2f}", base, .10, "T_mean", i/100) for i in range(35, 44)]
        return [("B*", base, None, None, THETA), *scans,
                *((f"area={a:.2f}", base, a, "T_mean", THETA) for a in AREAS)]
    if mode == "transfer":
        return [("B*", base, None, None, THETA),
                *((f"area={a:.2f}", base, a, "T_mean", THETA) for a in AREAS)]
    if mode == "ablation":
        return [("B*", base, None, None, THETA), ("B*+S2", dict(base, score="S2", box_thresh=.70), None, None, THETA),
                ("B*+M", base, .10, None, THETA), ("T_max", base, .10, "T_max", .4263),
                ("T_p90", base, .10, "T_p90", .4102), ("T_mean", base, .10, "T_mean", THETA)]
    if mode == "official":
        return [(label + suffix, cfg, area, feature, threshold)
                for label,cfg in (("Default",dict(base,box_thresh=.60,unclip_ratio=1.50)),("B*",base))
                for suffix,area,feature,threshold in (("",None,None,THETA),(" + T_mean",.10,"T_mean",THETA),
                                                     (" + T_max",.10,"T_max",.4263))]
    return [("B*", base, None, None, THETA), ("T_mean", base, .10, "T_mean", THETA)]


@torch.inference_mode()
def run(args):
    dataset = MANIFEST[args.model]["dataset"] if args.model in MANIFEST else "ic15"
    config = load_config(args.model if args.model in MANIFEST else "exp0_r18_strong_sgd_restart_s42", args.data_root)
    model = load_detector(args.model, args.checkpoint, verify=not args.allow_new_checkpoint)
    inference = config["inference"]
    entries = cases(config, dataset, args.split)
    if args.limit:
        entries = entries[:args.limit]
    specs = scenarios(args.mode, dataset)
    if args.area is not None:
        specs = [(label,cfg,args.area if area is not None else None,feature,cut)
                 for label,cfg,area,feature,cut in specs]
    if args.variants:
        specs = [s for s in specs if s[0] in args.variants]
        if len(specs) != len(set(args.variants)):
            raise ValueError("Unknown configuration")
    totals = {label: np.zeros(4, dtype=np.int64) for label,*_ in specs}
    extras = defaultdict(lambda: defaultdict(int))
    audit = dict(images=len(entries), interfaces=0, decision_mismatches=0,
                 box_mismatches=0, max_T_mean_abs_error=0.)
    if args.mode == "audit":
        validate_head(model)
        if inference.get("is_output_polygon"):
            raise ValueError("The on-demand audit is defined for rectangle decoding")
    for case in entries:
        image, tensor, scale = image_tensor(case, inference)
        gt, flags, _ = truth(case)
        p_gpu, fused, prefix = probability(model, tensor)
        p = p_gpu[0,0].cpu().numpy()
        t = full_threshold(model, fused, prefix)[0,0].cpu().numpy() if any(s[2] is not None for s in specs) else None
        frame = ContourPrepared(p) if t is not None and not inference.get("is_output_polygon") else None
        missing = {}
        for label, cfg, area, feature, cutoff in specs:
            if label == "Default":
                from mtg.utils.official_inference import official_boxes
                boxes = official_boxes(p, scale, image.shape[:2], box_thresh=.60)
                splits = 0
            elif area is None:
                boxes, splits = baseline(p, image.shape[:2], inference, cfg), 0
            else:
                boxes, splits = method(p,t,image.shape[:2],inference,cfg,area,feature,cutoff,frame)
            if args.mode == "official":
                m, miss, mm, mb = inspect(gt, flags, boxes)
                family = label.split(" + ")[0]
                missing.setdefault(family, miss)
                for k,v in dict(splits=splits, gained=len(missing[family]-miss),
                                lost=len(miss-missing[family]), merged_misses=mm, merged_boxes=mb).items():
                    extras[label][k] += v
            else:
                m = evaluate_image(gt, flags, boxes)
            totals[label] += [m[k] for k in FIELDS]
            if args.mode == "audit" and label == "T_mean":
                links = candidates(frame)
                groups = crop_groups(links, fused.shape[-2:])
                full = np.array([t[y,x].mean(dtype=np.float64) for _,_,_,y,x in links])
                local = roi_means(model,fused,prefix,groups,links).cpu().numpy() if links else np.array([])
                audit["interfaces"] += len(links)
                audit["decision_mismatches"] += int(np.count_nonzero((full >= THETA) != (local >= THETA)))
                audit["max_T_mean_abs_error"] = max(audit["max_T_mean_abs_error"],
                                                     float(np.max(np.abs(full-local), initial=0)))
                local_boxes, _ = frame.boxes(.10,complete_decisions(frame,links,local),cfg,image.shape[:2])
                audit["box_mismatches"] += int(not same(boxes, local_boxes))
    if args.mode == "audit":
        print(audit)
        if audit["decision_mismatches"] or audit["box_mismatches"]:
            raise RuntimeError("Full and on-demand decoding disagree")
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    rows = [dict(model=args.model, dataset=dataset, split=args.split, images=len(entries), configuration=label,
                 sha256=digest, **accuracy(total), **extras[label]) for label,total in totals.items()]
    if args.mode == "official":
        for r in rows:
            r["paper_H"] = OFFICIAL[args.model]
            r["default_gap_pp"] = 100*rows[0]["H"]-r["paper_H"]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_csv(args.output, rows)
    for r in rows:
        print(r["configuration"], *(f'{100*r[k]:.4f}' for k in "PRH"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=(*MANIFEST,*OFFICIAL))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root")
    p.add_argument("--split", choices=("val","test"), default="val")
    p.add_argument("--mode", choices=("locked","grid","transfer","sensitivity","ablation","audit","official"), default="locked")
    p.add_argument("--variants", nargs="+")
    p.add_argument("--output",type=Path,default=ROOT/"runs/evaluation.csv")
    p.add_argument("--limit",type=int)
    p.add_argument("--area",type=float,choices=AREAS,help="Previously selected validation area for locked testing")
    p.add_argument("--allow-new-checkpoint",action="store_true", help="Use a newly trained checkpoint without the archived digest")
    args=p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.mode in {"grid","transfer"} and args.split != "val":
        p.error("Parameter selection requires the validation split")
    if (args.mode == "official") != (args.model in OFFICIAL):
        p.error("Official checkpoints require --mode official")
    setup()
    run(args)


if __name__ == "__main__":
    main()
