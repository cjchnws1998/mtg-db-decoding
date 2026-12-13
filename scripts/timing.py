"""Time the five paths with rotating CUDA evaluation order."""
import argparse
from pathlib import Path
from statistics import fmean, median

import torch

from mtg.final_mean_supplement import full_measure
from mtg.mean_lazy_reviewer import measure
from mtg.pipeline import cases, image_tensor, load_config, load_detector, setting, setup
from mtg.validate_locked_postprocess import write_csv

ROLES=(("FP32","B*"),("FP32","Full T"),("FP32","On-demand T"),("FP16","B*"),("FP16","On-demand T"))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data-root")
    p.add_argument("--limit",type=int)
    p.add_argument("--warmup",type=int,default=30)
    p.add_argument("--output",type=Path,default=Path("runs/timing"))
    a=p.parse_args()
    if a.warmup<0 or (a.limit is not None and a.limit<1):
        p.error("Invalid warmup or image limit")
    setup()
    name="exp0_r18_strong_sgd_restart_s42"
    cfg=load_config(name,a.data_root)
    model=load_detector(name,a.checkpoint)
    entries=cases(cfg,"ic15","test")
    warmup=entries[:a.warmup]
    base=setting("ic15")
    method=dict(base,a_min=.10)
    rows=[]
    for i,case in enumerate(warmup+entries[:a.limit],-len(warmup)):
        image,tensor,_=image_tensor(case,cfg["inference"])
        offset=i%len(ROLES)
        for precision,label in ROLES[offset:]+ROLES[:offset]:
            with torch.autocast("cuda",dtype=torch.float16,enabled=precision=="FP16"):
                if label=="Full T":
                    row=full_measure(model,tensor,image.shape[:2],method)
                else:
                    row=measure(model,tensor,image.shape[:2],base,method,label!="B*")
            if i>=0:
                rows.append(dict(image=case[0].name,precision=precision,configuration=label,**row))
    a.output.mkdir(parents=True,exist_ok=True)
    fields=set().union(*(r.keys() for r in rows))
    for row in rows:
        for field in sorted(fields-row.keys()):
            row[field]=0.
    write_csv(a.output/"per_image.csv",rows)
    summary=[]
    for precision,label in ROLES:
        subset=[r for r in rows if r["precision"]==precision and r["configuration"]==label]
        record=dict(precision=precision,configuration=label,images=len(subset))
        for field in sorted(fields-{"image","precision","configuration"}):
            values=[r[field] for r in subset]
            record[f"mean_{field}"]=fmean(values)
            record[f"median_{field}"]=median(values)
        record.update(fps_mean=1000/record["mean_total_ms"],fps_median=1000/record["median_total_ms"])
        summary.append(record)
        print(precision,label,record["mean_total_ms"],record["fps_mean"])
    write_csv(a.output/"summary.csv",summary)


if __name__=="__main__":
    main()
