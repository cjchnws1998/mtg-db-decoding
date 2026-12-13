"""Rebuild local figure arrays from licensed external data and a checkpoint."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from mtg.pipeline import load_config,load_detector,cases,image_tensor,truth,baseline,method,setting,setup
from mtg.ic15_split_postprocess import Components
from mtg.diagnose_split_threshold import seed_mask


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data-root",required=True)
    a=p.parse_args()
    setup()
    name="exp0_r18_strong_sgd_restart_s42"
    cfg=load_config(name,a.data_root)
    model=load_detector(name,a.checkpoint)
    entries={c[0].name:c for c in cases(cfg,"ic15","test")}
    for path in Path("figures/source_data").glob("Fig*.json"):
        if path.stem.endswith("_values"):
            continue
        meta=json.loads(path.read_text())
        case=entries[meta["image"]]
        image,tensor,scale=image_tensor(case,cfg["inference"])
        pred=model(tensor)
        prob,t=(pred[k][0,0].cpu().numpy() for k in ("probability","threshold"))
        gt,flags,_=truth(case)
        boxes=baseline(prob,image.shape[:2],cfg["inference"],setting("ic15"))
        final,_=method(prob,t,image.shape[:2],cfg["inference"],setting("ic15"))
        x,y,u,v=meta["crop"]
        arrays=dict(image=cv2.cvtColor(image[y:v,x:u],cv2.COLOR_BGR2RGB),gt=np.array(gt),
                    b=np.array(boxes).reshape(-1,4,2),f=np.array(final).reshape(-1,4,2),scale=np.array(scale),
                    P=cv2.resize(prob,image.shape[1::-1])[y:v,x:u],
                    T=cv2.resize(t,image.shape[1::-1])[y:v,x:u])
        if "bounds" in meta:
            frame=Components(prob,True)
            seeds,assigned=seed_mask(frame,meta["parent"],meta["tau"])
            x0,y0,x1,y1=meta["bounds"]
            _,mask,_,_=frame.patch(meta["parent"])
            yy,xx=np.where((assigned>0)&(seeds==0))
            arrays.update(mask=mask,assignment=assigned,yy=yy+y0,xx=xx+x0,
                          p_native=prob[y0:y1,x0:x1],t_native=t[y0:y1,x0:x1])
            y0,x0,y1,x1=meta["roi"]
            arrays["t_roi"]=t[y0:y1,x0:x1]
        np.savez_compressed(path.with_suffix(".npz"),**arrays,metadata=json.dumps(meta))
        print(path.stem,meta["image"])


if __name__=="__main__":
    main()
