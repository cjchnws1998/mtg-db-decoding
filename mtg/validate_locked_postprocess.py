"""Dataset/configuration adapters and external DB geometry calls."""
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from mtg.audit import RESULTS
from mtg.data.geometry import valid_polygon
from mtg.ic15_split_postprocess import Components, decode, expand, get_score
from mtg.polygon_split import PolygonComponents
from mtg.upstream import representer
from mtg.utils.official_inference import mini_box, official_polygons, restore_box

OUT=RESULTS/"locked_postprocess_validation"
PRH=("P","R","H")
COUNTS=("tp","gt","pred","ignored_pred")
MEMBERS=json.loads((Path(__file__).resolve().parents[1]/"configs/models.json").read_text())
MEMBERS={dataset:[name for name,r in MEMBERS.items() if r["dataset"]==dataset] for dataset in ("ic15","totaltext","td500")}
SIZE={"ic15":(100,500),"totaltext":(155,300),"td500":(30,197)}
TD500_EXCLUSIONS={"IMG_0158.JPG","IMG_0462.JPG","IMG_2099.JPG"}


def write_csv(path,rows):
    names=list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        output=csv.DictWriter(f,fieldnames=names)
        output.writeheader()
        output.writerows(rows)


def metadata(dataset,name):
    from mtg.pipeline import ROOT,load_config
    config=load_config(name)
    names=json.loads((ROOT/"splits"/config["data"]["split"]).read_text())["val"]
    return RESULTS/name,config,names


def expand_polygon(candidate,ratio,map_shape,image_shape,inference):
    if len(candidate.rect)<inference["minimum_polygon_vertices"]:
        return None
    try:
        offset=representer().unclip(candidate.rect.tolist(),unclip_ratio=ratio)
        if len(offset)!=1:
            return None
        points=np.asarray(offset[0],np.float32)
        if mini_box(points)[1]<inference["minimum_side_after_unclip"]:
            return None
        box=restore_box(points,map_shape,image_shape)
        valid_polygon(box)
        return box
    except (ValueError,TypeError):
        return None


def geometry(prob,shape,inference):
    if inference.get("is_output_polygon"):
        return (lambda labels:PolygonComponents(prob,labels,inference),
                lambda c,r:expand_polygon(c,r,prob.shape,shape,inference))
    return lambda labels:Components(prob,labels),lambda c,r:expand(c,r,prob.shape,shape)


def postprocess(prob,shape,inference,setting):
    if not inference.get("is_output_polygon"):
        return decode(prob,shape,setting)
    return official_polygons(prob,shape,dict(inference,**{k:setting[k] for k in ("box_thresh","unclip_ratio")})),[],{}

from mtg.diagnose_ic15_postprocess import accuracy
