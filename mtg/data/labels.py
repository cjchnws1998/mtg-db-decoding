"""Read plain annotations and adapt upstream target builders."""
from pathlib import Path
import numpy as np
from mtg.upstream import module


def read_annotation(path):
    polygons,ignored,texts=[],[],[]
    for record in Path(path).read_text(encoding="utf-8-sig").splitlines():
        fields=record.split(",")
        if len(fields)<9:
            continue
        polygons.append(np.asarray(fields[:8],np.float32).reshape(4,2))
        text=",".join(fields[8:])
        texts.append(text)
        ignored.append(text=="###" or text=="#")
    return polygons,ignored,texts


def make_targets(shape,polygons,ignored,shrink_ratio=.4,threshold_min=.3,threshold_max=.7,**options):
    data=dict(image=np.zeros((*shape,3),np.uint8),polygons=np.asarray(polygons).copy(),
              ignore_tags=np.asarray(ignored).copy(),filename="local augmentation",is_training=True)
    shrink=module("data.processes.make_seg_detection_data").MakeSegDetectionData(shrink_ratio=shrink_ratio)
    border=module("data.processes.make_border_map").MakeBorderMap(shrink_ratio=shrink_ratio,
                       thresh_min=threshold_min,thresh_max=threshold_max)
    data=border.process(shrink.process(data))
    return dict(probability=data["gt"],mask=data["mask"][None],
                threshold=data["thresh_map"][None],threshold_mask=data["thresh_mask"][None])
