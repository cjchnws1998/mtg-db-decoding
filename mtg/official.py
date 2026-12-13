"""Load original author tensors into the external-module wrapper."""
import re
import torch
from mtg.models.dbnet import DBNet


def load(path,architecture):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    source=payload.get("state_dict",payload.get("model",payload))
    source={re.sub(r"^(?:(?:model|module)\.)+","",name):value for name,value in source.items()}
    asf=any("concat_attention" in name for name in source)
    model=DBNet(backbone="resnet50" if "R50" in architecture else "resnet18",use_asf=asf)
    mapped={}
    unused={"backbone.fc.weight","backbone.fc.bias","backbone.smooth.weight","backbone.smooth.bias"}
    for name,value in source.items():
        if name in unused:
            continue
        name=name.replace(".conv2_offset.",".conv2.offset_mask.")
        name=name.replace("decoder.binarize.","probability_head.").replace("decoder.thresh.","threshold_head.")
        mapped[name]=value
    model.load_state_dict(mapped)
    return model.cuda().eval(),asf
