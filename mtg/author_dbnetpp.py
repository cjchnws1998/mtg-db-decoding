"""Map official checkpoint names onto the external-decoder wrapper."""
import re
import torch
from mtg.models.dbnet import DBNet
from mtg.models.t2p import T2P
from mtg.models.self_gate import SelfGateT2P

T2P_MECHANISMS={"multiply":T2P,"self_gate":SelfGateT2P}


def load_author_r18(path,**options):
    model=DBNet()
    state=torch.load(path,map_location="cpu",weights_only=True)
    state=state.get("state_dict",state.get("model",state))
    mapped={}
    for name,value in state.items():
        name=re.sub(r"^(?:(?:model|module)\.)+","",name)
        if name in {"backbone.fc.weight","backbone.fc.bias","backbone.smooth.weight","backbone.smooth.bias"}:
            continue
        name=name.replace(".conv2_offset.",".conv2.offset_mask.")
        name=name.replace("decoder.binarize.","probability_head.")
        name=name.replace("decoder.thresh.","threshold_head.")
        mapped[name]=value
    model.load_state_dict(mapped)
    if options.get("t2p"):
        model.t2p=T2P_MECHANISMS[options.get("t2p_mechanism","multiply")](64)
    return model,dict(loaded_tensors=len(mapped))
