"""Local interfaces around external DB decoders and torchvision backbones."""
import re
import torch
from torch import nn
from torchvision import models
from torchvision.ops import deform_conv2d
from mtg.upstream import module
from mtg.models.t2p import T2P


class TorchvisionDCN(nn.Module):
    """Adapt an existing convolution to the torchvision operator API."""
    def __init__(self, convolution, legacy_layout=False):
        super().__init__()
        self.weight=convolution.weight
        self.stride=convolution.stride
        self.padding=convolution.padding
        self.legacy_layout=legacy_layout
        self.offset_mask=nn.Conv2d(convolution.in_channels,27,3,stride=1 if legacy_layout else convolution.stride,padding=1)

    def forward(self,x):
        fields=self.offset_mask(x)
        offset,mask=fields[:,:18],fields[:,18:].sigmoid()
        if self.legacy_layout and self.stride!=(1,1):
            height,width=((n-1)//step+1 for n,step in zip(x.shape[-2:],self.stride))
            count=height*width
            offset=offset.flatten(1)[:,:18*count].reshape(-1,18,height,width).contiguous()
            mask=mask.flatten(1)[:,:9*count].reshape(-1,9,height,width).contiguous()
        return deform_conv2d(x,offset,self.weight,stride=self.stride,
                             padding=self.padding,mask=mask)


class DBNet(nn.Module):
    """Reuse upstream FPN/ASF/head objects without vendoring their implementation."""
    def __init__(self,backbone="resnet18",pretrained=False,use_asf=True,**unused):
        super().__init__()
        self.backbone=getattr(models,backbone)(weights=None)
        self.backbone.fc=nn.Identity()
        for level in (2,3,4):
            for block in getattr(self.backbone,"layer"+str(level)):
                block.conv2=TorchvisionDCN(block.conv2,legacy_layout=backbone=="resnet50")
        path="decoders.seg_detector_asf" if use_asf else "decoders.seg_detector"
        name="SegSpatialScaleDetector" if use_asf else "SegDetector"
        channels=[64,128,256,512] if backbone=="resnet18" else [256,512,1024,2048]
        self.decoder=getattr(module(path),name)(in_channels=channels,adaptive=True,k=50)
        self.probability_head=nn.Sequential(*list(self.decoder.binarize.children())[:-1])
        self.threshold_head=nn.Sequential(*list(self.decoder.thresh.children())[:-1])
        # Upstream forward now returns the feature presented to its head.
        self.decoder.binarize=nn.Identity()
        self.wfem=nn.ModuleDict()
        self.strip_asf=nn.Identity()
        self.t2p=None
        self.packed_probability_head=False
        self.k=50

    @property
    def stages(self):
        return [getattr(self.backbone,"layer"+str(i)) for i in range(1,5)]

    def fused_features(self,image):
        trunk=self.backbone
        x=trunk.maxpool(trunk.relu(trunk.bn1(trunk.conv1(image))))
        levels=[]
        for stage in self.stages:
            x=stage(x)
            levels.append(x)
        # decoder.eval preserves upstream's feature-output branch even during training.
        active=self.decoder.training
        self.decoder.training=False
        try:
            return self.decoder(levels)
        finally:
            self.decoder.training=active

    def forward(self,image,probability_only=False):
        fused=self.fused_features(image)
        if self.t2p is None:
            logits=self.probability_head(fused)
            t=None if probability_only else self.threshold_head(fused)
        else:
            p=self.probability_head[:-1](fused)
            guide=p if getattr(self.t2p,"guide_from_probability",False) else self.threshold_head[:-1](fused)
            logits=self.probability_head[-1](self.t2p(p,guide))
            t=None if probability_only else self.threshold_head(fused)
        probability=logits.float().sigmoid()
        if probability_only:
            return probability
        threshold=t.float().sigmoid()
        return dict(probability=probability,threshold=threshold,
                    binary=torch.sigmoid(self.k*(probability-threshold)),probability_logits=logits.float())

    def load_state_dict(self,state,strict=True,assign=False):
        current={}
        prefixes={"stem.0.":"backbone.conv1.","stem.1.":"backbone.bn1.",
                  "asf.reduce.":"decoder.concat_attention.conv.",
                  "asf.spatial.":"decoder.concat_attention.enhanced_attention.spatial_wise.",
                  "asf.scores.":"decoder.concat_attention.enhanced_attention.attention_wise."}
        for name,value in state.items():
            target=name
            for source,dest in prefixes.items():
                if target.startswith(source):
                    target=dest+target[len(source):]
                    break
            target=re.sub(r"^stages\.([0-3])\.",lambda m:"backbone.layer"+str(int(m[1])+1)+".",target)
            target=re.sub(r"^lateral\.([0-3])\.",lambda m:"decoder.in"+str(int(m[1])+2)+".",target)
            target=re.sub(r"^output\.([0-3])\.",lambda m:"decoder.out"+str(int(m[1])+2)+("." if m[1]=="0" else ".0."),target)
            current[target]=value
        for name,value in list(current.items()):
            if name.startswith("threshold_head."):
                current["decoder.thresh."+name[len("threshold_head."):]]=value
        return super().load_state_dict(current,strict=strict,assign=assign)
