"""Translate the local output dictionary into the upstream loss API."""
from torch import nn
from mtg.upstream import module


class DBLoss(nn.Module):
    def __init__(self,alpha=5.,beta=10.,**options):
        super().__init__()
        self.criterion=module("decoders.seg_detector_loss").L1BalanceCELoss(bce_scale=alpha,l1_scale=beta)

    def forward(self,prediction,target):
        pred=dict(binary=prediction["probability"],thresh=prediction["threshold"],thresh_binary=prediction["binary"])
        batch=dict(gt=target["probability"],mask=target["mask"][:,0],
                   thresh_map=target["threshold"][:,0],thresh_mask=target["threshold_mask"][:,0])
        loss,metrics=self.criterion(pred,batch)
        return loss,dict(bce=metrics["bce_loss"].detach(),dice=metrics["thresh_loss"].detach(),
                         l1=metrics["l1_loss"].detach())
