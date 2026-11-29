"""Shared four-head classification and per-epoch diagnostics."""
import torch
from torch.nn import functional as F
from losses import ClasswiseNNPU, sshr_classification_loss

HEADS = ('out_56','out_28_1','out_28_2','out_deep')

class RiskMeter:
    def __init__(self):
        self.n = 0
        self.total = None
    def update(self, stats):
        keys = ('positive_risk','negative_risk_raw','negative_risk_clipped','clipped','positive_count')
        with torch.no_grad():
            vals = torch.stack([torch.stack([s[k].float() for k in keys]+[(s['positive_count']==0).float()]) for s in stats])
            self.total = vals if self.total is None else self.total + vals
            self.n += 1
    def summary(self, classes):
        if not self.n: return None
        vals = (self.total / self.n).cpu().tolist()
        keys = ('mean_positive_risk','mean_raw_negative_risk','mean_clipped_negative_risk','clip_fraction','mean_positive_count','no_positive_fraction')
        return dict(batches=self.n, classes=list(classes), heads={h:dict(zip(keys, v)) for h,v in zip(HEADS,vals)})

def classification_loss(heads, labels, weights, criterion=None, meter=None):
    if len(heads)!=4 or len(weights)!=4: raise ValueError('Expected four SSHR heads')
    if criterion is None:
        return sum(w*F.multilabel_soft_margin_loss(z, labels) for w,z in zip(weights,heads))
    loss, stats = sshr_classification_loss(heads, labels, criterion, weights, return_stats=True)
    if meter is not None: meter.update(stats)
    return loss
