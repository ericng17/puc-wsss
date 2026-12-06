"""B14 full batch: same B12/B07 training, only recovery prior added."""
import torch
from puc_engine.ablation2 import BatchResult, AuxiliaryMeter, ablation2_batch
from puc_engine.views import make_views
from puc_engine.consistency import sshr_outputs, presence_gate, cam_consistency
from puc_engine.label_correction import recover_positives, correction_loss
from puc_engine.objective import classification_loss
from puc_engine.pathology_prior import apply_pathology_prior, PathologyConfig


def full_batch(student, images, observed, criterion, head_weights, ema, weighting, *, risk_meter=None, pathology=PathologyConfig()):
    if criterion is None or ema.last_epoch < 0:
        raise ValueError('Full requires PU criterion and begin_epoch')
    cfg=weighting.config
    if (ema.warmup_epochs,ema.decay)!=(cfg.warmup_epochs,cfg.decay):
        raise ValueError('EMA and objective configuration mismatch')
    if not ema.active:
        return ablation2_batch(student,images,observed,criterion,head_weights,ema,weighting,risk_meter=risk_meter)
    views=make_views(images,brightness=cfg.brightness,contrast=cfg.contrast,saturation=cfg.saturation,flip_prob=cfg.flip_prob,quarter_turn=cfg.quarter_turn)
    audit=None
    with torch.no_grad():
        tl,tc=sshr_outputs(ema.predict(views.weak))
        eligible=presence_gate(observed,tl[-1],observed_threshold=cfg.observed_threshold)
        if cfg.lambda_corr>0:
            tl2,tc2=sshr_outputs(ema.predict(views.strong))
            recovery=recover_positives(observed,tl[-1],tl2[-1],tc[-1],tc2[-1],views.geometry,confidence_threshold=cfg.confidence_threshold,stability_threshold=cfg.stability_threshold)
            recovery,audit=apply_pathology_prior(observed,recovery,tc[-1],tc2[-1],views.geometry,config=pathology)
            del tl2,tc2
        else:
            recovery=None
    sl,sc=sshr_outputs(student(views.strong))
    pu=classification_loss(sl,observed,head_weights,criterion,risk_meter)
    zero=pu.detach().new_zeros(())
    cons=cam_consistency(sc,tc,views.geometry,eligible,head_weights=head_weights) if cfg.lambda_cons>0 else zero
    corr=correction_loss(sl,observed,recovery,head_weights=head_weights) if recovery is not None else zero
    total=weighting(pu,cons,corr,cons_active=bool(eligible.any()),corr_active=recovery is not None and bool(recovery.accepted.any()))
    result=BatchResult(total,pu,cons,corr,sl[-1].detach().float().sigmoid(),eligible,recovery)
    result.pathology_audit=audit
    return result


class PathologyMeter(AuxiliaryMeter):
    def __init__(self,classes):
        super().__init__(classes)
        self.prior_totals=None
        self.pathology_records=[]

    @torch.no_grad()
    def update(self,result,observed,ids):
        super().update(result,observed,ids)
        audit=getattr(result,'pathology_audit',None)
        if audit is None: return
        a=audit.candidates
        accepted=result.recovery.accepted
        stats=torch.stack([a.sum(0),(a&~accepted).sum(0),(a&(audit.factor<1)).sum(0),(audit.support*a).sum(0),(audit.factor*a).sum(0)])
        self.prior_totals=stats if self.prior_totals is None else self.prior_totals+stats
        indices=a.nonzero(as_tuple=False).cpu().tolist()
        values=torch.stack([audit.support[a],audit.factor[a],accepted[a].float(),result.recovery.confidence[a],result.recovery.stability[a]],1).cpu().tolist()
        for (i,c),(support,factor,keep,p,j) in zip(indices,values):
            self.pathology_records.append(dict(image_id=ids[i],class_name=self.classes[c],support=support,factor=factor,accepted=bool(keep),confidence=p,stability=j))

    def summary(self,ema,weighting):
        result=super().summary(ema,weighting)
        if self.prior_totals is not None:
            n,rejected,attenuated,support,factor=self.prior_totals.cpu().tolist()
            result['pathology']=dict(candidates=[int(v) for v in n],rejected=[int(v) for v in rejected],attenuated=[int(v) for v in attenuated],mean_support=[s/k if k else None for s,k in zip(support,n)],mean_factor=[s/k if k else None for s,k in zip(factor,n)])
        return result
