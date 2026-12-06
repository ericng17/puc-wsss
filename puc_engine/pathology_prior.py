"""B14: optional soft spatial co-occurrence prior for LUAD only.
Uses detached EMA CAMs, observed labels and B06 recovery. No hidden labels,
pixel GT, synthetic masks, or changes to the nnPU class prior.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch.nn import functional as F
from puc_engine.label_correction import Recovery, _labels, _matching
from puc_engine.views import transform_batch

LUAD_CLASSES = ('TE', 'NEC', 'LYM', 'TAS')


@dataclass(frozen=True)
class PathologyConfig:
    radius: int = 2  # Chebyshev distance in native deep-CAM cells, not pixels
    nec_floor: float = .25
    lym_floor: float = .50
    observed_partner_confidence: float = .5
    unknown_partner_confidence: float = .8
    partner_stability: float = .6
    activation_threshold: float = .5
    relative_threshold: float = .5
    min_support: float = .05
    min_dynamic_range: float = .05
    # Optional strict variant, NOT the default pilot.
    strict_nec: bool = False
    strict_nec_min_support: float = .1

    def __post_init__(self):
        if type(self.radius) is not int or not 0 <= self.radius <= 16:
            raise ValueError('radius must be an integer in [0,16]')
        if type(self.strict_nec) is not bool:
            raise ValueError('strict_nec must be bool')
        for k, v in asdict(self).items():
            if k in ('radius','strict_nec'): continue
            if isinstance(v,bool) or not math.isfinite(v) or not 0 < v <= 1:
                raise ValueError(k+' must be in (0,1]')

    def contract(self):
        return dict(version=1, class_names=list(LUAD_CLASSES), **asdict(self))


@dataclass(frozen=True)
class PathologyAudit:
    candidates: torch.Tensor
    support: torch.Tensor
    factor: torch.Tensor
    partner_reliable: torch.Tensor


@torch.no_grad()
def apply_pathology_prior(observed, recovery, weak_cam, strong_cam, geometry, *,
                          config=PathologyConfig(), class_names=LUAD_CLASSES):
    """Return filtered Recovery + audit. B06 candidates remain immutable.

    For NEC -> TE, LYM -> TAS, find candidate pixels supported by BOTH
    teacher views. Compute fraction near reliable partner consensus pixels.
    Partner reliability requires confidence, evidence and spatial IoU; an
    observed positive alone is not proof of spatial support. Soft factors
    attenuate correction BCE even when partner missing. TE/TAS unchanged.
    """
    if tuple(class_names) != LUAD_CLASSES:
        raise ValueError('B14 supports LUAD class order TE,NEC,LYM,TAS only')
    _labels(observed)
    if observed.shape[1] != 4 or not isinstance(recovery, Recovery):
        raise ValueError('Expected LUAD B06 Recovery')
    a = recovery.accepted
    if a.shape != observed.shape or a.dtype != torch.bool or a.device != observed.device or (a & (observed != 0)).any():
        raise ValueError('Invalid B06 candidate mask')
    for name in ('confidence','stability','weights'):
        x = getattr(recovery,name)
        _matching(x, observed.shape, observed.device, name)
        if not ((x>=0)&(x<=1)).all(): raise ValueError('Invalid '+name)
    if recovery.evidence.shape != a.shape or recovery.evidence.dtype != torch.bool or recovery.evidence.device != a.device:
        raise ValueError('Invalid evidence')
    if (recovery.weights[~a]!=0).any() or (recovery.weights[a]<=0).any():
        raise ValueError('Invalid B06 weights')
    if weak_cam.ndim != 4 or weak_cam.shape[:2] != observed.shape or min(weak_cam.shape[-2:])<=0:
        raise ValueError('Expected BCHW CAMs')
    for name,cam in [('weak',weak_cam),('strong',strong_cam)]:
        _matching(cam,weak_cam.shape,observed.device,name)
    def region(cam):
        lo=cam.amin((-2,-1),keepdim=True); hi=cam.amax((-2,-1),keepdim=True)
        mask=(cam>config.activation_threshold)&(cam>lo+config.relative_threshold*(hi-lo))
        reliable=(mask.float().mean((-2,-1))>=config.min_support)&((hi-lo).flatten(1).squeeze(1)>=config.min_dynamic_range)
        return mask,reliable
    ma,ea=region(weak_cam.detach().float().sigmoid())
    mb,eb=region(transform_batch(strong_cam.detach().float(),geometry,inverse=True).sigmoid())
    joint=ma&mb
    partner_threshold=torch.where(observed==1,config.observed_partner_confidence,config.unknown_partner_confidence)
    reliable=ea&eb&recovery.evidence&(recovery.confidence>=partner_threshold)&(recovery.stability>=config.partner_stability)&joint.any((-2,-1))
    partner=joint&reliable[:,:,None,None]
    r=config.radius
    near=F.max_pool2d(partner.float(),kernel_size=2*r+1,stride=1,padding=r)>0 if r else partner
    support=torch.ones_like(recovery.weights,dtype=torch.float32)
    factor=torch.ones_like(support)
    accepted=a.clone()
    for target,source,floor in [(1,0,config.nec_floor),(2,3,config.lym_floor)]:
        mask=joint[:,target]
        score=(mask&near[:,source]).sum((-2,-1)).float()/mask.sum((-2,-1)).clamp_min(1)
        support[:,target]=score
        factor[:,target]=floor+(1-floor)*score
        if target==1 and config.strict_nec:
            accepted[:,target] &= score>=config.strict_nec_min_support
    weights=recovery.weights.detach().float()*factor*accepted.float()
    return Recovery(accepted,recovery.confidence,recovery.stability,recovery.evidence,weights),PathologyAudit(a.clone(),support,factor,reliable)
