"""B07: one batch of Ablation 2, auxiliary weighting and epoch diagnostics.
No hidden labels, pixel masks or pathology constraints. EMA is owned by caller.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from puc_engine.ema_teacher import WarmupEMA
from puc_engine.views import make_views
from puc_engine.consistency import sshr_outputs, presence_gate, cam_consistency
from puc_engine.label_correction import recover_positives, correction_loss
from puc_engine.objective import classification_loss


@dataclass(frozen=True)
class Ablation2Config:
    warmup_epochs: int = 15
    decay: float = .99
    weighting: str = 'uncertainty'
    lambda_cons: float = 1.
    lambda_corr: float = 1.
    observed_threshold: float = .5
    confidence_threshold: float | tuple = .8
    stability_threshold: float | tuple = .6
    brightness: float = .1
    contrast: float = .1
    saturation: float = .1
    flip_prob: float = .5
    quarter_turn: bool = False

    def __post_init__(self):
        WarmupEMA(self.warmup_epochs, self.decay)  # validates schedule
        if self.weighting not in ('fixed', 'uncertainty'):
            raise ValueError('Unknown auxiliary weighting')
        for name in ('lambda_cons', 'lambda_corr'):
            v = getattr(self, name)
            if isinstance(v, bool) or not math.isfinite(v) or v < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('observed_threshold','brightness','contrast','saturation','flip_prob'):
            v = getattr(self, name)
            if isinstance(v, bool) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        for name in ('confidence_threshold','stability_threshold'):
            value=getattr(self,name)
            vals=tuple(value) if isinstance(value,(list,tuple)) else (value,)
            if len(vals) not in (1,4) or any(isinstance(v,bool) or not math.isfinite(v) or not 0<=v<=1 for v in vals):
                raise ValueError(f'{name} must be one or four values in [0,1]')
            object.__setattr__(self,name,float(vals[0]) if len(vals)==1 else tuple(map(float,vals)))
        if type(self.quarter_turn) is not bool:
            raise ValueError('quarter_turn must be bool')

    def contract(self):
        return {k:list(v) if isinstance(v,tuple) else v for k,v in asdict(self).items()}


class AuxiliaryWeighting(nn.Module):
    """Anchor PU at 1. Learn bounded log variances for active auxiliary losses.

    exp(-s)*lambda*L + s, s=2*tanh(raw/2). No regularizer or gradient
    when the relevant gate is empty or lambda is zero. Two scalar parameters
    permit set_to_none=True to skip momentum updates of inactive tasks.
    This is a bounded uncertainty-inspired surrogate, not a calibrated variance.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.weighting == 'uncertainty':
            self.raw_cons = nn.Parameter(torch.zeros(()))
            self.raw_corr = nn.Parameter(torch.zeros(()))

    def coefficient(self, name):
        lam = getattr(self.config, 'lambda_'+name)
        if self.config.weighting == 'fixed':
            return lam
        s = 2 * torch.tanh(getattr(self,'raw_'+name) / 2)
        return lam * torch.exp(-s)

    def forward(self, pu, cons, corr, *, cons_active, corr_active):
        total = pu.float()
        for name, loss, active in (('cons',cons,cons_active), ('corr',corr,corr_active)):
            lam = getattr(self.config,'lambda_'+name)
            if not active or lam == 0:
                continue
            if self.config.weighting == 'fixed':
                total = total + lam * loss.float()
            else:
                s = 2 * torch.tanh(getattr(self,'raw_'+name) / 2)
                total = total + lam * torch.exp(-s) * loss.float() + s
        return total


@dataclass
class BatchResult:
    total: torch.Tensor
    pu: torch.Tensor
    cons: torch.Tensor
    corr: torch.Tensor
    probability: torch.Tensor
    eligible: torch.Tensor | None = None
    recovery: object = None


def ablation2_batch(student, images, observed, criterion, head_weights, ema,
                    weighting, *, risk_meter=None):
    """Return loss without stepping optimizer. Caller manages autocast and EMA.

    Warm-up uses exactly the base view, no extra RNG draws or Teacher. Active
    phase uses strong Student, weak+strong Teacher; original observed labels
    are immutable. Consistency includes only reliable observed positives (B05).
    B06 recovered pairs enter correction only, not PU or the manifest.
    """
    if criterion is None or ema.last_epoch < 0:
        raise ValueError('Ablation 2 requires PU criterion and begin_epoch')
    cfg = weighting.config
    if (ema.warmup_epochs, ema.decay) != (cfg.warmup_epochs, cfg.decay):
        raise ValueError('EMA and objective configuration mismatch')
    if not ema.active:
        logits, _ = sshr_outputs(student(images))
        pu = classification_loss(logits, observed, head_weights, criterion, risk_meter)
        zero = pu.detach().new_zeros(())
        return BatchResult(pu, pu, zero, zero, logits[-1].detach().float().sigmoid())
    views = make_views(images, brightness=cfg.brightness, contrast=cfg.contrast,
                       saturation=cfg.saturation, flip_prob=cfg.flip_prob,
                       quarter_turn=cfg.quarter_turn)
    # Teacher first: discard unused large feature maps before Student backward.
    with torch.no_grad():
        tl, tc = sshr_outputs(ema.predict(views.weak))
        eligible = presence_gate(observed, tl[-1], observed_threshold=cfg.observed_threshold)
        if cfg.lambda_corr > 0:
            tl2, tc2 = sshr_outputs(ema.predict(views.strong))
            recovery = recover_positives(observed, tl[-1], tl2[-1], tc[-1], tc2[-1],
                                         views.geometry, confidence_threshold=cfg.confidence_threshold,
                                         stability_threshold=cfg.stability_threshold)
            del tl2, tc2
        else:
            recovery = None
    sl, sc = sshr_outputs(student(views.strong))
    pu = classification_loss(sl, observed, head_weights, criterion, risk_meter)
    zero = pu.detach().new_zeros(())
    cons = (cam_consistency(sc, tc, views.geometry, eligible, head_weights=head_weights)
            if cfg.lambda_cons > 0 else zero)
    corr = (correction_loss(sl, observed, recovery, head_weights=head_weights)
            if recovery is not None else zero)
    total = weighting(pu, cons, corr, cons_active=bool(eligible.any()),
                      corr_active=recovery is not None and bool(recovery.accepted.any()))
    return BatchResult(total, pu, cons, corr, sl[-1].detach().float().sigmoid(), eligible, recovery)


class AuxiliaryMeter:
    """Epoch statistics; audit accepted image/class pairs without clean labels."""
    def __init__(self, classes):
        self.classes = tuple(classes)
        self.batches = self.active_batches = 0
        self.losses = None
        self.eligible = self.unknown = self.accepted = None
        self.records = []

    @torch.no_grad()
    def update(self, result, observed, ids):
        self.batches += 1
        values = torch.stack([v.detach().float() for v in (result.total,result.pu,result.cons,result.corr)])
        self.losses = values if self.losses is None else self.losses + values
        if result.eligible is None:
            return
        self.active_batches += 1
        eligible = result.eligible.sum(0)
        unknown = (observed == 0).sum(0)
        a = result.recovery.accepted if result.recovery is not None else torch.zeros_like(result.eligible)
        accepted = a.sum(0)
        for name, value in [('eligible',eligible),('unknown',unknown),('accepted',accepted)]:
            current = getattr(self,name)
            setattr(self,name,value if current is None else current+value)
        if result.recovery is not None:
            indices = a.nonzero(as_tuple=False).cpu().tolist()
            scores = torch.stack([result.recovery.confidence[a],result.recovery.stability[a],result.recovery.weights[a]],1).cpu().tolist()
            for (i,c),(p,j,w) in zip(indices,scores):
                self.records.append(dict(image_id=ids[i],class_name=self.classes[c],confidence=p,stability=j,weight=w))

    def summary(self, ema, weighting):
        if not self.batches:
            raise ValueError('No batches to summarize')
        return dict(batches=self.batches,active_batches=self.active_batches,
                    teacher_active=ema.active,ema_updates=ema.num_updates,
                    losses=dict(zip(('total','pu','cons','corr'),(self.losses/self.batches).cpu().tolist())),
                    classes=list(self.classes), **{n:(getattr(self,n).cpu().tolist() if getattr(self,n) is not None else [0]*len(self.classes)) for n in ('eligible','unknown','accepted')},
                    coefficients={n:float(torch.as_tensor(weighting.coefficient(n)).detach().cpu()) for n in ('cons','corr')})
