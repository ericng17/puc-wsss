"""B05 spatial CAM consistency for the four SSHR heads.

No pixel labels. Teacher is detached; only Student receives gradients.
"""
import math
import torch
from puc_engine.views import transform_batch

HEAD_WEIGHTS=(.10,.15,.25,.50)


def sshr_outputs(output):
    """Extract four logits and four raw CAMs from verified SSHR Net.forward."""
    if not isinstance(output,(tuple,list)) or len(output)!=10:
        raise ValueError('Expected SSHR Net.forward 10 outputs; verify baseline interface')
    logits=tuple(output[:4]); cams=tuple(output[5:9])
    if any(z.ndim!=2 or a.ndim!=4 or z.shape!=a.shape[:2] for z,a in zip(logits,cams)):
        raise ValueError('SSHR logits/CAM shapes do not match')
    return logits,cams


def presence_gate(observed, teacher_deep_logits, *, observed_threshold=.5,
                  unknown_threshold=None):
    """Select reliable class maps, not pixel pseudo-labels.

    By default no S=0 map is supervised here. Optional unknown gate is a
    candidate, not a recovered label; B06 adds separate spatial checks.
    """
    for v in (observed_threshold,unknown_threshold):
        if v is not None and (not math.isfinite(v) or not 0<=v<=1):
            raise ValueError('Thresholds must be in [0,1]')
    if observed_threshold is None:
        raise ValueError('observed_threshold is required')
    if observed.ndim!=2 or observed.shape!=teacher_deep_logits.shape or observed.device!=teacher_deep_logits.device:
        raise ValueError('Expected aligned BxC labels/logits on same device')
    if not torch.all((observed==0)|(observed==1)):
        raise ValueError('Observed labels must be binary')
    with torch.no_grad():
        p=teacher_deep_logits.detach().float().sigmoid()
        known=(observed==1)&(p>=observed_threshold)
        if unknown_threshold is not None:
            known=known|((observed==0)&(p>=unknown_threshold))
        return known


def cam_consistency(student_cams, teacher_cams, geometry, eligible, *,
                    head_weights=HEAD_WEIGHTS, return_stats=False):
    """Per-head masked spatial MSE on sigmoid(raw CAM), in FP32.

    Strong Student maps are inverse-transformed into weak Teacher space.
    Weight denominator is selected sample-class pairs, not all B*C pairs.
    No eligible pairs -> differentiable zero. No interpolation, no resizing.
    Sigmoid is a bounded activation, not a calibrated pixel probability.
    """
    if len(student_cams)!=4 or len(teacher_cams)!=4 or len(head_weights)!=4:
        raise ValueError('Expected four SSHR CAMs and head weights')
    if any(not math.isfinite(w) or w<0 for w in head_weights) or sum(head_weights)<=0:
        raise ValueError('Head weights must be nonnegative with positive sum')
    if eligible.ndim!=2 or eligible.dtype!=torch.bool or not eligible.numel():
        raise ValueError('eligible must be nonempty BxC bool tensor')
    denom=eligible.sum().clamp_min(1).float()
    mask=eligible.float()
    losses=[]; aligned=[]
    for s,t in zip(student_cams,teacher_cams):
        if s.ndim!=4 or t.shape!=s.shape or s.shape[:2]!=eligible.shape or s.device!=t.device or s.device!=eligible.device or not s.is_floating_point() or not t.is_floating_point():
            raise ValueError('Expected matching floating BCHW CAMs, BxC gate and devices')
        if min(s.shape[-2:])==0:
            raise ValueError('Empty CAM spatial dimension')
        a=transform_batch(s.float(),geometry,inverse=True).sigmoid()
        b=t.detach().float().sigmoid()
        mse=(a-b).square().mean((-2,-1))
        losses.append((mse*mask).sum()/denom)
        if return_stats:
            aligned.append(mse.detach())
    loss=sum(w*v for w,v in zip(head_weights,losses))/sum(head_weights)
    if not return_stats:
        return loss
    return loss, {'head_mse':torch.stack([v.detach() for v in losses]),
                  'pair_mse':torch.stack(aligned),
                  'eligible_count':eligible.sum().detach(),
                  'eligible_per_class':eligible.sum(0).detach()}
