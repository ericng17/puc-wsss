"""B06: confidence- and geometry-filtered pseudo-positive supervision.

No clean labels, pathology constraints, or mutation of the PU manifest.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from puc_engine.consistency import HEAD_WEIGHTS
from puc_engine.views import transform_batch


@dataclass(frozen=True)
class Recovery:
    accepted: torch.Tensor
    confidence: torch.Tensor
    stability: torch.Tensor
    evidence: torch.Tensor
    weights: torch.Tensor

    def stats(self):
        """Detached per-class counts/sums; aggregate sums across batches first."""
        a = self.accepted
        return dict(accepted_per_class=a.sum(0),
                    confidence_sum=(self.confidence * a).sum(0),
                    stability_sum=(self.stability * a).sum(0),
                    weight_sum=self.weights.sum(0))


def _labels(observed):
    if observed.ndim != 2 or not observed.numel() or not ((observed == 0) | (observed == 1)).all():
        raise ValueError('Expected nonempty binary BxC observed labels')


def _matching(x, shape, device, name):
    if x.shape != shape or x.device != device or not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError(f'Invalid shape, device, dtype or nonfinite values: {name}')


def _threshold(value, observed, name):
    t = torch.as_tensor(value, dtype=torch.float32, device=observed.device).detach()
    if t.ndim not in (0, 1) or (t.ndim == 1 and t.shape != (observed.shape[1],)) or not (torch.isfinite(t).all() and ((t >= 0) & (t <= 1)).all()):
        raise ValueError(f'{name}: expected scalar or C-vector in [0,1]')
    return t


@torch.no_grad()
def recover_positives(observed, weak_logits, strong_logits, weak_cam, strong_cam,
                      geometry, *, confidence_threshold=.8, stability_threshold=.6,
                      activation_threshold=.5, relative_threshold=.5,
                      min_support=.05, min_dynamic_range=.05):
    """Accept S=0 only when both Teacher views agree on class and localization.

    Inputs: deep logits BxC, corresponding raw deep CAMs BxCxHxW, and
    relative geometry from B05. Confidence is min(sigmoid(weak), sigmoid(strong)).
    Stability is IoU of absolute + relative thresholded sigmoid CAMs
    in weak coordinates. Relative threshold prevents dense positive maps
    from agreeing merely because all raw activations are above zero.
    Reject empty/flat maps even if they agree. Thresholds are engineering
    defaults, not calibrated probabilities or validated clinical rules.
    """
    _labels(observed)
    tau = _threshold(confidence_threshold, observed, 'confidence_threshold')
    eta = _threshold(stability_threshold, observed, 'stability_threshold')
    for name, value in [('activation_threshold', activation_threshold), ('relative_threshold', relative_threshold), ('min_support', min_support), ('min_dynamic_range', min_dynamic_range)]:
        if isinstance(value, bool) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f'{name} must be in (0,1)')
    for name, z in [('weak_logits', weak_logits), ('strong_logits', strong_logits)]:
        _matching(z, observed.shape, observed.device, name)
    if weak_cam.ndim != 4 or weak_cam.shape[:2] != observed.shape or min(weak_cam.shape[-2:]) == 0:
        raise ValueError('Expected BCHW deep CAMs with nonempty spatial dims')
    for name, cam in [('weak_cam', weak_cam), ('strong_cam', strong_cam)]:
        _matching(cam, weak_cam.shape, observed.device, name)
    a = weak_cam.float().sigmoid()
    b = transform_batch(strong_cam.float(), geometry, inverse=True).sigmoid()
    def support(cam):
        lo = cam.amin((-2, -1), keepdim=True)
        hi = cam.amax((-2, -1), keepdim=True)
        return (cam > activation_threshold) & (cam > lo + relative_threshold * (hi - lo))
    ma, mb = support(a), support(b)
    inter = (ma & mb).sum((-2, -1)).float()
    union = (ma | mb).sum((-2, -1)).float()
    stability = inter / union.clamp_min(1)
    def evidence_for(cam, mask):
        return ((mask.float().mean((-2, -1)) >= min_support) &
                ((cam.amax((-2, -1)) - cam.amin((-2, -1))) >= min_dynamic_range))
    evidence = evidence_for(a, ma) & evidence_for(b, mb)
    confidence = torch.minimum(weak_logits.float().sigmoid(), strong_logits.float().sigmoid())
    accepted = (observed == 0) & evidence & (confidence >= tau) & (stability >= eta) & (inter > 0)
    weights = (confidence * stability) * accepted.float()
    return Recovery(accepted, confidence, stability, evidence, weights)


def correction_loss(student_logits, observed, recovery, *, head_weights=HEAD_WEIGHTS):
    """Confidence-weighted positive BCE on accepted unknowns only (FP32).

    Divide by number accepted, not sum of weights, to retain absolute
    attenuation. Four SSHR heads; no correction gradient on other entries.
    Always pass original observed labels to nnPU separately.
    """
    _labels(observed)
    if not isinstance(recovery, Recovery):
        raise TypeError('Expected Recovery from recover_positives')
    a, w = recovery.accepted, recovery.weights.detach().float()
    if a.shape != observed.shape or a.device != observed.device or a.dtype != torch.bool:
        raise ValueError('Invalid accepted mask')
    if (a & (observed != 0)).any():
        raise ValueError('Correction may not supervise observed positives')
    _matching(w, observed.shape, observed.device, 'recovery weights')
    if not (((w >= 0) & (w <= 1)).all() and (w[~a] == 0).all() and (w[a] > 0).all()):
        raise ValueError('Invalid confidence weights')
    if len(student_logits) != 4 or len(head_weights) != 4 or any(not math.isfinite(v) or v < 0 for v in head_weights) or sum(head_weights) <= 0:
        raise ValueError('Expected four heads and nonnegative weights with positive sum')
    denom = a.sum().clamp_min(1).float()
    losses = []
    for z in student_logits:
        _matching(z, observed.shape, observed.device, 'student logits')
        losses.append((F.softplus(-z.float()) * w).sum() / denom)
    return sum(v*l for v,l in zip(head_weights, losses)) / sum(head_weights)
