"""Stateless, resume-safe validation early-stop policy (no training side effects)."""
from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping

@dataclass(frozen=True)
class StopDecision:
    stop: bool
    epoch: int
    patience: int
    stale_epochs: int
    best_epoch: int
    best_miou: float
    phase_best_epoch: int
    phase_best_miou: float
    reference_miou: float
    last_improvement_epoch: int


def decide_early_stop(history: Iterable[Mapping], *, phase_start: int,
                      planned_epochs: int, min_delta: float = 0.0) -> StopDecision:
    """Use full validation history (including preceding phase, if any).

    Epoch indices are 1-based. mIoU is a fraction, not a percentage.
    Patience is the smallest integer strictly exceeding 25% of phase length.
    A meaningful improvement is strictly greater than the reference + min_delta.
    Phase-local patience starts at the first completed epoch of this phase.
    Track both phase-local and global best checkpoints; ties retain the earlier epoch.
    best_epoch and best_miou always refer to the global best, including warmup.
    Returns the decision at the latest completed epoch, not a latched stop flag.
    The caller must stop only after successful durable checkpoint backup.
    """
    if type(phase_start) is not int or phase_start < 1 or type(planned_epochs) is not int or planned_epochs < 1:
        raise ValueError('positive integer phase_start and planned_epochs required')
    if not isfinite(min_delta) or not 0 <= min_delta <= 1:
        raise ValueError('min_delta must be a finite fraction in [0,1]')
    rows = list(history)
    if not rows:
        raise ValueError('validation history is empty')
    epochs = [row['epoch'] for row in rows]
    if any(type(e) is not int for e in epochs) or epochs != list(range(1, len(rows)+1)):
        raise ValueError('require complete consecutive history beginning at epoch 1')
    scores = [float(row['val_mean_iou']) for row in rows]
    if any(not isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError('mIoU must be a finite fraction in [0,1]')
    end = phase_start + planned_epochs - 1
    if epochs[-1] > end or epochs[-1] < phase_start:
        raise ValueError('latest epoch must belong to the planned phase')
    best_index = max(range(len(scores)), key=scores.__getitem__)
    phase_best_index = max(range(phase_start-1, len(scores)), key=scores.__getitem__)
    reference = scores[phase_start-1]
    last_improved = phase_start
    stale = 0
    for epoch, score in zip(epochs[phase_start:], scores[phase_start:]):
        if score > reference + min_delta:
            reference = score
            last_improved = epoch
            stale = 0
        else:
            stale += 1
    patience = planned_epochs // 4 + 1
    return StopDecision(stale >= patience, epochs[-1], patience, stale,
                        epochs[best_index], scores[best_index],
                        epochs[phase_best_index], scores[phase_best_index], reference, last_improved)
