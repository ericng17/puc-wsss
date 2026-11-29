"""Lazy warm-up + EMA controller for an unwrapped Student model.

Epoch index is zero-based; checkpoints are restored at epoch boundaries.
The caller owns the Student, optimizer, scaler, RNG and their checkpoints.
"""
from copy import deepcopy
import math
from collections.abc import Mapping

import torch
from torch import nn


class WarmupEMA:
    """Keep a frozen evaluation-only Teacher after a PU-only warm-up.

    Call begin_epoch before training each epoch. Call after_optimizer_step
    only after attempting an optimizer step, with an explicit success flag.
    """

    VERSION = 1

    def __init__(self, warmup_epochs: int = 15, decay: float = 0.99):
        if type(warmup_epochs) is not int or warmup_epochs < 0:
            raise ValueError('warmup_epochs must be a nonnegative integer')
        if isinstance(decay, bool) or not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError('decay must be finite and in [0, 1)')
        self.warmup_epochs = warmup_epochs
        self.decay = float(decay)
        self.last_epoch = -1
        self.num_updates = 0
        self._teacher = None

    @property
    def active(self):
        return self._teacher is not None

    @property
    def teacher(self):
        """Read-only access to the model reference; do not train it externally."""
        if not self.active:
            raise RuntimeError('Teacher is not initialized during warm-up')
        return self._teacher

    @staticmethod
    def _clone_student(student):
        if not isinstance(student, nn.Module):
            raise TypeError('student must be an nn.Module')
        if isinstance(student, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            raise ValueError('Pass the unwrapped Student; distributed training is not supported here')
        teacher = deepcopy(student)
        # SSHR overrides train() and returns None, so do not chain eval().
        teacher.eval()
        teacher.requires_grad_(False)
        for p in teacher.parameters():
            p.grad = None
        return teacher

    def begin_epoch(self, epoch_index: int, student: nn.Module):
        """Advance by exactly one epoch; copy Student once at activation."""
        if type(epoch_index) is not int or epoch_index != self.last_epoch + 1:
            raise ValueError('Expected the next zero-based epoch index; restore state to resume')
        if epoch_index >= self.warmup_epochs and not self.active:
            self._teacher = self._clone_student(student)
        self.last_epoch = epoch_index
        return self.active

    @staticmethod
    def _matched_tensors(target, source, kind):
        t, s = dict(target), dict(source)
        if t.keys() != s.keys():
            raise ValueError(f'Student/Teacher {kind} names differ')
        for name, a in t.items():
            b = s[name]
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                raise ValueError(f'Student/Teacher {kind} mismatch: {name}')
            if a.numel() and a.data_ptr() == b.data_ptr():
                raise ValueError(f'Student/Teacher {kind} alias: {name}')
        return [(a, s[name]) for name, a in t.items()]

    @torch.no_grad()
    def after_optimizer_step(self, student: nn.Module, *, step_succeeded: bool):
        """EMA only after a successful Student optimizer step (not per forward)."""
        if self.last_epoch < 0:
            raise RuntimeError('Call begin_epoch first')
        if type(step_succeeded) is not bool:
            raise TypeError('step_succeeded must be an explicit bool')
        if not self.active or not step_succeeded:
            return False
        if student is self.teacher:
            raise ValueError('Student and Teacher must be different models')
        params = self._matched_tensors(self.teacher.named_parameters(), student.named_parameters(), 'parameter')
        buffers = self._matched_tensors(self.teacher.named_buffers(), student.named_buffers(), 'buffer')
        for target, source in params:
            if target.is_floating_point() or target.is_complex():
                target.lerp_(source.detach(), 1.0 - self.decay)
            else:
                target.copy_(source)
        # Explicit policy: copy all buffers, including integer BN counters.
        # EMA averages parameters, not running statistics or integer counters.
        for target, source in buffers:
            target.copy_(source)
        self.num_updates += 1
        return True

    @torch.no_grad()
    def predict(self, *args, **kwargs):
        """Run the Teacher in eval mode; targets can be used by Student losses."""
        teacher = self.teacher
        teacher.eval()
        return teacher(*args, **kwargs)

    def state_dict(self):
        """Save alongside the Student/optimizer/scaler/RNG at an epoch boundary.

        As with nn.Module.state_dict(), tensors are references; serialize promptly
        (or deepcopy for an in-memory immutable snapshot).
        """
        return dict(version=self.VERSION, warmup_epochs=self.warmup_epochs,
                    decay=self.decay, last_epoch=self.last_epoch,
                    num_updates=self.num_updates,
                    teacher=self.teacher.state_dict() if self.active else None)

    def load_state_dict(self, state, student: nn.Module, *, next_epoch: int):
        """Restore strictly from this controller's epoch-boundary checkpoint.

        Load Student first. The caller must verify the training contract and
        restore optimizer, scaler, RNG, and sampler independently.
        """
        if not isinstance(state, Mapping) or set(state) != {
            'version', 'warmup_epochs', 'decay', 'last_epoch', 'num_updates', 'teacher'
        }:
            raise ValueError('Invalid EMA checkpoint schema')
        if (state['version'], state['warmup_epochs'], state['decay']) != (
                self.VERSION, self.warmup_epochs, self.decay
        ):
            raise ValueError('EMA checkpoint configuration mismatch')
        last, updates = state['last_epoch'], state['num_updates']
        if (type(last) is not int or last < -1 or type(updates) is not int or updates < 0
                or type(next_epoch) is not int or next_epoch != last + 1):
            raise ValueError('EMA checkpoint epoch/update metadata mismatch')
        active = last >= self.warmup_epochs
        if active != (state['teacher'] is not None) or (not active and updates):
            raise ValueError('EMA checkpoint phase mismatch')
        teacher = None
        if active:
            if not isinstance(state['teacher'], Mapping):
                raise ValueError('Invalid Teacher weights')
            teacher = self._clone_student(student)
            template = teacher.state_dict()
            saved = state['teacher']
            if template.keys() != saved.keys():
                raise ValueError('Teacher checkpoint keys mismatch')
            for name, target in template.items():
                source = saved[name]
                if not isinstance(source, torch.Tensor) or target.shape != source.shape or target.dtype != source.dtype:
                    raise ValueError(f'Teacher checkpoint shape/dtype mismatch: {name}')
            teacher.load_state_dict(saved, strict=True)
        self._teacher, self.last_epoch, self.num_updates = teacher, last, updates
