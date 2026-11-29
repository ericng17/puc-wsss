from copy import deepcopy
import pytest
import torch
from torch import nn
from puc_engine.ema_teacher import WarmupEMA


def model():
    return nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2), nn.Dropout(.8))


def test_warmup_15_epochs_then_copy_once():
    s = model(); ema = WarmupEMA()
    for ep in range(15):
        assert not ema.begin_epoch(ep, s)
        assert not ema.after_optimizer_step(s, step_succeeded=True)
    with pytest.raises(RuntimeError): ema.predict(torch.ones(2, 2))
    with torch.no_grad(): s[0].weight.fill_(2)
    assert ema.begin_epoch(15, s)
    assert torch.equal(ema.teacher[0].weight, s[0].weight)
    assert ema.teacher[0].weight.data_ptr() != s[0].weight.data_ptr()
    with torch.no_grad(): s[0].weight.fill_(8)
    t = ema.teacher
    ema.begin_epoch(16, s)
    assert ema.teacher is t and torch.all(t[0].weight == 2)


def test_ema_exact_math_and_skip():
    s = nn.Linear(2, 1, bias=False)
    with torch.no_grad(): s.weight.fill_(2)
    e = WarmupEMA(0, .75); e.begin_epoch(0, s)
    with torch.no_grad(): s.weight.fill_(6)
    assert not e.after_optimizer_step(s, step_succeeded=False)
    assert torch.all(e.teacher.weight == 2)
    assert e.after_optimizer_step(s, step_succeeded=True)
    assert torch.all(e.teacher.weight == 3)
    assert e.num_updates == 1
    e.after_optimizer_step(s, step_succeeded=True)
    assert torch.all(e.teacher.weight == 3.75)


def test_buffers_copy_not_average():
    s = model(); e = WarmupEMA(0); e.begin_epoch(0, s)
    s[1].running_mean.fill_(4); s[1].num_batches_tracked.fill_(12)
    e.after_optimizer_step(s, step_succeeded=True)
    assert torch.equal(e.teacher[1].running_mean, s[1].running_mean)
    assert e.teacher[1].num_batches_tracked.item() == 12


def test_teacher_eval_frozen_no_grad_and_student_unchanged():
    s = model(); s.train(); e = WarmupEMA(0); e.begin_epoch(0, s)
    assert s.training and s[1].training
    assert all(not p.requires_grad and p.grad is None for p in e.teacher.parameters())
    x = torch.randn(4, 2)
    before = e.teacher[1].running_mean.clone()
    e.teacher.train()  # predict must force eval again
    a, b = e.predict(x), e.predict(x)
    assert torch.equal(a, b) and not a.requires_grad
    assert torch.equal(before, e.teacher[1].running_mean)
    # no_grad (not inference_mode) allows the target in a gradient-bearing MSE.
    loss = torch.nn.functional.mse_loss(s(x), a); loss.backward()
    assert s[0].weight.grad is not None
    assert all(p.grad is None for p in e.teacher.parameters())


def test_sshr_style_train_returns_none():
    class SSHRStyle(nn.Linear):
        def train(self, mode=True):
            super().train(mode)
    s = SSHRStyle(2, 2); e = WarmupEMA(0); e.begin_epoch(0, s)
    assert e.predict(torch.ones(1, 2)).shape == (1, 2)
    assert not e.teacher.training and s.training


def test_resume_before_activation():
    s = model(); e = WarmupEMA(2)
    e.begin_epoch(0, s); e.begin_epoch(1, s)
    state = e.state_dict(); assert state['teacher'] is None
    e2 = WarmupEMA(2); e2.load_state_dict(state, s, next_epoch=2)
    assert not e2.active
    assert e2.begin_epoch(2, s)


def test_active_checkpoint_resume_equivalence(tmp_path):
    torch.manual_seed(7)
    s = nn.Linear(2, 1); e = WarmupEMA(0, .8); e.begin_epoch(0, s)
    with torch.no_grad(): s.weight.add_(2)
    e.after_optimizer_step(s, step_succeeded=True)
    p = tmp_path/'ema.pth'; torch.save(dict(student=s.state_dict(), ema=e.state_dict()), p)
    state = torch.load(p, map_location='cpu', weights_only=True)
    s2 = nn.Linear(2, 1); s2.load_state_dict(state['student'])
    e2 = WarmupEMA(0, .8); e2.load_state_dict(state['ema'], s2, next_epoch=1)
    e.begin_epoch(1, s); e2.begin_epoch(1, s2)
    with torch.no_grad(): s.weight.add_(3); s2.weight.add_(3)
    e.after_optimizer_step(s, step_succeeded=True); e2.after_optimizer_step(s2, step_succeeded=True)
    assert e.num_updates == e2.num_updates == 2
    assert torch.equal(e.teacher.weight, e2.teacher.weight)
    assert torch.equal(e.predict(torch.ones(1, 2)), e2.predict(torch.ones(1, 2)))


@pytest.mark.parametrize('warmup,decay', [(-1,.99),(1.2,.99),(0,1.),(0,float('nan'))])
def test_invalid_config(warmup, decay):
    with pytest.raises(ValueError): WarmupEMA(warmup, decay)


def test_resume_config_and_epoch_guards():
    s = model(); e = WarmupEMA(0); e.begin_epoch(0, s)
    with pytest.raises(ValueError): e.begin_epoch(2, s)
    with pytest.raises(ValueError): WarmupEMA(0,.9).load_state_dict(e.state_dict(), s, next_epoch=1)
    with pytest.raises(ValueError): WarmupEMA(0).load_state_dict(e.state_dict(), s, next_epoch=0)
    bad = dict(e.state_dict(), teacher=None)
    with pytest.raises(ValueError): WarmupEMA(0).load_state_dict(bad, s, next_epoch=1)


def test_mismatch_fails_before_updates():
    s = nn.Linear(2, 2); e = WarmupEMA(0); e.begin_epoch(0, s)
    before = deepcopy(e.teacher.state_dict())
    with pytest.raises(ValueError): e.after_optimizer_step(nn.Linear(2, 3), step_succeeded=True)
    assert torch.equal(e.teacher.weight, before['weight']) and e.num_updates == 0
    with pytest.raises(ValueError): e.after_optimizer_step(e.teacher, step_succeeded=True)


def test_bad_checkpoint_dtype_rejected():
    s = nn.Linear(2, 2); e = WarmupEMA(0); e.begin_epoch(0, s)
    state = deepcopy(e.state_dict()); state['teacher']['weight'] = state['teacher']['weight'].double()
    with pytest.raises(ValueError): WarmupEMA(0).load_state_dict(state, s, next_epoch=1)
