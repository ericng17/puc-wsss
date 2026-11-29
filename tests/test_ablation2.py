from copy import deepcopy
import pytest
import torch
from torch import nn
from puc_engine.ablation2 import Ablation2Config, AuxiliaryWeighting, ablation2_batch, AuxiliaryMeter
from puc_engine.ema_teacher import WarmupEMA
from puc_engine.objective import ClasswiseNNPU, classification_loss
from puc_engine.consistency import sshr_outputs
from puc_engine.prepare_sshr_v2 import generate

W=(.1,.15,.25,.5)

class ToySSHR(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Conv2d(3,4,1)
        with torch.no_grad():
            self.head.weight.fill_(1.)
            self.head.bias.fill_(3.)
        self.calls=0
    def forward(self,x):
        self.calls+=1
        a=self.head(x); z=a.mean((-2,-1))
        return (z,z,z,z,z.sigmoid(),a,a,a,a,x)


def setup(**kwargs):
    cfg=Ablation2Config(**kwargs)
    net=ToySSHR(); ema=WarmupEMA(cfg.warmup_epochs,cfg.decay)
    w=AuxiliaryWeighting(cfg)
    x=torch.full((2,3,8,8),-1.)
    x[:,:,1:6,1:6]=2.
    y=torch.tensor([[1.,0,1,0],[0,1,0,0]])
    pu=ClasswiseNNPU([.5]*4,[.25]*4)
    return net,ema,w,x,y,pu


@pytest.mark.parametrize('kwargs',[{'warmup_epochs':-1},{'decay':1.},{'lambda_cons':-1},{'weighting':'bad'},{'confidence_threshold':float('nan')}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError): Ablation2Config(**kwargs)


def test_warmup_identical_pu_and_rng():
    net,ema,w,x,y,pu=setup()
    ema.begin_epoch(0,net)
    expected=classification_loss(sshr_outputs(net(x))[0],y,W,pu)
    before=torch.get_rng_state().clone()
    r=ablation2_batch(net,x,y,pu,W,ema,w)
    assert torch.equal(before,torch.get_rng_state())
    assert torch.equal(r.total,expected) and r.recovery is None and not ema.active
    r.total.backward(); assert all(p.grad is None for p in w.parameters())
    assert net.calls==2


def test_active_recovery_and_immutable_labels():
    net,ema,w,x,y,pu=setup(warmup_epochs=0,brightness=0.,contrast=0.,saturation=0.,flip_prob=1.,confidence_threshold=.5)
    original=y.clone();ema.begin_epoch(0,net)
    r=ablation2_batch(net,x,y,pu,W,ema,w)
    assert torch.equal(original,y) and r.recovery.accepted.sum()==5
    assert not (r.recovery.accepted & (y==1)).any()
    assert r.eligible.sum()==3 and ema.teacher.calls==2 and net.calls==1
    assert r.corr>0 and r.cons<1e-10
    r.total.backward()
    assert all(p.grad is None for p in ema.teacher.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert all(p.grad is not None for p in w.parameters())
    meter=AuxiliaryMeter(('TE','TAS','LYM','NEC'));meter.update(r,y,['a','b'])
    s=meter.summary(ema,w)
    assert sum(s['accepted'])==5 and len(meter.records)==5 and sum(s['unknown'])==5
    assert {a['image_id'] for a in meter.records}=={'a','b'}


def test_empty_gates_no_aux_grad():
    net,ema,w,x,y,pu=setup(warmup_epochs=0,observed_threshold=1.,confidence_threshold=1.)
    ema.begin_epoch(0,net)
    r=ablation2_batch(net,x,y,pu,W,ema,w)
    assert r.recovery.accepted.sum()==0 and r.eligible.sum()==0
    assert torch.equal(r.total,r.pu)
    r.total.backward(); assert all(p.grad is None for p in w.parameters())


def test_fixed_weighting_exact():
    w=AuxiliaryWeighting(Ablation2Config(weighting='fixed',lambda_cons=2.,lambda_corr=3.))
    pu,cons,corr=map(torch.tensor,[1.,.2,.3])
    assert torch.allclose(w(pu,cons,corr,cons_active=True,corr_active=True),torch.tensor(2.3))
    assert len(list(w.parameters()))==0


def test_uncertainty_gate_and_bound():
    w=AuxiliaryWeighting(Ablation2Config())
    with torch.no_grad(): w.raw_cons.fill_(-100); w.raw_corr.fill_(100)
    assert torch.allclose(w.coefficient('cons'),torch.exp(torch.tensor(2.)))
    pu,cons,corr=[torch.tensor(1.,requires_grad=True) for _ in range(3)]
    loss=w(pu,cons,corr,cons_active=True,corr_active=False);loss.backward()
    assert pu.grad==1 and cons.grad>0 and corr.grad is None and w.raw_corr.grad is None


def test_no_momentum_for_empty_gate():
    w=AuxiliaryWeighting(Ablation2Config());opt=torch.optim.SGD(w.parameters(),lr=.1,momentum=.9)
    a=torch.tensor(.2,requires_grad=True)
    w(a,a,a,cons_active=True,corr_active=True).backward();opt.step();before=w.raw_corr.detach().clone()
    opt.zero_grad(set_to_none=True);w(a,a,a,cons_active=True,corr_active=False).backward();opt.step()
    assert torch.equal(before,w.raw_corr)


def test_disabled_correction_skips_second_teacher():
    net,ema,w,x,y,pu=setup(warmup_epochs=0,lambda_corr=0.)
    ema.begin_epoch(0,net);r=ablation2_batch(net,x,y,pu,W,ema,w)
    assert ema.teacher.calls==1 and r.recovery is None


def test_resume_active_matches_uninterrupted():
    torch.manual_seed(3)
    net,ema,w,x,y,pu=setup(warmup_epochs=1,confidence_threshold=.5)
    opt=torch.optim.SGD([*net.parameters(),*w.parameters()],lr=.02,momentum=.9)
    def epoch(n,e,ww,o,i):
        e.begin_epoch(i,n);o.zero_grad(set_to_none=True)
        r=ablation2_batch(n,x,y,pu,W,e,ww);r.total.backward();o.step();e.after_optimizer_step(n,step_succeeded=True)
        return r.total.detach()
    epoch(net,ema,w,opt,0);epoch(net,ema,w,opt,1)
    state=deepcopy((net.state_dict(),ema.state_dict(),w.state_dict(),opt.state_dict(),torch.get_rng_state()))
    expected=epoch(net,ema,w,opt,2)
    n,e,ww,_,_,_=setup(warmup_epochs=1,confidence_threshold=.5)
    o=torch.optim.SGD([*n.parameters(),*ww.parameters()],lr=.02,momentum=.9)
    n.load_state_dict(state[0]);e.load_state_dict(state[1],n,next_epoch=2);ww.load_state_dict(state[2]);o.load_state_dict(state[3]);torch.set_rng_state(state[4])
    actual=epoch(n,e,ww,o,2)
    assert torch.equal(actual,expected) and e.num_updates==ema.num_updates==2
    assert all(torch.equal(a,b) for a,b in zip(n.state_dict().values(),net.state_dict().values()))
    assert all(torch.equal(a,b) for a,b in zip(e.teacher.state_dict().values(),ema.teacher.state_dict().values()))
    assert all(torch.equal(a,b) for a,b in zip(ww.state_dict().values(),w.state_dict().values()))


def test_generator_rejects_unknown_snapshot():
    with pytest.raises(ValueError,match='snapshot differs'): generate('print(1)')


def test_per_class_threshold_contract():
    import json
    net,ema,w,x,y,pu=setup(warmup_epochs=0,confidence_threshold=(1.,.5,1.,.5),stability_threshold=[.5]*4)
    ema.begin_epoch(0,net)
    r=ablation2_batch(net,x,y,pu,W,ema,w)
    assert not r.recovery.accepted[:,[0,2]].any()
    assert r.recovery.accepted[:,[1,3]].sum()==3
    assert json.loads(json.dumps(w.config.contract()))==w.config.contract()
