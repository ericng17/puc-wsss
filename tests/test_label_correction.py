import pytest
import torch
from torch.nn.functional import softplus
from puc_engine.views import Geometry, transform_batch
from puc_engine.label_correction import Recovery, recover_positives, correction_loss
from losses import ClasswiseNNPU


def fixture():
    obs = torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.]])
    logits = torch.full_like(obs, 3.)
    weak = torch.full((2,4,4,4), -4.)
    weak[:,:,0:2,0:2] = 4.
    geom = (Geometry(hflip=True),Geometry(k=1,vflip=True))
    strong = transform_batch(weak,geom)
    return obs,logits,logits.clone(),weak,strong,geom


def test_accept_unknowns_only():
    obs,*args=fixture(); r=recover_positives(obs,*args)
    assert torch.equal(r.accepted,obs==0)
    assert (r.weights[obs==1]==0).all()
    assert (r.stability==1).all()


def test_weak_and_strong_confidence_required():
    obs,wl,sl,a,b,g=fixture(); wl[0,1]=-3; sl[0,2]=-3
    r=recover_positives(obs,wl,sl,a,b,g)
    assert not r.accepted[0,1] and not r.accepted[0,2] and r.accepted[0,3]


def test_per_class_thresholds():
    r=recover_positives(*fixture(),confidence_threshold=[.8,.99,.8,.8])
    assert not r.accepted[:,1].any() and r.accepted[:,2].all()


def test_disjoint_maps_reject():
    obs,wl,sl,a,b,g=fixture(); b=transform_batch(a.flip(-1).flip(-2),g)
    r=recover_positives(obs,wl,sl,a,b,g)
    assert not r.accepted.any() and (r.stability==0).all()


def test_wrong_geometry_rejects():
    obs,wl,sl,a,b,g=fixture(); r=recover_positives(obs,wl,sl,a,b,(Geometry(),Geometry()))
    assert not r.accepted[0].any()


@pytest.mark.parametrize('value',[-10.,0.,10.])
def test_flat_maps_reject(value):
    obs,wl,sl,a,b,g=fixture(); a.fill_(value); b.fill_(value)
    r=recover_positives(obs,wl,sl,a,b,g)
    assert not r.evidence.any() and not r.accepted.any()


def test_tiny_support_rejects():
    obs,wl,sl,a,b,g=fixture(); a.fill_(-4); a[:,:,0,0]=4
    r=recover_positives(obs,wl,sl,a,transform_batch(a,g),g,min_support=.1)
    assert not r.accepted.any()


def test_partial_overlap_and_weight():
    obs,wl,sl,a,b,g=fixture(); c=a.clone(); c[:,:,1,:2]=-4
    r=recover_positives(obs,wl,sl,a,transform_batch(c,g),g,stability_threshold=.5)
    assert (r.stability==.5).all() and torch.equal(r.accepted,obs==0)
    torch.testing.assert_close(r.weights[obs==0],(wl.sigmoid()*.5)[obs==0])


def test_teacher_detached_and_original_labels_unchanged():
    obs,wl,sl,a,b,g=fixture(); original=obs.clone()
    for t in (wl,sl,a,b): t.requires_grad_()
    r=recover_positives(obs,wl,sl,a,b,g)
    assert all(not t.requires_grad for t in (r.confidence,r.stability,r.weights))
    heads=[torch.zeros_like(obs,requires_grad=True) for _ in range(4)]
    correction_loss(heads,obs,r).backward()
    assert all(t.grad is None for t in (wl,sl,a,b)) and torch.equal(obs,original)
    for z in heads:
        assert (z.grad[obs==1]==0).all() and (z.grad[obs==0]<0).all()


def test_loss_exact_formula():
    obs,*args=fixture(); r=recover_positives(obs,*args)
    heads=[torch.full_like(obs,float(i)) for i in range(4)]
    expected=sum(w*softplus(torch.tensor(-float(i))) for i,w in enumerate((.1,.15,.25,.5)))*r.weights[r.accepted].mean()
    torch.testing.assert_close(correction_loss(heads,obs,r),expected)


def test_no_accept_differentiable_zero():
    obs,*args=fixture(); r=recover_positives(obs,*args,confidence_threshold=1.)
    heads=[torch.randn_like(obs,requires_grad=True) for _ in range(4)]
    loss=correction_loss(heads,obs,r); loss.backward()
    assert loss.item()==0 and all((z.grad==0).all() for z in heads)


def test_bf16_finite_fp32():
    obs,wl,sl,a,b,g=fixture(); r=recover_positives(obs,wl.bfloat16(),sl.bfloat16(),a.bfloat16(),b.bfloat16(),g)
    heads=[torch.full_like(obs,-1000,dtype=torch.bfloat16,requires_grad=True) for _ in range(4)]
    loss=correction_loss(heads,obs,r); loss.backward()
    assert loss.dtype==torch.float32 and torch.isfinite(loss) and all(torch.isfinite(z.grad).all() for z in heads)


def test_invalid_inputs():
    obs,wl,sl,a,b,g=fixture()
    with pytest.raises(ValueError): recover_positives(obs,wl,sl,a,b,g,confidence_threshold=[.8,.8])
    with pytest.raises(ValueError): recover_positives(obs,wl,sl,a,b,g,stability_threshold=1.1)
    with pytest.raises(ValueError): recover_positives(obs,wl,sl,a,b[:,:,:2,:],g)
    wl[0,0]=float('nan')
    with pytest.raises(ValueError): recover_positives(obs,wl,sl,a,b,g)


def test_reject_forged_mask():
    obs,*args=fixture(); r=recover_positives(obs,*args)
    bad=Recovery(torch.ones_like(r.accepted),r.confidence,r.stability,r.evidence,r.weights)
    with pytest.raises(ValueError): correction_loss([obs]*4,obs,bad)


def test_pu_unchanged_and_stats():
    obs,*args=fixture(); r=recover_positives(obs,*args)
    prior=ClasswiseNNPU([.6]*4,[.25]*4); z=torch.randn_like(obs)
    before=prior(z,obs).clone(); correction_loss([z]*4,obs,r)
    torch.testing.assert_close(prior(z,obs),before)
    assert r.stats()['accepted_per_class'].tolist()==[1,1,2,2]


def test_dense_positive_maps_different_peaks_reject():
    obs,wl,sl,a,b,g=fixture(); a.fill_(1.); a[:,:,:2,:2]=5.
    b=transform_batch(a.flip(-1).flip(-2),g)
    r=recover_positives(obs,wl,sl,a,b,g)
    assert r.evidence.all() and not r.accepted.any() and (r.stability==0).all()
