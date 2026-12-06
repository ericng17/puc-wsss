import pytest
import torch
from puc_engine.pathology_prior import PathologyConfig,apply_pathology_prior
from puc_engine.label_correction import recover_positives,correction_loss
from puc_engine.views import Geometry,transform_batch


def case(partner='near', observed_partner=0, low_conf=False, flip=False):
    obs=torch.tensor([[observed_partner,0,0,0.]])
    cam=torch.full((1,4,10,10),-4.)
    cam[0,1,1:4,1:4]=4; cam[0,2,6:9,6:9]=4
    if partner=='near': cam[0,0,1:4,4:7]=4; cam[0,3,6:9,3:6]=4
    if partner=='far': cam[0,0,7:10,7:10]=4; cam[0,3,:3,:3]=4
    logit=torch.full((1,4),4.)
    if low_conf: logit[:,[0,3]]=-4
    geometry=(Geometry(hflip=flip),)
    strong=transform_batch(cam,geometry)
    recovery=recover_positives(obs,logit,logit,cam,strong,geometry)
    return obs,recovery,cam,strong,geometry


def test_near_and_far():
    n,na=apply_pathology_prior(*case('near'))
    f,fa=apply_pathology_prior(*case('far'))
    assert na.support[0,1]>0 and na.support[0,2]>0
    assert fa.support[0,1]==0 and fa.support[0,2]==0
    assert n.weights[0,1]>f.weights[0,1] and n.weights[0,2]>f.weights[0,2]
    assert f.weights[0,1]==.25*case('far')[1].weights[0,1]


def test_geometry():
    a,au=apply_pathology_prior(*case(flip=False)); b,bu=apply_pathology_prior(*case(flip=True))
    assert torch.equal(a.weights,b.weights) and torch.equal(au.support,bu.support)


def test_missing_partner_does_not_hard_reject():
    x=case('absent'); obs,r,*_=x; copy=obs.clone(); w=r.weights.clone(); a=r.accepted.clone()
    out,au=apply_pathology_prior(*x)
    assert torch.equal(out.accepted,a) and torch.equal(obs,copy) and torch.equal(r.weights,w)
    assert out.weights[0,1]>0 and out.weights[0,2]>0
    assert out.weights[0,1]<w[0,1] and out.weights[0,2]<w[0,2]


def test_observed_partner_needs_cam_evidence():
    _,a=apply_pathology_prior(*case('absent',observed_partner=1))
    assert not a.partner_reliable[0,0] and a.support[0,1]==0


def test_unobserved_partner_needs_confidence():
    _,a=apply_pathology_prior(*case('near',low_conf=True))
    assert not a.partner_reliable[0,0] and not a.partner_reliable[0,3]


def test_strict_variant():
    out,a=apply_pathology_prior(*case('absent'),config=PathologyConfig(strict_nec=True))
    assert a.candidates[0,1] and not out.accepted[0,1] and out.weights[0,1]==0
    assert out.accepted[0,2]


def test_identity_floors_and_unchanged_other_classes():
    x=case('near'); out,a=apply_pathology_prior(*x,config=PathologyConfig(nec_floor=1,lym_floor=1))
    assert torch.equal(out.weights,x[1].weights)
    out,_=apply_pathology_prior(*x)
    assert torch.equal(out.weights[:,[0,3]],x[1].weights[:,[0,3]])


def test_gradients_only_student():
    x=case('far'); x[2].requires_grad_(); x[3].requires_grad_()
    r,_=apply_pathology_prior(*x)
    z=[torch.zeros(1,4,requires_grad=True) for _ in range(4)]
    correction_loss(z,x[0],r).backward()
    assert x[2].grad is None and x[3].grad is None
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in z)


@pytest.mark.parametrize('kw',[{'radius':-1},{'nec_floor':0},{'lym_floor':1.1},{'strict_nec':1}])
def test_invalid_config(kw):
    with pytest.raises(ValueError): PathologyConfig(**kw)


def test_wrong_classes_and_nonfinite():
    with pytest.raises(ValueError): apply_pathology_prior(*case(),class_names=('TE','TAS','LYM','NEC'))
    x=case(); x[2][0,0,0,0]=float('nan')
    with pytest.raises(ValueError): apply_pathology_prior(*x)
