import itertools
import pytest
import torch
from puc_engine.views import Geometry, make_views, transform_batch
from puc_engine.consistency import cam_consistency, presence_gate, sshr_outputs


def cams():
    return tuple(torch.randn(2,4,n,n) for n in (8,4,4,2))


def test_all_geometries_round_trip():
    g=tuple(Geometry(k,h,v) for k,h,v in itertools.product(range(4),(False,True),(False,True)))
    x=torch.arange(len(g)*25.).reshape(len(g),1,5,5)
    assert torch.equal(transform_batch(transform_batch(x,g),g,inverse=True),x)


def test_mixed_geometry_known_coordinate():
    x=torch.zeros(2,1,5,5); x[:,:,1,0]=1
    g=(Geometry(0,True),Geometry(1))
    y=transform_batch(x,g)
    assert y[0,0,1,4]==1 and y[1,0,4,1]==1


def test_views_reproducible():
    x=torch.randn(3,3,8,8)
    a=make_views(x,quarter_turn=True,generator=torch.Generator().manual_seed(11))
    b=make_views(x,quarter_turn=True,generator=torch.Generator().manual_seed(11))
    assert a.geometry==b.geometry and torch.equal(a.strong,b.strong)
    assert torch.equal(a.weak,x) and a.strong.data_ptr()!=x.data_ptr()


def test_views_no_jitter_exact():
    x=torch.randn(2,3,8,8)
    p=make_views(x,brightness=0,contrast=0,saturation=0,flip_prob=1)
    assert torch.equal(p.strong,x.flip((-1,-2)))
    assert torch.equal(transform_batch(p.strong,p.geometry,inverse=True),x)


def test_views_rgb_range():
    m=torch.tensor([.485,.456,.406])[None,:,None,None]
    s=torch.tensor([.229,.224,.225])[None,:,None,None]
    x=(torch.rand(3,3,8,8)-m)/s
    orig=x.clone(); p=make_views(x,flip_prob=0,generator=torch.Generator().manual_seed(11))
    rgb=p.strong*s+m
    assert rgb.min()>=-1e-6 and rgb.max()<=1+1e-6
    assert torch.equal(x,orig) and not torch.equal(p.strong,x)


def test_bad_geometry():
    with pytest.raises(ValueError): Geometry(4)
    with pytest.raises(ValueError): transform_batch(torch.randn(1,2,4,5),(Geometry(1),))
    with pytest.raises(ValueError): transform_batch(torch.randn(2,2,4,4),(Geometry(),))


def test_gate_observed_only():
    y=torch.tensor([[1,1,0,0]])
    z=torch.tensor([[2.,-2.,10.,-10.]],requires_grad=True)
    g=presence_gate(y,z)
    assert g.tolist()==[[True,False,False,False]] and not g.requires_grad
    assert presence_gate(y,z,unknown_threshold=.9).tolist()==[[True,False,True,False]]


def test_gate_all_zero_and_invalid():
    assert not presence_gate(torch.zeros(2,4),torch.ones(2,4)).any()
    with pytest.raises(ValueError): presence_gate(torch.full((2,4),.5),torch.ones(2,4))
    with pytest.raises(ValueError): presence_gate(torch.zeros(2,4),torch.ones(2,4),observed_threshold=1.1)


def test_alignment_loss_zero():
    t=cams(); g=(Geometry(1,True),Geometry(3,False,True))
    s=tuple(transform_batch(a,g).requires_grad_() for a in t)
    loss,stats=cam_consistency(s,t,g,torch.ones(2,4,dtype=torch.bool),return_stats=True)
    assert loss.item()==0 and stats['eligible_count']==8
    loss.backward(); assert all(a.grad is not None for a in s)
    assert cam_consistency(s,t,(Geometry(),Geometry()),torch.ones(2,4,dtype=torch.bool))>0


def test_grad_student_only():
    s=tuple(a.requires_grad_() for a in cams()); t=tuple(a.requires_grad_() for a in cams())
    loss=cam_consistency(s,t,(Geometry(),Geometry()),torch.ones(2,4,dtype=torch.bool))
    loss.backward(); assert all(a.grad.abs().sum()>0 for a in s) and all(a.grad is None for a in t)


def test_mask_and_denominator():
    s=tuple(torch.zeros(2,4,n,n,requires_grad=True) for n in (8,4,4,2))
    t=tuple(torch.ones_like(a) for a in s)
    mask=torch.zeros(2,4,dtype=torch.bool); mask[1,2]=True
    loss=cam_consistency(s,t,(Geometry(),Geometry()),mask)
    assert torch.allclose(loss,(torch.sigmoid(torch.tensor(1.))-.5).square())
    loss.backward()
    for a in s:
        assert a.grad[1,2].abs().sum()>0 and not a.grad[~mask].any()


def test_empty_gate_graph_zero():
    s=tuple(a.requires_grad_() for a in cams()); t=cams()
    loss=cam_consistency(s,t,(Geometry(),Geometry()),torch.zeros(2,4,dtype=torch.bool))
    assert loss.item()==0 and loss.requires_grad
    loss.backward(); assert all(a.grad is not None and not a.grad.any() for a in s)


def test_fp32_under_bf16():
    s=tuple(a.bfloat16().requires_grad_() for a in cams()); t=tuple(a.bfloat16() for a in cams())
    with torch.autocast('cpu',dtype=torch.bfloat16):
        loss=cam_consistency(s,t,(Geometry(),Geometry()),torch.ones(2,4,dtype=torch.bool))
    assert loss.dtype==torch.float32 and torch.isfinite(loss)
    loss.backward(); assert all(torch.isfinite(a.grad).all() for a in s)


def test_head_weights_and_interface():
    t=cams(); s=tuple(torch.zeros_like(a) for a in t)
    logits=tuple(a.mean((-1,-2)) for a in t)
    z,a=sshr_outputs((*logits,logits[-1].sigmoid(),*t,t[0]))
    assert a==t and z==logits
    loss,stats=cam_consistency(s,t,(Geometry(),Geometry()),torch.ones(2,4,dtype=torch.bool),head_weights=(0,0,0,2),return_stats=True)
    assert torch.allclose(loss,stats['head_mse'][-1])
    with pytest.raises(ValueError): sshr_outputs((*logits,*t))
    with pytest.raises(ValueError): cam_consistency(s,t,(Geometry(),Geometry()),torch.ones(2,4,dtype=torch.bool),head_weights=(0,0,0,0))
