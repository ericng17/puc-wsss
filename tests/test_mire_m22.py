import numpy as np
import pytest
from mire_engine.uni_dense import select_training,resize_grid,pool_cam,anchors,fit_bank,prototype_scores,fuse,unit

def test_selection_opaque_balanced():
    ids=['misleading-[0 0 0 0].png','b','c','d','e']; y=np.eye(4,dtype=int).tolist()+[[0,0,0,0]]
    assert select_training(ids,y,1)=={k:(i,) for i,k in enumerate(ids[:4])}
    assert select_training(ids,y,1)==select_training(ids[::-1],y[::-1],1)

def test_select_only_observed():
    ids=list('abcdef'); y=np.ones((6,4),int); y[2,2]=0
    s=select_training(ids,y,2); assert all(y[ids.index(k),c]==1 for k,v in s.items() for c in v)
    assert all(sum(c in v for v in s.values())==2 for c in range(4))

def test_resize_identity_constant():
    x=np.arange(12,dtype=np.float32).reshape(2,2,3); assert np.array_equal(resize_grid(x,(2,2)),x)
    assert np.allclose(resize_grid(np.ones((14,14,3)),(16,16)),1)

def test_resize_center():
    x=np.arange(4).reshape(2,2,1); assert resize_grid(x,(1,1)).item()==1.5
    y=resize_grid(x,(4,4)); assert y[0,0,0]==0 and y[-1,-1,0]==3

def test_pool_cam_alignment():
    x=np.zeros((4,224,224)); x[2,16:32,32:48]=1; r=pool_cam(x,(14,14)); assert r[1,2,2]==1 and r.sum()==1

def test_anchor_gate_and_observed():
    x=np.zeros((4,4,4)); x[1,:2,:2]=.9; f=np.ones((2,2,3)); y=[0,1,0,0]
    a=anchors(x,f,y,[1]); assert a[1][0].tolist()==[0]; assert np.allclose(np.linalg.norm(a[1][1],axis=-1),1)
    with pytest.raises(ValueError): anchors(x,f,y,[0])

def test_anchor_reject_tie():
    assert len(anchors(np.ones((4,4,4)),np.ones((2,2,3)),[1,0,0,0],[0])[0][0])==0

def test_fit_and_score():
    x=np.repeat(np.eye(4),20,axis=0); labels=np.repeat(np.arange(4),20); b=fit_bank(x,labels,clusters=2); assert b.shape==(4,2,4)
    t=np.eye(4).reshape(2,2,4); s=prototype_scores(t,b); assert np.array_equal(s.argmax(-1),np.arange(4).reshape(2,2)); assert np.allclose(s.mean(-1),0)

def test_insufficient_anchors():
    with pytest.raises(ValueError): fit_bank(np.eye(4),np.arange(4))

def test_fusion_zero_and_shape():
    c=np.zeros((4,8,8)); b=np.eye(4)[:,None,:]; t=np.eye(4).reshape(2,2,4); assert np.array_equal(fuse(c,t,b,0),c)
    a=fuse(c,t,b,1); assert a.shape==c.shape and a[:,0,0].argmax()==0 and a[:,-1,-1].argmax()==3

def test_invalid_unit_and_alignment():
    with pytest.raises(ValueError): unit(np.zeros((2,2)))
    with pytest.raises(ValueError): pool_cam(np.ones((4,5,5)),(2,2))

def test_no_label_cost_keeps_observed_constraints():
    from tools.mire_m22_development import no_label_cost
    from mire_engine.solver import Problem, solve
    p=Problem(np.array([[0.,4.,4.,4.],[4.,0.,4.,4.]]),[1,0,0,0],.3)
    alt=no_label_cost(p)
    assert np.array_equal(alt.observed,p.observed)
    assert np.allclose(alt.costs,0)
    assert alt.missing_rate.tolist()==[.3,1.,1.,1.]
    res=solve(alt)
    assert res.optimal and res.labels.tolist()==[0,1]
