import numpy as np
import pytest
from mire_engine.evidence import grid_partition,grid_problem,pixel_mask
from mire_engine.solver import solve
from tools.mire_diagnostic import simulate
from tools.mire_export_sshr import extract,normalize
import torch

@pytest.mark.parametrize('size',[8,16])
def test_grid(size):
    r=grid_partition((225,227),size); assert r.shape==(225,227); assert len(np.unique(r))==size**2
    cam=np.ones((4,225,227)); f=np.ones((16,16,3)); p,rr,s=grid_problem(cam,f,[1,0,0,0],.3,size=size)
    assert np.array_equal(r,rr) and s.shape==(size**2,4); assert np.allclose(s,1); assert np.isclose(p.weights.sum(),1); assert len(p.edges)==2*size*(size-1)
    assert pixel_mask(np.full(size**2,255),r).max()==255

def test_solver_adapter():
    cam=np.zeros((4,32,32)); cam[0]=1
    p,r,_=grid_problem(cam,np.ones((16,16,3)),[1,0,0,0],.3)
    result=solve(p); assert result.feasible and np.all(result.labels==0)

def test_observations():
    p=[1,0,1,1]; assert np.array_equal(simulate(p,'abc',rate=0),p); assert not simulate(p,'abc',rate=1).any()
    assert np.array_equal(simulate(p,'abc'),simulate(p,'abc')); assert simulate(p,'abc')[1]==0

def test_extract():
    class Fake(torch.nn.Module):
        def __init__(self): super().__init__(); self.hfrm_56=torch.nn.Identity()
        def forward_cam(self,x):
            v=self.hfrm_56(torch.cat([x,x[:,:1]],1)); return v,v,v,v,torch.sigmoid(v.mean((2,3)))
    x=torch.arange(3*32*32,dtype=torch.float32).reshape(1,3,32,32)/1000
    v=extract(Fake(),x,(32,32),None)
    expected=normalize(torch.cat([x,x[:,:1]],1)[0].numpy())
    assert np.allclose(v['cam'],expected,atol=1e-6); assert v['features'].shape==(16,16,4); assert v['prob'].shape==(4,)
    assert np.isfinite(v['raw_deep']).all()

def test_invalid():
    with pytest.raises(ValueError): grid_partition((4,4),8)
    with pytest.raises(ValueError): grid_problem(np.zeros((4,32,32)),np.zeros((8,8,2)),[1,0,0,0],.3)
    with pytest.raises(ValueError): pixel_mask([4],np.zeros((2,2),int))
