import numpy as np
import pytest
from mire_engine.solver import Problem,solve,brute_force,region_margin,class_gap,grid_edges
from mire_engine.fast_certificates import subset_bounds,certify
from mire_engine.multiscale import context_tokens,context_proto,multi_edges
from mire_engine.refinement import regionize

@pytest.mark.parametrize('seed',range(8))
def test_lower_bounds(seed):
    r=np.random.default_rng(seed); n=4;c=3; p=Problem(r.normal(size=(n,c)),[1,0,0],[.3,.3,0 if seed%2 else .5],tuple(grid_edges(2,2)),r.random(4),.8); b=brute_force(p); bd=subset_bounds(p,b)
    for i,k in enumerate(b.labels):
        alt=brute_force(p,forbid=(i,int(k))); assert bd.region[i]<=alt.upper+1e-8
    for k in range(c):
        alt=brute_force(p,presence=(k,0)); assert bd.absent[k]<=alt.upper+1e-8
    rg,cls,_,_=certify(p,b,delta=.002,tau=.05,fallback='milp')
    for i,g in enumerate(rg): assert g.certified(.002)==region_margin(p,b,i).certified(.002)
    for k,g in cls.items(): assert g.certified(.05)==class_gap(p,k).certified(.05)

def test_forced_is_not_certified():
    p=Problem([[0,1]],[1,0],.3); b=solve(p); rg,_,_,_=certify(p,b); assert rg[0].status=='constraint_forced' and not rg[0].certified()

def test_suboptimal_incumbent_safe():
    from mire_engine.solver import Result
    p=Problem([[0,1],[0,1]],[0,0],.3); a=np.array([1,1]); b=Result('limit',a,p.energy(a)); rg,_,_,_=certify(p,b); assert not any(g.certified() for g in rg)

def test_context_graph():
    rng=np.random.default_rng(1); t=rng.normal(size=(14,14,6)); bank=rng.normal(size=(4,4,6)); cam=rng.random((4,32,32)); reg=regionize(cam,rng.normal(size=(16,16,5)),np.zeros((32,32,3),np.uint8),'grid8'); a=context_tokens(t,3); assert a.shape==t.shape and np.allclose(np.linalg.norm(a,axis=-1),1); assert context_proto(t,bank,(32,32),.3).shape==cam.shape
    e,w=multi_edges(reg,t,long_fraction=.25); assert len(e)==len(set(e))>len(reg.edges) and np.isclose(w.sum(),1) and (w>=0).all()
    e,w=multi_edges(reg,t,mix=0); assert e==reg.edges and np.allclose(w,reg.weights)

def test_merge_duplicate_rejected():
    from tools.mire_m3_merge import merge
    a=dict(ids=['x'],mode='cert',partition='development',thresholds={},configs={},methods={},n=1)
    with pytest.raises(ValueError): merge([a,a])

def test_merge_uses_confusion_not_mean_iou():
    from tools.mire_m3_merge import merge
    def shard(k,h):
        return dict(ids=[k],mode='cert',partition='development',thresholds={},configs={},n=1,elapsed_s=1,decision_mismatch={},methods={'exact':dict(confusion=h,per_patch_s=[1.],status={},tp=1,fp=0,fn=0)})
    a=np.zeros((4,5),int); a[0,0]=10; b=np.zeros((4,5),int); b[0,4]=30
    m=merge([shard('a',a.tolist()),shard('b',b.tolist())])['methods']['exact']; assert m['miou']==.25 and m['kept_miou']==1 and m['coverage']==.25
