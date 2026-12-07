import numpy as np
from mire_engine.refinement import regionize,build_problem,positive_prototype_bonus
from mire_engine.evidence import grid_problem
from mire_engine.solver import solve
from tools.mire_m2_development import metrics


def toy():
    rng=np.random.default_rng(11)
    return rng.random((4,32,32)),rng.normal(size=(16,16,8)),rng.integers(0,255,(32,32,3),dtype=np.uint8)

def test_grid_compatibility():
    cam,f,rgb=toy(); y=[1,0,0,1]; p0,ids,s=grid_problem(cam,f,y,.3,size=8,beta=16); r=regionize(cam,f,rgb); p,_=build_problem(r,y,[.4,.2,.3,.8]); assert np.array_equal(ids,r.ids); assert np.allclose(s,r.scores); assert np.allclose(p.unary,p0.unary); assert {e:w for e,w in zip(p.edges,p.weights)}.keys()=={e:w for e,w in zip(p0.edges,p0.weights)}.keys(); assert all(np.isclose(dict(zip(p.edges,p.weights))[e],w) for e,w in zip(p0.edges,p0.weights))

def test_partitions_and_costs():
    cam,f,rgb=toy()
    for name in ('grid8','grid16','slic64','slic128'):
        r=regionize(cam,f,rgb,name); assert r.areas.sum()==1024 and len(r.areas)==len(r.features); assert len(r.weights)==len(r.edges); assert np.isclose(r.weights.sum(),1) or not len(r.weights); assert np.isclose(r.color_weights.sum(),1) or not len(r.weights)

def test_soft_prob_not_hard_negative():
    cam,f,rgb=toy(); r=regionize(cam,f,rgb); p,s=build_problem(r,[1,0,0,0],[0,0,0,0],probability=.15); assert np.allclose(s[:,0],r.scores[:,0]); assert (s[:,1:]<r.scores[:,1:]).all(); assert p.missing_rate[1]==.3; assert solve(p,presence=(1,1)).feasible

def test_prototype_leave_out():
    scores=np.array([[1,0],[1,0],[0,1.]]); f=np.array([[1.,0],[0,1],[1,0]])
    bonus=positive_prototype_bonus(scores,f,[1,0],[.9,.1]); assert np.allclose(bonus[:,0],[0,0,2**-.5]); assert np.allclose(bonus[:,1],0)

def test_ignore_counts_fn():
    gt=np.array([[0,0,1,1]]); pred=np.array([[0,255,1,0]],np.uint8); d=metrics([(pred,gt,np.array([0,0,0,0]))]); assert np.isclose(d['miou'],5/12); assert np.isclose(d['coverage'],.75); assert np.isclose(d['risk'],1/3); assert d['tp']==2 and d['fp']==0


def test_dense_refinement_preserves_active_set():
    from mire_engine.refinement import refine_pixels
    cam,f,rgb=toy(); reg=regionize(cam,f,rgb); labels=np.zeros(64,int); labels[1]=2
    for bias in (0,.05,.15):
        mask=refine_pixels(cam,reg,labels,region_bias=bias); assert set(np.unique(mask))=={0,2}; assert np.all(mask[reg.ids==1]==2)
