import json,zipfile
import numpy as np
import pytest
from tools.mire_m4_core import compact,problem,dense,infer,GRID
from tools.mire_m4_io import atomic_npz,atomic_json,open_run,sha,members
from mire_engine.adaptive_uni import weighted_fuse
from mire_engine.uni_dense import prototype_scores,resize_grid
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.solver import solve

def sample():
    r=np.random.default_rng(17)
    d=dict(cam=r.random((4,224,224),dtype=np.float32),features=r.normal(size=(16,16,32)).astype(np.float32),rgb=r.integers(0,256,size=(224,224,3),dtype=np.uint8),prob=np.array([.9,.2,.3,.7],np.float32)); y=np.array([1,0,0,1]); tok=r.normal(size=(14,14,16)).astype(np.float16); bank=r.normal(size=(4,4,16)).astype(np.float32)
    return d,y,tok,bank

def test_compact_exact():
    d,y,tok,bank=sample(); q=compact(d,y,tok,bank); cam=weighted_fuse(d['cam'],resize_grid(prototype_scores(tok,bank),(224,224)).transpose(2,0,1),(2,1,2,2)); reg=regionize(cam,d['features'],d['rgb'],'grid8'); p,_=build_problem(reg,y,d['prob'],beta=32,spatial=.5,probability=.15); p2=problem(q)
    assert np.array_equal(p.unary,p2.unary) and np.array_equal(p.weights,p2.weights)
    for active in [(0,), (1,2), (0,1,2,3)]:
        a=np.resize(np.array(active),64); assert np.array_equal(dense(q,a),refine_pixels(cam,reg,a))
    masks,_=infer(q); agree=masks['agreement']!=255; assert np.array_equal(masks['agreement'][agree],masks['region'][agree]) and np.array_equal(masks['agreement'][agree],masks['dense'][agree])

def test_ties():
    d,y,tok,bank=sample(); d['cam'][:]=0; tok[:]=1; bank[:]=1; q=compact(d,y,tok,bank); a=np.full(64,2); a[1]=1; out=dense(q,a); assert (out[GRID!=0]==1).sum()>0

def test_resume(tmp_path):
    idx,rec=open_run(tmp_path,{'x':1}); p=tmp_path/'patches/a.npz'; atomic_npz(p,a=np.arange(4)); rec['a']={'sha256':sha(p)}; atomic_json(idx,dict(config={'x':1},records=rec)); assert open_run(tmp_path,{'x':1})[1]==rec
    with pytest.raises(AssertionError): open_run(tmp_path,{'x':2})
    p.write_bytes(b'corrupt')
    with pytest.raises(AssertionError): open_run(tmp_path,{'x':1})

def test_train_members(tmp_path):
    p=tmp_path/'archive.zip'
    with zipfile.ZipFile(p,'w') as z:
        z.writestr('dataset/training/a.png',b'a'); z.writestr('dataset/validation/a.png',b'b'); z.writestr('dataset/test/a.png',b'c')
    with zipfile.ZipFile(p) as z:
        assert z.read(members(z,['a.png'])['a.png'])==b'a'
        with pytest.raises(ValueError): members(z,['b.png'])

def test_solve_worker(tmp_path):
    from tools.mire_m4_solve import one
    d,y,tok,bank=sample(); q=compact(d,y,tok,bank); src=tmp_path/'src'; dst=tmp_path/'dst'; (src/'patches').mkdir(parents=True); (dst/'patches').mkdir(parents=True); p=src/'patches/a.npz'; atomic_npz(p,**q)
    k,record=one(('a',src,dst,{'sha256':sha(p),'image_id':'synthetic'},y)); assert k=='a' and record['sha256']==sha(dst/'patches/a.npz')
    assert all(sum(c)==224*224 for c in record['counts'].values())
