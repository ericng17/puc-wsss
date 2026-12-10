import numpy as np
import pytest
from mire_engine.local_uni import OFFSETS,crop_views,stitch_tokens,scale_proto
from mire_engine.uni_dense import unit,prototype_scores,resize_grid

def test_crop_geometry():
    im=np.zeros((224,224,3),np.uint8); im[:,:,0]=np.arange(224)[:,None]; im[:,:,1]=np.arange(224)[None,:]
    v=crop_views(im)
    assert v.shape==(9,112,112,3)
    for k,(y,x) in enumerate(OFFSETS): assert tuple(v[k,0,0,:2])==(y,x)

def test_stitch_constant_and_alignment():
    rng=np.random.default_rng(4); target=unit(rng.normal(size=(28,28,5)))
    tiles=np.stack([target[y//8:y//8+14,x//8:x//8+14] for y,x in OFFSETS]); assert np.allclose(stitch_tokens(tiles),target,atol=1e-6)

def test_stitch_blend():
    a=np.zeros((9,14,14,2)); a[...,0]=1; a[1,...]=[0,1]
    out=stitch_tokens(a); assert np.allclose(out[0,0],[1,0]); assert out[0,8,0]>0 and out[0,8,1]>0; assert np.allclose(np.linalg.norm(out,axis=-1),1)

def test_fuse_endpoints_and_classwise():
    rng=np.random.default_rng(5); g=unit(rng.normal(size=(14,14,8))); l=unit(rng.normal(size=(28,28,8))); b=unit(rng.normal(size=(4,4,8)))
    a=scale_proto(g,None,b,(224,224),0); q=scale_proto(g,l,b,(224,224),1); r=scale_proto(g,l,b,(224,224),[0,1,.5,.25]); assert np.array_equal(a,resize_grid(prototype_scores(g,b),(224,224)).transpose(2,0,1)); assert np.array_equal(r[0],a[0]); assert np.array_equal(r[1],q[1]); assert np.allclose(r[2],(a[2]+q[2])*.5)

def test_invalid():
    with pytest.raises(ValueError): crop_views(np.zeros((224,224,3)))
    with pytest.raises(ValueError): stitch_tokens(np.zeros((9,14,14,4)))
    with pytest.raises(ValueError): scale_proto(None,None,None,(224,224),1.5)
