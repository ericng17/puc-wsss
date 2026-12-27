import numpy as np
import pytest
from mire_engine.discriminative_uni import balanced_weights,fit_discriminative
from mire_engine.uni_dense import fit_bank,unit,prototype_scores


def fixture():
    rng=np.random.default_rng(17); y=np.repeat(np.arange(4),24); g=np.array([f'p{i//2}' for i in range(len(y))]); f=unit(np.eye(4,8)[y]+.15*rng.normal(size=(len(y),8))); return f,y,g,fit_bank(f,y)


def test_balanced_class_patch_mass():
    y=np.array([0,0,0,1]); g=np.array(['a','a','b','c']); w=balanced_weights(y,g)
    assert np.allclose(w,[.125,.125,.25,.5])


def test_discriminative_shape_and_class():
    f,y,g,b=fixture(); d=fit_discriminative(f,y,g,b); s=d.scores(f[:,None,:])[:,0]
    assert s.shape==(len(y),4) and np.isfinite(s).all() and np.allclose(s.sum(1),0)
    assert (s.argmax(1)==y).mean()>.95


def test_pair_update_preserves_unrelated_and_total():
    f,y,g,b=fixture(); d=fit_discriminative(f,y,g,b); t=f[:,None,:]; p=prototype_scores(t,b)
    q=d.pair_update(t,p,((0,3),),.5); assert np.array_equal(q[...,1:3],p[...,1:3]); assert np.allclose(q.sum(-1),p.sum(-1),atol=1e-7)
    assert np.array_equal(d.pair_update(t,p,((0,3),),0),p)


def test_pair_updates_order_independent():
    f,y,g,b=fixture(); d=fit_discriminative(f,y,g,b); t=f[:,None,:]; p=prototype_scores(t,b)
    assert np.allclose(d.pair_update(t,p,((0,3),(1,3)),.5),d.pair_update(t,p,((1,3),(0,3)),.5))


def test_invalid_regularization():
    f,y,g,b=fixture()
    with pytest.raises(ValueError): fit_discriminative(f,y,g,b,reg=0)
