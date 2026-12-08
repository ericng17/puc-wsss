import numpy as np
import pytest
from mire_engine.adaptive_uni import anchor_groups,agreement,retain_by_class,weighted_fuse

def test_groups():
    assert anchor_groups([dict(id='a',cls=1,token_indices=[0,1]),dict(id='b',cls=2,token_indices=[0])],[1,1,2]).tolist()==['a','a','b']

def test_group_mismatch():
    with pytest.raises(ValueError): anchor_groups([dict(id='a',cls=1,token_indices=[0])],[0])

def test_exclude_same_patch():
    f=np.array([[1,0],[1,0],[0,1],[.8,.6]])
    assert agreement(f,[0,0,0,1],['a','a','b','c'],k=1)[:2].tolist()==[0.,0.]

def test_no_neighbors():
    with pytest.raises(ValueError): agreement(np.eye(2),[0,1],['a','a'],k=1)

def test_retain_balanced():
    assert retain_by_class([.1,.9,.2,.3],[0,0,1,1],.5).tolist()==[False,True,False,True]

def test_weighted():
    a=np.zeros((4,2,2)); b=np.ones_like(a); w=[2,0,3,1]
    np.testing.assert_array_equal(weighted_fuse(a,b,w)[:,0,0],w)
    np.testing.assert_array_equal(weighted_fuse(a,b,[0]*4),a)

def test_invalid_weight():
    with pytest.raises(ValueError): weighted_fuse(np.zeros((4,2,2)),np.zeros((4,2,2)),[1,-1,1,1])

def test_equal_area_selection():
    from types import SimpleNamespace
    from tools.mire_m23_margins import select
    rows=[dict(reg=SimpleNamespace(areas=np.array([1,1,1,1])),labels=np.array([0,0,1,1]),margin=np.array([.1,.4,-np.inf,.3]))]
    masks,cov=select(rows,'margin',.5)
    assert masks[0].tolist()==[False,True,False,True] and cov==.5

def test_unresolved_cannot_fill_coverage():
    from types import SimpleNamespace
    from tools.mire_m23_margins import select
    rows=[dict(reg=SimpleNamespace(areas=np.array([1,1])),labels=np.array([0,1]),margin=np.array([.1,-np.inf]))]
    masks,cov=select(rows,'margin',.9)
    assert masks[0].tolist()==[True,False] and cov==.5
