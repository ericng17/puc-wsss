import itertools
import numpy as np
import pytest
from tools.mire_m21_oracle import relaxed_iou_bound, region_counts, boundary_distance, error_counts

@pytest.mark.parametrize('seed',range(8))
def test_relaxed_bound_exhaustive(seed):
    h=np.random.default_rng(seed).integers(0,12,(6,4));
    for c in range(4):
        p=h[:,c]; q=h.sum(1)-p
        if not p.sum(): continue
        exact=max(p[list(s)].sum()/(p.sum()+q[list(s)].sum()) for s in itertools.product([False,True],repeat=len(h)))
        assert relaxed_iou_bound(h,c)==pytest.approx(exact)

def test_regions_ignore_background():
    gt=np.array([[0,4],[1,1]],dtype=np.uint8); ids=np.array([[0,0],[1,1]])
    assert region_counts(ids,gt).tolist()==[[1,0,0,0],[0,2,0,0]]

def test_boundary_and_errors():
    gt=np.array([[0,0,4],[1,1,4]],dtype=np.uint8); pred=np.array([[0,2,0],[0,1,0]],dtype=np.uint8)
    assert error_counts(pred,gt,boundary_distance(gt)).tolist()==[4,2,1,1,2,0,4,0]
