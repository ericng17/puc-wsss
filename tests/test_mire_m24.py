import numpy as np
import pytest
from tools.mire_m24_diagnostic import measure,valid_risk,bootstrap
from tools.mire_m24_merge_margins import merge

def test_ignored_pixel_full_vs_kept_iou():
    gt=np.array([[0,0],[1,1]]); pred=np.array([[0,255],[1,1]]); y=np.array([1,1,0,0]); m=measure([(pred,gt,y)])
    assert m['miou']==.75 and m['kept_miou']==1 and m['coverage']==.75

def test_false_recovery_rate():
    gt=np.array([[0,0]]); pred=np.array([[0,2]]); y=np.zeros(4,int); m=measure([(pred,gt,y)])
    assert m['fp']==1 and m['fpr']==pytest.approx(1/3)

def test_fractional_valid_coverage():
    r=[dict(valid=np.array([2,6]),wrong=np.array([0,3]),s=np.array([2,1]))]
    v=valid_risk(r,'s',.5); assert v['coverage']==.5 and v['risk']==.25 and v['target_reached']

def test_unavailable_margin_coverage():
    r=[dict(valid=np.array([2,6]),wrong=np.array([0,3]),s=np.array([2,-np.inf]))]
    v=valid_risk(r,'s',.5); assert v['coverage']==.25 and not v['target_reached']

def test_duplicate_shards_rejected():
    s=dict(partition='diagnostic',protocol_sha256='x',ids=['a']); b=dict(protocol_sha256='x',ids=['a'])
    with pytest.raises(AssertionError): merge([s,s],b,True)

def test_partial_shards_rejected_by_default():
    s=dict(partition='diagnostic',protocol_sha256='x',ids=['a']); b=dict(protocol_sha256='x',ids=['a','b'])
    with pytest.raises(AssertionError): merge([s],b)
