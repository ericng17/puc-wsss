import numpy as np
import pytest
from benchmark.missing_labels import parse_original, corrupt, CLASSES
from puc_engine.contract import CLASSES as TRAIN_CLASSES


def test_luad_channel_order():
    assert CLASSES == TRAIN_CLASSES['luad'] == ('TE','NEC','LYM','TAS')
    assert parse_original(['a-[1 0 0 1].png','b-[0 1 1 0].png']).tolist()==[[1,0,0,1],[0,1,1,0]]

@pytest.mark.parametrize('name',['a.png','a-[1 2 0 1].png','a-[1 0 1].png'])
def test_invalid_filename(name):
    with pytest.raises(ValueError): parse_original([name])


def test_reproducibility_and_no_false_positives():
    y=np.random.default_rng(0).integers(0,2,size=(1000,4))
    a=corrupt(y,.3,11)
    assert np.array_equal(a,corrupt(y,.3,11))
    assert not np.array_equal(a,corrupt(y,.3,22))
    assert np.all(a<=y) and a.shape==y.shape
    assert np.array_equal(corrupt(y,0,11),y)
    assert not corrupt(y,1,11).any()
    assert (a<=corrupt(y,.2,11)).all()


def test_zero_patches_preserved():
    y=np.zeros((12,4),dtype=int)
    assert np.array_equal(corrupt(y,.3,11),y)

@pytest.mark.parametrize('rate',[-.1,1.1,float('nan')])
def test_invalid_rate(rate):
    with pytest.raises(ValueError): corrupt(np.ones((4,4)),rate,11)
