import numpy as np
import pytest
from priors import PositiveGuidedGMM, estimate_priors
from priors.io import align_embeddings, read_manifest


def sample(seed=42, n=7000, pi=.6, rate=.4, separation=5):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < pi
    x = (separation*y[:,None] + rng.normal(size=(n,2)))
    s = y & (rng.random(n) >= rate)
    return x,s,y


def test_estimate_known_gaussian():
    x,s,y = sample()
    result = estimate_priors(x,s[:,None],pca_dim=0)
    assert abs(result['prior'][0]-y.mean()) < .035
    assert abs(result['classes'][0]['missing_rate']-(1-s.sum()/y.sum())) < .05
    assert result['observed_rate'][0] == s.mean()


def test_posterior_and_alpha():
    x,s,y = sample()
    m = PositiveGuidedGMM().fit(x[s],x[~s])
    g = m.predict_positive_proba(x[~s])
    assert ((g >= 0)&(g <= 1)).all()
    assert abs(g.mean()-m.alpha_) < .002
    assert g[y[~s]].mean() > .9
    assert g[~y[~s]].mean() < .1


def test_multilabel_prior_order_and_pca():
    x,s,y = sample()
    s = np.column_stack((s,s))
    r = estimate_priors(x,s,class_names=['LYM','NEC'],pca_dim=1)
    assert r['class_names'] == ['LYM','NEC']
    assert r['feature_dim'] == 1
    assert r['prior'][0] == r['prior'][1]
    assert abs(r['prior'][0]-y.mean()) < .04


def test_all_positive():
    x,s,y = sample(n=100)
    r = estimate_priors(x,np.ones((100,1)),pca_dim=0)
    assert r['prior']==[1.] and r['classes'][0]['missing_rate']==0

@pytest.mark.parametrize('case',['zero','soft','nan','shape','constant','few'])
def test_invalid_inputs(case):
    x,s,y = sample(n=100)
    s = s[:,None].astype(float)
    if case=='zero': s[:]=0
    elif case=='soft': s[0]=.5
    elif case=='nan': x[0]=np.nan
    elif case=='shape': s=s[:-1]
    elif case=='constant': x[:]=1
    elif case=='few': s[:]=0; s[0]=1
    with pytest.raises(ValueError): estimate_priors(x,s,pca_dim=0)


def test_cache_alignment(tmp_path):
    f=tmp_path/'x.npz'
    np.savez(f,image_ids=np.array(['b.png','a.png']),features=np.array([[2.],[1.]]))
    assert align_embeddings(f,['a.png','b.png']).ravel().tolist()==[1.,2.]
    with pytest.raises(ValueError): align_embeddings(f,['a.png','c.png'])


def test_manifest(tmp_path):
    f=tmp_path/'s.csv'
    f.write_text('image_id,TE,LYM\nb.png,1,0\na.png,0,1\n')
    ids,s=read_manifest(f,['LYM','TE'])
    assert ids==['b.png','a.png'] and s.tolist()==[[0,1],[1,0]]
    f.write_text('image_id,TE\n../a.png,1\n')
    with pytest.raises(ValueError): read_manifest(f,['TE'])


def test_b01_contract():
    torch=pytest.importorskip('torch')
    losses=pytest.importorskip('losses')
    x,s,y=sample()
    r=estimate_priors(x,s[:,None],pca_dim=0)
    criterion=losses.ClasswiseNNPU(r['prior'],r['observed_rate'])
    z=torch.randn(4,1,requires_grad=True)
    loss=criterion(z,torch.tensor(s[:4,None].astype('float32')))
    loss.backward()
    assert torch.isfinite(z.grad).all()
