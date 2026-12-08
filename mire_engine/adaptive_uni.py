"""M23: weak anchor agreement and class-adaptive UNI fusion. No pixel GT."""
import numpy as np
from .uni_dense import unit

def anchor_groups(records, labels):
    groups=[]; expected=[]
    for r in records:
        ids=r['token_indices']; groups.extend([r['id']]*len(ids)); expected.extend([r['cls']]*len(ids))
    if not np.array_equal(expected,labels): raise ValueError('anchor index/label order mismatch')
    return np.asarray(groups)

def agreement(features,labels,groups,k=15):
    """Cross-patch cosine neighbors, agreement with weak labels, NOT GT purity."""
    f=unit(features); y=np.asarray(labels); g=np.asarray(groups)
    if f.ndim!=2 or y.shape!=(len(f),) or g.shape!=y.shape or not np.isin(y,range(4)).all() or k<1: raise ValueError('invalid anchors')
    sim=f@f.T; sim[g[:,None]==g[None,:]]=-np.inf
    if np.any(np.isfinite(sim).sum(1)<k): raise ValueError('insufficient other-patch anchors')
    idx=np.argsort(-sim,axis=1,kind='stable')[:,:k]
    return (y[idx]==y[:,None]).mean(1)

def retain_by_class(scores,labels,fraction=.75):
    s=np.asarray(scores,float); y=np.asarray(labels)
    if s.shape!=y.shape or not np.isfinite(s).all() or not np.isin(y,range(4)).all() or not 0<fraction<=1: raise ValueError('invalid filtering')
    keep=np.zeros(len(s),bool)
    for c in range(4):
        ids=np.flatnonzero(y==c); order=ids[np.argsort(-s[ids],kind='stable')]; keep[order[:int(np.ceil(len(ids)*fraction))]]=True
    return keep

def weighted_fuse(cam,proto,weights):
    a=np.asarray(cam,np.float32); p=np.asarray(proto,np.float32); w=np.asarray(weights,np.float32)
    if a.ndim!=3 or a.shape[0]!=4 or p.shape!=a.shape or w.shape!=(4,) or not np.isfinite(a).all() or not np.isfinite(p).all() or not np.isfinite(w).all() or (w<0).any(): raise ValueError('invalid fusion')
    return a+w[:,None,None]*p
