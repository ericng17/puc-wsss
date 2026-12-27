"""M3.4: discriminative evidence from weak training anchors, not GT.
Negative examples in a pair are anchors assigned to the other observed class,
not patches lacking a class label. Anchor labels can be noisy.
"""
from dataclasses import dataclass
import numpy as np
from .uni_dense import unit, prototype_scores
from .adaptive_uni import agreement, retain_by_class


def balanced_weights(y, groups):
    """Equal mass per class and per source patch within class."""
    y=np.asarray(y); groups=np.asarray(groups)
    if y.ndim!=1 or groups.shape!=y.shape or not len(y): raise ValueError('invalid groups')
    w=np.zeros(len(y),float); classes=np.unique(y)
    for c in classes:
        ids=np.flatnonzero(y==c); _,inv,n=np.unique(groups[ids],return_inverse=True,return_counts=True)
        w[ids]=1./(len(classes)*len(n)*n[inv])
    return w


def _ridge(f,t,w,reg):
    if not np.isfinite(reg) or reg<=0: raise ValueError('ridge must be positive')
    mu=w@f; mt=w@t; X=(f-mu)*np.sqrt(w[:,None]); Y=(t-mt)*np.sqrt(w[:,None])
    from scipy.linalg import solve
    a=solve(X.T@X+reg*np.eye(f.shape[1]),X.T@Y,assume_a='pos')
    return a,mt-mu@a


def _center(s): return s-s.mean(-1,keepdims=True)

def _rms(s,w): return np.sqrt(w@np.mean(s*s,axis=1))

@dataclass
class DiscriminativeBank:
    coef: np.ndarray
    intercept: np.ndarray
    scale: float
    pairs: dict

    def scores(self,tokens):
        f=unit(tokens); return _center(f@self.coef+self.intercept)*self.scale

    def pair_update(self,tokens,base,edges,strength):
        """Blend pairwise contrasts; all updates use original base scores."""
        if not 0<=strength<=1: raise ValueError('invalid strength')
        f=unit(tokens); base=np.asarray(base,float); out=base.copy()
        if base.shape!=(*f.shape[:-1],4) or not np.isfinite(base).all(): raise ValueError('invalid base')
        for a,b in edges:
            coef,bias,scale=self.pairs[(a,b)]; diff=(f@coef+bias)[...,0]*scale
            delta=.5*strength*(diff-(base[...,a]-base[...,b]))
            out[...,a]+=delta; out[...,b]-=delta
        return out.astype(np.float32)


def fit_discriminative(features,labels,groups,bank,*,reg=.02,keep_fraction=.75):
    f=unit(features).astype(float); y=np.asarray(labels); g=np.asarray(groups)
    if f.ndim!=2 or y.shape!=(len(f),) or g.shape!=y.shape or set(y)!=set(range(4)): raise ValueError('invalid anchors')
    keep=retain_by_class(agreement(f,y,g),y,keep_fraction); f,y,g=f[keep],y[keep],g[keep]
    w=balanced_weights(y,g); a,b=_ridge(f,np.eye(4)[y],w,reg)
    p=prototype_scores(f[:,None,:],bank)[:,0,:].astype(float); s=_center(f@a+b)
    scale=float(_rms(p,w)/max(_rms(s,w),1e-8)); pairs={}
    for i,j in ((0,3),(1,3)):
        m=(y==i)|(y==j); ww=balanced_weights(y[m],g[m]); t=np.where(y[m]==i,1.,-1.)[:,None]
        ac,bi=_ridge(f[m],t,ww,reg); s=(f[m]@ac+bi)[:,0]; d=p[m,i]-p[m,j]
        sc=float(np.sqrt(ww@(d*d))/max(np.sqrt(ww@(s*s)),1e-8)); pairs[(i,j)]=(ac,bi,sc)
    return DiscriminativeBank(a,b,scale,pairs)
