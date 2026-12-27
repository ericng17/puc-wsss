"""Compact M2.3 evidence for fixed fusion; no ground-truth inputs."""
import numpy as np
from mire_engine.adaptive_uni import weighted_fuse
from mire_engine.uni_dense import prototype_scores, resize_grid
from mire_engine.refinement import regionize
from mire_engine.evidence import grid_partition,pixel_mask
from mire_engine.solver import Problem,unary_from_scores,solve,selective_mask
from mire_engine.fast_certificates import certify
def gated(d,y=None):
    gate=d['prob']>.2
    if not gate.any(): gate[d['prob'].argmax()]=True
    if y is None: return (d['cam']*gate[:,None,None]).argmax(0).astype('uint8')
    return np.where((gate|(y==1))[:,None,None],d['cam'],-np.inf).argmax(0).astype('uint8')
GRID=grid_partition((224,224),8)
AREAS=np.bincount(GRID.ravel(),minlength=64).astype(float)

def compact(d,y,tokens,bank):
    proto=resize_grid(prototype_scores(tokens,bank),(224,224)).transpose(2,0,1)
    cam=weighted_fuse(d['cam'],proto,(2,1,2,2)); reg=regionize(cam,d['features'],d['rgb'],'grid8')
    rank=np.argsort(-cam,axis=0,kind='stable').astype(np.uint8)
    packed=np.bitwise_or.reduce(rank << (2*np.arange(4,dtype=np.uint8))[:,None,None],axis=0)
    return dict(scores=reg.scores,edges=np.asarray(reg.edges,dtype=np.int16),weights=reg.weights,prob=d['prob'],observed=np.asarray(y,np.uint8),rank=packed,cam_baseline=gated(d),union=gated(d,y))

def problem(q,rate=.3,spatial=.5):
    y=q['observed']; s=q['scores']+.15*np.log(np.maximum(np.where(y==1,1.,q['prob'].astype(float)),.01))[None,:]
    return Problem(unary_from_scores(s,AREAS,beta=32),y,rate,tuple(map(tuple,q['edges'].tolist())),q['weights'],spatial)

def dense(q,labels):
    active=np.unique(labels); rank=q['rank']; out=np.full(rank.shape,255,np.uint8)
    for j in range(4):
        k=(rank>>(2*j))&3; take=(out==255)&np.isin(k,active); out[take]=k[take]
    for c in active:
        idx=np.flatnonzero(labels==c); best=idx[np.argmax(q['scores'][idx,c])]; out[GRID==best]=c
    return out

def infer(q,rate=.3):
    p=problem(q,rate); b=solve(p,time_limit=2)
    if not b.optimal: raise RuntimeError(f'MAP not optimal: {b.status}')
    rg,cg,counts,_=certify(p,b,delta=.002,tau=.05,fallback='lp_milp',time_limit=1.)
    kept=selective_mask(p,b,rg,cg,delta=.002,tau=.05)
    reg=pixel_mask(kept,GRID); full=dense(q,b.labels)
    agree=np.where((reg!=255)&(full==reg),full,255).astype(np.uint8)
    return dict(cam=q['cam_baseline'],union=q['union'],dense=full,region=reg,agreement=agree),counts
