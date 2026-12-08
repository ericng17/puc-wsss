"""Pooled-context and hierarchical affinities from existing dense UNI tokens.
Not true multi-resolution encoder inference; no dense GT or new weights.
"""
import numpy as np
from scipy.ndimage import uniform_filter
from .uni_dense import unit,prototype_scores,resize_grid
from .refinement import regionize, build_problem
from .solver import Problem
from .evidence import grid_partition

def context_tokens(tokens,size):
    if size not in (1,3,5): raise ValueError('context size must be 1,3,5')
    f=unit(tokens)
    if f.ndim!=3: raise ValueError('expected HWD')
    if size==1: return f
    return unit(uniform_filter(f,size=(size,size,1),mode='nearest'))

def context_proto(tokens,bank,shape,weight):
    if not 0<=weight<=1: raise ValueError('invalid context mix')
    s=prototype_scores(tokens,bank)
    if weight: s=(1-weight)*s+weight*prototype_scores(context_tokens(tokens,3),bank)
    return resize_grid(s,shape).transpose(2,0,1)

def multi_edges(reg,tokens,*,mix=.5,long_fraction=0.):
    """Fuse existing SSHR affinity with UNI local and pooled-context affinities.
    Optional 2-hop axial links on regular square grid; normalize total cost.
    """
    if not 0<=mix<=1 or not 0<=long_fraction<1: raise ValueError('invalid graph weights')
    n=len(reg.areas); side=int(np.sqrt(n))
    if side<2 or side*side!=n or not np.array_equal(reg.ids,grid_partition(reg.ids.shape,side)): raise ValueError('regular square grid required')
    loc=unit(resize_grid(unit(tokens),(side,side))).reshape(n,-1)
    ctx=context_tokens(loc.reshape(side,side,-1),3).reshape(n,-1)
    def affinity(edges):
        i,j=np.asarray(edges,int).T
        return np.exp(-((loc[i]-loc[j])**2).sum(1)/2-((ctx[i]-ctx[j])**2).sum(1)/2)
    edges=list(reg.edges); w=affinity(edges); w/=w.sum(); w=(1-mix)*reg.weights+mix*w
    if long_fraction:
        long=[(i*side+j,i*side+j+2) for i in range(side) for j in range(side-2)]+[(i*side+j,(i+2)*side+j) for i in range(side-2) for j in range(side)]
        if long:
            q=affinity(long); q/=q.sum(); w=np.r_[w*(1-long_fraction),q*long_fraction]; edges+=long
    return tuple(edges),w

def replace_graph(p,reg,tokens,**kw):
    e,w=multi_edges(reg,tokens,**kw)
    return Problem(p.unary,p.observed,p.missing_rate,e,w,p.spatial)
