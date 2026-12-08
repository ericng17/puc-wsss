"""M3 conservative lower bounds via class subsets + disjoint Potts edges.
No GT. Numerical, not formal exact-arithmetic certificates. Region MAP only.
"""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np
from .solver import Gap, solve

@dataclass
class Bounds:
    region: np.ndarray  # lower bounds on best solution forbidding each base label
    absent: np.ndarray  # lower bounds on best solution excluding each class
    subsets: int

def matchings(p):
    """Greedy disjoint edges in 3 deterministic orders; omitted edges nonnegative."""
    n,_=p.shape; w=p.weights*p.spatial
    orders=[np.argsort(-w,kind='stable'),np.arange(len(w)),np.arange(len(w))[::-1]]
    out=[]
    for order in orders:
        used=np.zeros(n,bool); pairs=[]; weights=[]
        for e in order:
            i,j=p.edges[e]
            if not used[i] and not used[j]:
                used[[i,j]]=True; pairs.append((i,j)); weights.append(w[e])
        out.append((np.asarray(pairs,int).reshape(-1,2),np.asarray(weights),np.flatnonzero(~used)))
    return out

def subset_bounds(p,base,tol=1e-7):
    """For each exact active set S, relax required usage of each member and retain
    disjoint edges. Every feasible assignment belongs to one S. Max of lower
    bounds per S, then min across S, remains a lower bound. Never use relaxed
    labels as an incumbent. Structural infeasibility is separated from evidence.
    """
    if not base.feasible or not p.feasible(base.labels): raise ValueError('valid incumbent required')
    if not math.isfinite(tol) or tol<=0: raise ValueError('invalid tolerance')
    n,c=p.shape
    if c>8: raise ValueError('subset enumeration restricted to <=8 classes')
    a=base.labels; req=set(np.flatnonzero(p.observed)); allowed=np.flatnonzero((p.observed==1)|(p.missing_rate>0)); mats=matchings(p)
    regions=np.full(n,np.inf); absent=np.full(c,np.inf); count=0
    for k in range(max(1,len(req)),min(n,len(allowed))+1):
        for S in combinations(allowed,k):
            if not req.issubset(S): continue
            count+=1; s=np.asarray(S); u=p.unary[:,s]; forbidden=a[:,None]==s[None,:]; cost=p.costs[s].sum()
            # Bound without edges, with one forbidden region.
            v=u.min(1); z=np.where(forbidden,np.inf,u).min(1); total=v.sum()+cost
            lb=total+z-v; l0=total
            for pairs,w,singles in mats:
                i,j=pairs.T
                matrix=u[i,:,None]+u[j,None,:]+w[:,None,None]*(s[:,None]!=s[None,:])
                q=matrix.min((1,2)); total=q.sum()+v[singles].sum()+cost
                b=np.empty(n); b[singles]=total+z[singles]-v[singles]
                b[i]=total+np.where(forbidden[i,:,None],np.inf,matrix).min((1,2))-q
                b[j]=total+np.where(forbidden[j,None,:],np.inf,matrix).min((1,2))-q
                lb=np.maximum(lb,b); l0=max(l0,total)
            # When S contains just the base label, forbidding it is structurally impossible.
            # For |S|>=2 and n>=|S| a feasible surjection with one forbidden entry exists.
            regions=np.minimum(regions,lb); absent[~np.isin(np.arange(c),s)]=np.minimum(absent[~np.isin(np.arange(c),s)],l0)
    for arr in (regions,absent):
        finite=np.isfinite(arr); arr[finite]-=tol*(1+np.abs(arr[finite]))
    return Bounds(regions,absent,count)

def certify(p,base,*,delta=.002,tau=.05,epsilon=0.,fallback='milp',time_limit=1.):
    """Certificate cascade. Subset bound -> optional LP -> optional MILP.
    With MILP fallback same positive decisions as exact alternatives up to solver
    tolerance/timeouts; exact ranking NOT preserved for early-exit bounds.
    """
    if fallback not in ('none','lp','milp','lp_milp') or not np.isfinite([delta,tau,epsilon]).all() or min(delta,tau,epsilon)<0: raise ValueError('invalid settings')
    b=subset_bounds(p,base); U=p.energy(base.labels); counts={}
    def bump(k): counts[k]=counts.get(k,0)+1
    def check(lower,threshold,**kw):
        if np.isposinf(lower): bump('forced'); return Gap('constraint_forced'), 'forced'
        g=Gap('compared',lower-U)
        if g.certified(threshold,epsilon): bump('subset'); return g,'subset'
        stages={'none':[], 'lp':[True], 'milp':[False], 'lp_milp':[True,False]}[fallback]
        stage='subset_unresolved'
        for relax in stages:
            stage='lp' if relax else 'milp'; bump(stage+'_calls')
            alt=solve(p,relax=relax,time_limit=time_limit,**kw)
            if alt.status=='infeasible': bump('forced'); return Gap('constraint_forced'),'forced'
            if np.isfinite(alt.lower): g=Gap('compared',max(g.lower,alt.lower-U))
            if g.certified(threshold,epsilon): bump(stage); return g,stage
        bump('uncertified'); return g,stage+'_unresolved'
    rg=[]; routes=[]
    for i,k in enumerate(base.labels):
        g,s=check(b.region[i],delta,forbid=(i,int(k))); rg.append(g); routes.append(s)
    cls={}
    for c in np.unique(base.labels):
        if not p.observed[c]: cls[int(c)]=check(b.absent[c],tau,presence=(int(c),0))[0]
    return rg,cls,counts,routes
