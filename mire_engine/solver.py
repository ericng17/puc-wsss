"""Reference implementation of MIRE proposal v1.0, eqs. 5–21.

Numerical certificates use solver bounds, not formal exact arithmetic.
No training, ground truth, CAM extraction or GPU dependencies.
"""
from dataclasses import dataclass
from itertools import product
import math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.special import log_softmax


def _finite(a, name):
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be finite')
    return a


def unary_from_scores(scores, areas, *, beta=1., temperature=1., floor=1e-12):
    """Equation 6, raw unmasked region scores (N,C), area-normalized."""
    s = _finite(scores, 'scores'); a = _finite(areas, 'areas')
    if s.ndim != 2 or min(s.shape) == 0 or a.shape != (s.shape[0],):
        raise ValueError('expected scores (N,C), areas (N,)')
    if (a <= 0).any() or not math.isfinite(float(beta)) or beta < 0 or not math.isfinite(float(temperature)) or temperature <= 0 or not 0 < floor < 1:
        raise ValueError('invalid unary parameters')
    return -beta * (a/a.sum())[:,None] * np.maximum(log_softmax(s/temperature, axis=1), math.log(floor))


def grid_edges(height, width):
    """Unique undirected 4-neighbor edges, row-major region IDs."""
    if not isinstance(height, int) or not isinstance(width, int) or min(height,width) < 1:
        raise ValueError('positive integer dimensions required')
    return [(i*width+j, i*width+j+1) for i in range(height) for j in range(width-1)] + [(i*width+j,(i+1)*width+j) for i in range(height-1) for j in range(width)]


@dataclass(frozen=True)
class Problem:
    unary: np.ndarray
    observed: np.ndarray
    missing_rate: np.ndarray
    edges: tuple = ()
    weights: np.ndarray = None
    spatial: float = 1.
    # If weights are already effective Potts costs, leave spatial=1.
    # No implicit edge normalization; caller controls scaling.
    def __post_init__(self):
        u = _finite(self.unary, 'unary'); y = _finite(self.observed, 'observed'); r = _finite(self.missing_rate, 'missing_rate')
        if u.ndim != 2 or min(u.shape) < 1 or u.shape[1] > 255:
            raise ValueError('unary must be (N,C), 1 <= C <= 255')
        n,c = u.shape
        if y.shape != (c,) or not np.isin(y,[0,1]).all():
            raise ValueError('observed must be binary (C,)')
        if r.ndim == 0: r = np.full(c, float(r))
        if r.shape != (c,) or ((r<0)|(r>1)).any():
            raise ValueError('missing rates must lie in [0,1]')
        if ((r==1)&(y==1)).any():
            raise ValueError('observed positive impossible at r=1')
        if not math.isfinite(float(self.spatial)) or self.spatial < 0:
            raise ValueError('spatial must be finite and nonnegative')
        e=[]
        for pair in self.edges:
            if len(pair)!=2 or any(not isinstance(v,(int,np.integer)) for v in pair): raise ValueError('integer edge endpoints required')
            i,j=sorted(map(int,pair))
            if i<0 or j>=n or i==j: raise ValueError('invalid edge')
            e.append((i,j))
        if len(set(e))!=len(e): raise ValueError('duplicate undirected edge')
        w = np.ones(len(e)) if self.weights is None else _finite(self.weights,'weights')
        if w.shape!=(len(e),) or (w<0).any(): raise ValueError('invalid weights')
        for key, val in [('unary',u),('observed',y.astype(int)),('missing_rate',r),('weights',w)]:
            a=val.copy(); a.setflags(write=False); object.__setattr__(self,key,a)
        object.__setattr__(self,'edges',tuple(e))
    @property
    def shape(self): return self.unary.shape
    @property
    def costs(self):
        out=np.zeros(self.shape[1]); mask=(self.observed==0)&(self.missing_rate>0)
        out[mask]=-np.log(self.missing_rate[mask]); return out
    def feasible(self, labels, *, presence=None, forbid=None):
        a=np.asarray(labels); n,c=self.shape
        if a.shape!=(n,) or not np.issubdtype(a.dtype,np.integer) or ((a<0)|(a>=c)).any(): return False
        z=np.bincount(a,minlength=c)>0
        if np.any((self.observed==1)&~z) or np.any((self.missing_rate==0)&(self.observed==0)&z): return False
        if presence is not None and z[presence[0]]!=bool(presence[1]): return False
        if forbid is not None and a[forbid[0]]==forbid[1]: return False
        return True
    def energy(self, labels):
        a=np.asarray(labels)
        if not self.feasible(a): raise ValueError('infeasible mask')
        z=np.bincount(a,minlength=self.shape[1])>0
        return float(self.unary[np.arange(len(a)),a].sum()+self.spatial*sum(w for (i,j),w in zip(self.edges,self.weights) if a[i]!=a[j])+self.costs@z)


@dataclass
class Result:
    status: str
    labels: np.ndarray | None = None
    upper: float = math.inf
    lower: float = -math.inf
    optimal: bool = False
    mip_gap: float | None = None
    message: str = ''
    @property
    def feasible(self): return self.labels is not None


def _restrictions(p,presence,forbid):
    n,c=p.shape
    if presence is not None:
        k,v=presence
        if not isinstance(k,(int,np.integer)) or not 0<=k<c or v not in (0,1): raise ValueError('invalid presence restriction')
    if forbid is not None:
        i,k=forbid
        if not all(isinstance(v,(int,np.integer)) for v in (i,k)) or not 0<=i<n or not 0<=k<c: raise ValueError('invalid region restriction')


def solve(p, *, presence=None, forbid=None, relax=False, time_limit=None, tol=1e-7):
    """MILP or LP lower bound; never treat fractional x as a mask.

    Time limits are per solve. Unknown/no-incumbent is distinct from infeasible.
    Bounds are guarded against minor numerical errors; not formal proofs.
    """
    _restrictions(p,presence,forbid)
    if not math.isfinite(tol) or tol<=0 or (time_limit is not None and (not math.isfinite(time_limit) or time_limit<=0)): raise ValueError('invalid solver settings')
    n,c=p.shape; nc=n*c; size=nc+c+len(p.edges)*c
    obj=np.r_[p.unary.ravel(),p.costs,np.repeat(p.spatial*p.weights/2,c)]
    lo=np.zeros(size); hi=np.ones(size)
    lo[nc:nc+c]=p.observed
    hi[nc:nc+c][(p.missing_rate==0)&(p.observed==0)]=0
    if presence is not None:
        k,v=presence; lo[nc+k]=max(lo[nc+k],v); hi[nc+k]=min(hi[nc+k],v)
    if forbid is not None: hi[forbid[0]*c+forbid[1]]=0
    if np.any(lo>hi): return Result('infeasible',lower=math.inf,message='contradictory bounds')
    rows=[]; cols=[]; vals=[]; lb=[]; ub=[]
    def add(items,l=-math.inf,u=math.inf):
        row=len(lb); lb.append(l); ub.append(u)
        for j,v in items: rows.append(row); cols.append(j); vals.append(v)
    for i in range(n):
        add([(i*c+k,1.) for k in range(c)],1.,1.)
        for k in range(c): add([(i*c+k,1.),(nc+k,-1.)],u=0.)
    for k in range(c): add([(nc+k,1.)]+[(i*c+k,-1.) for i in range(n)],u=0.)
    for e,(i,j) in enumerate(p.edges):
        for k in range(c):
            d=nc+c+e*c+k; a=i*c+k; b=j*c+k
            add([(a,1.),(b,-1.),(d,-1.)],u=0.)
            add([(a,-1.),(b,1.),(d,-1.)],u=0.)
    mat=coo_matrix((vals,(rows,cols)),shape=(len(lb),size)).tocsc()
    options={'mip_rel_gap':0.}
    if time_limit is not None: options['time_limit']=float(time_limit)
    integ=np.zeros(size,dtype=int)
    if not relax: integ[:nc+c]=1
    raw=milp(obj,integrality=integ,bounds=Bounds(lo,hi),constraints=LinearConstraint(mat,lb,ub),options=options)
    msg=str(raw.message)
    if raw.status==2: return Result('infeasible',lower=math.inf,message=msg)
    if raw.status not in (0,1): return Result('solver_error',message=msg)
    status='optimal' if raw.status==0 else 'limit'
    # Only an optimal LP objective is a usable lower bound here; no LP rounding.
    # MILP dual bounds are usable even if no integer incumbent is found.
    bound=raw.fun if relax and raw.status==0 else getattr(raw,'mip_dual_bound',None)
    if bound is None or not np.isfinite(bound): bound=-math.inf
    else: bound=float(bound)-tol*(1+abs(float(bound)))
    if relax: return Result('lp_'+status,lower=bound,message=msg)
    a=None; upper=math.inf
    if raw.x is not None and np.isfinite(raw.x[:nc+c]).all():
        x=raw.x[:nc].reshape(n,c); rounded=np.rint(x); z=np.rint(raw.x[nc:nc+c])
        if np.max(np.abs(x-rounded))<=1e-5 and np.max(np.abs(raw.x[nc:nc+c]-z))<=1e-5 and np.all(rounded.sum(axis=1)==1):
            cand=rounded.argmax(axis=1)
            if p.feasible(cand,presence=presence,forbid=forbid) and np.array_equal(z,np.bincount(cand,minlength=c)>0):
                a=cand; upper=p.energy(a)
    if a is not None and bound>upper+tol*(1+abs(upper)):
        return Result('solver_error',message='inconsistent numerical bounds')
    bound=min(bound,upper)
    optimal=bool(raw.status==0 and a is not None and upper-bound<=2*tol*(1+abs(upper)))
    gap=getattr(raw,'mip_gap',None)
    return Result(status if a is not None else status+'_no_incumbent',a,upper,bound,optimal,gap,msg)


def brute_force(p, *, presence=None, forbid=None, max_states=100_000):
    """Independent enumeration oracle for tiny synthetic problems only."""
    _restrictions(p,presence,forbid); n,c=p.shape
    if c**n>max_states: raise ValueError('brute force budget exceeded')
    best=math.inf; a=None
    for labels in product(range(c),repeat=n):
        x=np.array(labels)
        if p.feasible(x,presence=presence,forbid=forbid):
            value=p.energy(x)
            if value<best: best=value; a=x
    return Result('optimal',a,best,best,True) if a is not None else Result('infeasible',lower=math.inf)


@dataclass
class Gap:
    status: str
    lower: float = -math.inf
    upper: float = math.inf
    # estimate only when both conditional optima are numerically established
    estimate: float | None = None
    def certified(self, threshold=0., epsilon=0.):
        if not math.isfinite(threshold) or not math.isfinite(epsilon) or threshold<0 or epsilon<0: raise ValueError('invalid threshold or epsilon')
        return self.status=='compared' and self.lower>threshold+2*epsilon


def class_gap(p,c,*,time_limit=None):
    """Eq. 13: E(absent)-E(present). Forced states never certify evidence."""
    _restrictions(p,(c,0),None)
    if p.observed[c]: return Gap('observed_positive')
    if p.missing_rate[c]==0: return Gap('forced_absent')
    a=solve(p,presence=(c,0),time_limit=time_limit)
    b=solve(p,presence=(c,1),time_limit=time_limit)
    if a.status=='infeasible' and b.status=='infeasible': return Gap('infeasible')
    if a.status=='infeasible': return Gap('forced_present' if b.feasible else 'unresolved')
    if b.status=='infeasible': return Gap('forced_absent' if a.feasible else 'unresolved')
    # One finite incumbent plus the opposing finite lower bound may be
    # sufficient to certify a one-sided gap despite a timeout.
    low=a.lower-b.upper if np.isfinite(a.lower) and b.feasible else -math.inf
    high=a.upper-b.lower if np.isfinite(b.lower) and a.feasible else math.inf
    if low==-math.inf and high==math.inf: return Gap('unresolved')
    return Gap('compared',low,high,a.upper-b.upper if a.optimal and b.optimal else None)


def region_margin(p,base,i,*,relax=False,time_limit=None):
    """Eq. 16/section 8.3: alternative lower - incumbent upper.
    A positive bound certifies the incumbent label even if base is suboptimal.
    """
    if not base.feasible or not p.feasible(base.labels): return Gap('unresolved')
    if not isinstance(i,(int,np.integer)) or not 0<=i<p.shape[0]: raise ValueError('invalid region index')
    # Recompute upper bound rather than trust metadata.
    upper=p.energy(base.labels)
    alt=solve(p,forbid=(i,int(base.labels[i])),relax=relax,time_limit=time_limit)
    if alt.status=='infeasible': return Gap('constraint_forced')
    if not np.isfinite(alt.lower): return Gap('unresolved')
    return Gap('compared',alt.lower-upper,alt.upper-base.lower,alt.upper-upper if alt.optimal and base.optimal else None)


def selective_mask(p,base,region_gaps,class_gaps=None,*,delta=0.,tau=0.,epsilon=0.,ignore=255):
    """Conservative region IDs, not a dense pixel mask; broadcast in M1.
    Forced/unchecked/uncertified regions are ignored. Optional class-gap gate.
    """
    if not isinstance(ignore,int) or ignore in range(p.shape[1]): raise ValueError('ignore conflicts with tissue class')
    if not base.feasible or not p.feasible(base.labels): raise ValueError('base has no feasible mask')
    if len(region_gaps)!=p.shape[0]: raise ValueError('one gap per region required')
    if min(delta,tau,epsilon)<0 or not np.isfinite([delta,tau,epsilon]).all(): raise ValueError('invalid filtering parameters')
    out=np.full(p.shape[0],ignore,dtype=int)
    for i,(k,g) in enumerate(zip(base.labels,region_gaps)):
        if not g.certified(delta,epsilon): continue
        if class_gaps is not None and not p.observed[k]:
            if k not in class_gaps or not class_gaps[k].certified(tau,epsilon): continue
        out[i]=k
    return out


def perturbation_bound(unary_bounds,edge_bounds,label_bounds):
    """Eq. 20: bound uniform energy change; edge bounds include lambda."""
    u=_finite(unary_bounds,'unary bounds'); v=_finite(edge_bounds,'edge bounds'); h=_finite(label_bounds,'label bounds')
    if u.ndim!=2 or min(u.shape)==0 or v.ndim!=1 or h.shape!=(u.shape[1],) or any((a<0).any() for a in (u,v,h)): raise ValueError('invalid perturbation bounds')
    return float(u.max(axis=1).sum()+v.sum()+h.sum())


def missingness_penalty_bound(rate,low,high):
    """Uniform label-cost bound on a positive interval, fixed feasible set."""
    if not 0<low<=rate<=high<=1: raise ValueError('interval must avoid r=0 and contain nominal rate')
    return max(abs(math.log(rate/low)),abs(math.log(rate/high)))
