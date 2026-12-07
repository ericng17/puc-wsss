import math
from itertools import product
import numpy as np
import pytest
from mire_engine import (Problem, Result, Gap, solve, brute_force, class_gap,
                         region_margin, selective_mask, perturbation_bound, missingness_penalty_bound,
                         unary_from_scores, grid_edges)


def example(rate=.4):
    return Problem([[0,2.4,2.6],[.1,1.7,1.8],[2.1,1.4,0],[2.3,0,1.2]],
                   [1,1,0],rate,[(0,1),(1,2),(2,3)],[.3]*3)


def test_proposal_example():
    p=example(); base=solve(p); brute=brute_force(p)
    assert base.optimal and base.upper==pytest.approx(1.616290731874)
    assert base.upper==pytest.approx(brute.upper)
    assert base.labels.tolist()==[0,0,2,1]
    a=solve(p,presence=(2,0)); assert a.upper==pytest.approx(1.8)
    g=class_gap(p,2); assert g.estimate==pytest.approx(.183709268126)
    margins=[region_margin(p,base,i) for i in range(4)]
    assert [m.estimate for m in margins]==pytest.approx([2.7,1.7,.183709268126,2.6])
    assert selective_mask(p,base,margins,{2:g},delta=.3).tolist()==[0,0,255,1]
    assert selective_mask(p,base,margins,{2:g},delta=.1).tolist()==[0,0,2,1]
    assert selective_mask(p,base,margins,epsilon=.1).tolist()==[0,0,255,1]
    assert selective_mask(p,base,margins,{2:g},tau=.3).tolist()==[0,0,255,1]


@pytest.mark.parametrize('rate',[.05,.2,.4,.6,1.])
def test_rate_cost(rate):
    # Observed classes have r=.4; only unknown class varies.
    p=Problem(example().unary,[1,1,0],[.4,.4,rate],example().edges,[.3]*3)
    assert class_gap(p,2).estimate==pytest.approx(1.1+math.log(rate))
    assert solve(p).upper==pytest.approx(brute_force(p).upper)


@pytest.mark.parametrize('seed',range(12))
def test_milp_matches_oracle(seed):
    rng=np.random.default_rng(seed); n=4+seed%3; c=3
    y=rng.integers(0,2,c); r=rng.uniform(.1,.9,c)
    p=Problem(rng.uniform(-.2,2,(n,c)),y,r,[(i,i+1) for i in range(n-1)],rng.random(n-1),spatial=.7)
    base=solve(p); ref=brute_force(p)
    assert base.optimal and base.upper==pytest.approx(ref.upper)
    lp=solve(p,relax=True); assert lp.lower<=ref.upper+1e-8 and not lp.feasible
    for k in np.flatnonzero(y==0):
        a=brute_force(p,presence=(int(k),0)); b=brute_force(p,presence=(int(k),1)); gap=class_gap(p,int(k))
        if a.feasible and b.feasible:
            exact=a.upper-b.upper
            assert gap.lower<=exact+1e-8<=gap.upper+2e-8
            assert gap.estimate==pytest.approx(exact)
    for i in range(n):
        alt=brute_force(p,forbid=(i,int(base.labels[i])))
        g=region_margin(p,base,i); l=region_margin(p,base,i,relax=True)
        if alt.feasible:
            exact=alt.upper-ref.upper
            assert g.estimate==pytest.approx(exact)
            assert g.lower<=exact+1e-8
            assert l.lower<=exact+1e-8
        else: assert g.status=='constraint_forced'


def test_r_zero_and_all_zero():
    p=Problem([[0,0],[0,0]],[1,0],0.)
    b=solve(p); assert b.labels.tolist()==[0,0]
    assert class_gap(p,1).status=='forced_absent'
    assert region_margin(p,b,0).status=='constraint_forced'
    assert selective_mask(p,b,[region_margin(p,b,i) for i in range(2)]).tolist()==[255,255]
    p=Problem([[0,1],[0,1]],[0,0],0.)
    assert solve(p).status=='infeasible'
    q=Problem([[0,1],[0,1]],[0,0],.3)
    assert solve(q).feasible


def test_infeasible_observed():
    p=Problem([[0,0,0]],[1,1,0],.3)
    assert solve(p).status=='infeasible'
    assert brute_force(p).status=='infeasible'


def test_tie_not_certified():
    p=Problem([[0,0]],[0,0],1.)
    b=solve(p); g=class_gap(p,0); m=region_margin(p,b,0)
    assert g.estimate==pytest.approx(0) and not g.certified()
    assert m.estimate==pytest.approx(0) and not m.certified()
    assert selective_mask(p,b,[m]).tolist()==[255]


def test_solver_timeout_no_incumbent(monkeypatch):
    from types import SimpleNamespace
    import mire_engine.solver as s
    monkeypatch.setattr(s,'milp',lambda *a,**kw:SimpleNamespace(status=1,message='time limit',x=None,fun=None,mip_dual_bound=None,mip_gap=None))
    p=example(); b=solve(p,time_limit=.01)
    assert b.status=='limit_no_incumbent' and not b.feasible and not b.optimal
    assert class_gap(p,2).status=='unresolved'
    assert region_margin(p,brute_force(p),0).status=='unresolved'


def test_timeout_valid_bound_certificate(monkeypatch):
    from types import SimpleNamespace
    import mire_engine.solver as s
    monkeypatch.setattr(s,'milp',lambda *a,**kw:SimpleNamespace(status=1,message='time limit',x=None,fun=None,mip_dual_bound=4.,mip_gap=None))
    g=region_margin(example(),brute_force(example()),0)
    assert g.certified(.5) and g.estimate is None


def test_infeasible_candidate_rejected(monkeypatch):
    from types import SimpleNamespace
    import mire_engine.solver as s
    p=example(); size=4*3+3+3*3
    monkeypatch.setattr(s,'milp',lambda *a,**kw:SimpleNamespace(status=1,message='time limit',x=np.zeros(size),fun=0,mip_dual_bound=0,mip_gap=None))
    b=solve(p); assert not b.feasible and not b.optimal


def test_lp_bound_not_rounded():
    p=example(); b=solve(p,relax=True)
    assert not b.feasible and not b.optimal and np.isfinite(b.lower)
    assert region_margin(p,solve(p),0,relax=True).lower<=2.7


def test_robustness_enumeration():
    p=example(); b=solve(p); eps=.1
    # Perturb each feasible assignment adversarially against a certified label.
    feasible=[np.array(a) for a in product(range(3),repeat=4) if p.feasible(np.array(a))]
    for i in [0,1,3]:
        assert region_margin(p,b,i).certified(epsilon=eps)
        vals=[p.energy(a)+(eps if a[i]==b.labels[i] else -eps) for a in feasible]
        assert all(a[i]==b.labels[i] for a,v in zip(feasible,vals) if v<=min(vals)+1e-10)
    assert not region_margin(p,b,2).certified(epsilon=eps)
    assert perturbation_bound([[.1,.2],[.3,.4]],[.5],[.6,.7])==pytest.approx(2.4)
    assert missingness_penalty_bound(.4,.2,.6)==pytest.approx(math.log(2))


@pytest.mark.parametrize('bad', [dict(observed=[1,2]),dict(missing_rate=1.),dict(edges=[(0,0)]),dict(edges=[(0,1),(1,0)]),dict(edges=[(0,2)]),dict(edges=[(0,1)],weights=[-1]),dict(spatial=-1),dict(unary=[[0,np.nan],[0,1]])])
def test_invalid(bad):
    kwargs=dict(unary=[[0,1],[1,0]],observed=[1,0],missing_rate=.3);kwargs.update(bad)
    with pytest.raises(ValueError): Problem(**kwargs)


def test_helpers():
    u=unary_from_scores([[1000,-1000],[0,0]],[1,3],beta=2,temperature=1)
    assert np.isfinite(u).all() and u[0,0]==pytest.approx(0)
    assert u[1,0]==pytest.approx(1.5*math.log(2))
    assert len(grid_edges(2,3))==7
    with pytest.raises(ValueError): unary_from_scores([[0,1]],[0])
    with pytest.raises(ValueError): missingness_penalty_bound(.4,0,.6)
    with pytest.raises(ValueError): brute_force(example(),max_states=1)


def test_eight_regions_oracle():
    rng=np.random.default_rng(82)
    p=Problem(rng.random((8,3)),[1,0,0],.4,grid_edges(2,4),spatial=.4)
    assert solve(p).upper==pytest.approx(brute_force(p).upper)


def test_activation_cost_once_not_per_region():
    p=Problem(np.zeros((4,2)),[1,0],.4)
    assert p.energy(np.array([0,0,0,1]))==pytest.approx(-math.log(.4))
    assert p.energy(np.array([0,1,1,1]))==pytest.approx(-math.log(.4))


def test_full_observation_zero_rate():
    p=Problem([[0,1,0],[0,0,0],[0,0,0]],[1,1,0],0.)
    b=solve(p)
    assert b.optimal and set(b.labels)=={0,1}
    assert p.costs.tolist()==[0,0,0]
