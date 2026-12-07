"""Run from repo root: python -m tools.verify_mire_m0_cpu [--benchmark]."""
import argparse
import json
import platform
from time import perf_counter
import numpy as np
import scipy
from mire_engine import (Problem, solve, brute_force, class_gap, region_margin,
                         selective_mask, grid_edges, unary_from_scores)


def example_report():
    p=Problem([[0,2.4,2.6],[.1,1.7,1.8],[2.1,1.4,0],[2.3,0,1.2]],
              [1,1,0],.4,[(0,1),(1,2),(2,3)],[.3]*3)
    b=solve(p); ref=brute_force(p); a=solve(p,presence=(2,0)); g=class_gap(p,2)
    margins=[region_margin(p,b,i) for i in range(4)]
    assert b.optimal and abs(b.upper-ref.upper)<1e-7
    assert abs(g.estimate-.1837092681258452)<1e-7
    return dict(energy_absent=a.upper,energy_present=b.upper,labels=b.labels.tolist(),
                class_gap=g.estimate,region_margins=[m.estimate for m in margins],
                mask_delta_03=selective_mask(p,b,margins,{2:g},delta=.3).tolist(),
                mask_delta_01=selective_mask(p,b,margins,{2:g},delta=.1).tolist())


def benchmark():
    results=[]
    for h,w in [(8,8),(8,16),(16,16)]:
        n=h*w; rng=np.random.default_rng(11+n)
        # Synthetic unary scores, not extracted histopathology CAMs.
        rr,cc=np.indices((h,w)); labels=((rr>=h//2)*2+(cc>=w//2)).ravel()
        scores=rng.normal(0,.7,(n,4)); scores[np.arange(n),labels]+=2.5
        edges=grid_edges(h,w)
        edge_weights=np.full(len(edges),1/max(1,len(edges)))
        p=Problem(unary_from_scores(scores,np.ones(n),beta=16),[1,0,0,1],.3,edges,edge_weights,spatial=.5)
        t=perf_counter(); b=solve(p,time_limit=1.); base_sec=perf_counter()-t
        t=perf_counter(); lp=solve(p,relax=True,time_limit=1.); lp_sec=perf_counter()-t
        # Exactly eight predetermined regions, not full-image certification.
        ids=np.linspace(0,n-1,8,dtype=int); counts={}; times=[]
        if b.feasible:
            for i in ids:
                t=perf_counter(); g=region_margin(p,b,int(i),relax=True,time_limit=1.); times.append(perf_counter()-t)
                key='certified' if g.certified(.01) else g.status+'_not_certified'
                counts[key]=counts.get(key,0)+1
        results.append(dict(regions=n,edges=len(edges),base_status=b.status,base_optimal=b.optimal,
                            base_seconds=round(base_sec,4),base_upper=b.upper if b.feasible else None,
                            base_lower=b.lower if np.isfinite(b.lower) else None,lp_seconds=round(lp_sec,4),
                            lp_lower=lp.lower if np.isfinite(lp.lower) else None,checked_regions=len(times),
                            lp_checks=counts,median_check_seconds=round(float(np.median(times)),4) if times else None,
                            total_check_seconds=round(sum(times),4)))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--benchmark',action='store_true'); args=parser.parse_args()
    out=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,example=example_report())
    if args.benchmark: out['synthetic_benchmark']=benchmark()
    print(json.dumps(out,indent=2,allow_nan=False))
