"""CPU-only feasibility pilot. Does not open diagnostic reference masks."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
from mire_engine.evidence import grid_problem
from mire_engine.solver import solve, class_gap, region_margin

def main():
    p=argparse.ArgumentParser(); p.add_argument('--evidence',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--limit',type=int,default=10); p.add_argument('--grid',type=int,choices=[8,16],default=8); p.add_argument('--time-limit',type=float,default=1.); p.add_argument('--region-checks',type=int,default=8); a=p.parse_args()
    if a.limit<1 or a.region_checks<0 or a.time_limit<=0: p.error('invalid budget')
    e=a.evidence; idx=json.loads((e/'evidence_index.json').read_text()); obs=json.loads((e/'observed_val.json').read_text()); assert idx['split']=='val' and idx['class_names']==['TE','NEC','LYM','TAS']; assert json.loads((e/'replay.json').read_text())['within_tolerance']; rate=obs['nominal_missing_rate']; y={r['id']:r['observed'] for r in obs['records'] if r['partition']=='development'}
    out=[]; start=time.monotonic()
    for r in sorted(idx['records'],key=lambda r:r['id']):
        k=r['id'];
        if k not in y: continue
        path=e/'patches'/f'{k}.npz'; assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        with np.load(path,allow_pickle=False) as v: problem,regions,scores=grid_problem(v['cam'],v['features'],y[k],rate,size=a.grid)
        t=time.monotonic(); base=solve(problem,time_limit=a.time_limit); row=dict(id=k,status=base.status,optimal=base.optimal,feasible=base.feasible)
        if base.feasible:
            present=np.bincount(base.labels,minlength=4)>0; gaps={c:class_gap(problem,int(c),time_limit=a.time_limit) for c in np.flatnonzero(np.asarray(y[k])==0)}
            # Pick lowest unary margin regions, only this subset is checked.
            margins=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]; checked=np.argsort(margins)[:a.region_checks]; rg=[region_margin(problem,base,int(i),relax=True,time_limit=a.time_limit) for i in checked]
            row.update(presence=present.astype(int).tolist(),energy=base.upper,lower=base.lower if np.isfinite(base.lower) else None,certified_missing=[int(c) for c,g in gaps.items() if g.certified()],checked_regions=len(checked),certified_regions=sum(g.certified() for g in rg))
        row['elapsed_seconds']=time.monotonic()-t; out.append(row); print(row,flush=True)
        if len(out)>=a.limit: break
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(dict(settings=dict(grid=a.grid,beta=4,temperature=1,spatial=.5,sigma=1,missing_rate=rate,per_solve_seconds=a.time_limit,region_checks=a.region_checks),elapsed_seconds=time.monotonic()-start,records=out),indent=2,allow_nan=False))
if __name__=='__main__': main()
