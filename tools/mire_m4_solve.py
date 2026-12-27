"""CPU-only offline solver; outputs 5 masks per patch, including matched controls."""
import argparse,json,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from tools.mire_m4_io import *
from tools.mire_m4_core import infer

def one(task):
    key,src,dst,entry,y=task; p=src/'patches'/f'{key}.npz'; assert sha(p)==entry['sha256']
    with np.load(p,allow_pickle=False) as z: q={k:z[k] for k in z.files}
    assert np.array_equal(q['observed'],y); t=time.monotonic(); masks,counts=infer(q)
    stats={n:np.bincount(m.ravel(),minlength=256)[[0,1,2,3,255]].tolist() for n,m in masks.items()}
    for n,m in masks.items(): assert m.shape==(224,224) and np.isin(m,[0,1,2,3,255]).all()
    path=dst/'patches'/f'{key}.npz'; atomic_npz(path,**masks)
    return key,dict(image_id=entry['image_id'],evidence_sha256=entry['sha256'],sha256=sha(path),counts=stats,certificates=counts,seconds=time.monotonic()-t)

def run(a):
    source=json.loads((a.evidence/'index.json').read_text()); meta=source['config']; assert meta['split']=='training' and meta['checkpoint_sha256']==BCE_SHA and meta['manifest_sha256']==MAN_SHA and meta['uni_weights_sha256']==UNI_SHA
    rows={key_for(n):(n,y) for n,y in manifest(a.manifest)}; records=source['records']; assert set(records)<=set(rows) and all(rows[k][0]==r['image_id'] for k,r in records.items())
    if len(records)!=16678 and not a.allow_partial: raise ValueError('Incomplete evidence: use --allow-partial for pilot/resume')
    assert a.evidence.resolve()!=a.out.resolve(); cfg=dict(schema=1,source=meta,rate=.3,delta=.002,tau=.05,fallback='lp_milp',masks=['cam','union','dense','region','agreement'],core_sha256=sha(Path(__file__).with_name('mire_m4_core.py')))
    idx,done=open_run(a.out,cfg); assert set(done)<=set(records) and all(done[k]['evidence_sha256']==records[k]['sha256'] for k in done)
    todo=[(k,a.evidence,a.out,records[k],rows[k][1]) for k in sorted(records) if k not in done]; todo=todo[:a.limit] if a.limit else todo; t=time.monotonic()
    # Spawn rather than fork native HiGHS state. Small batches limit wasted work.
    pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn')) if a.workers>1 else None
    try:
        for i in range(0,len(todo),32):
            if a.seconds and time.monotonic()-t>=a.seconds: break
            for k,r in (pool.map(one,todo[i:i+32]) if pool else map(one,todo[i:i+32])): done[k]=r
            atomic_json(idx,dict(config=cfg,records=done)); print(f'Solve {len(done)}/{len(records)} | {time.monotonic()-t:.1f}s',flush=True)
    finally:
        if pool: pool.shutdown()
    totals={n:np.zeros(5,np.int64) for n in cfg['masks']}; routes=Counter()
    for row in done.values():
        routes.update(row['certificates'])
        for n,v in row['counts'].items(): totals[n]+=v
    summary=dict(n=len(done),expected=16678,complete=len(done)==16678,counts={n:v.tolist() for n,v in totals.items()},coverage={n:float(v[:4].sum()/v.sum()) if v.sum() else None for n,v in totals.items()},certificate_routes=dict(routes),note='All pixels including background unknown; no GT metrics. Region MAP certificate only; dense heuristic; agreement is subset matching certified region label.')
    atomic_json(a.out/'summary.json',summary); print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); [p.add_argument('--'+k,type=Path,required=True) for k in ('evidence','manifest','out')]; p.add_argument('--workers',type=int,default=1); p.add_argument('--limit',type=int,default=0); p.add_argument('--seconds',type=float,default=0); p.add_argument('--allow-partial',action='store_true'); run(p.parse_args())
