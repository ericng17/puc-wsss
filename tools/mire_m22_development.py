"""M22 ablation on existing 100 dev patches. No access to diagnostic-200 reference."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from mire_engine.uni_dense import fuse,resize_grid,prototype_scores,CLASSES
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.solver import solve,Problem
from tools.mire_m2_development import metrics,read_records

CONFIGS={
    'M2_control':(0.,False,'grid8'), 'UNI_edges_only':(0.,True,'grid8'),
    'UNI_proto_05':(.5,False,'grid8'),'UNI_proto_1':(1.,False,'grid8'),'UNI_proto_2':(2.,False,'grid8'),
    'UNI_proto_05_edges':(.5,True,'grid8'),'UNI_proto_1_edges':(1.,True,'grid8'),'UNI_proto_2_edges':(2.,True,'grid8'),
    'M2_grid16':(0.,False,'grid16'),'UNI_proto_1_edges_grid16':(1.,True,'grid16'),
}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def no_label_cost(problem):
    # Remove costs only for unobserved classes; r=1 with y=1 is impossible.
    rates=np.where(problem.observed==1,problem.missing_rate,1.)
    return Problem(problem.unary,problem.observed,rates,problem.edges,problem.weights,problem.spatial)

def evaluate(evidence,reference,uni):
    meta=json.loads((uni/'uni_index.json').read_text()); index=json.loads((evidence/'evidence_index.json').read_text()); assert meta['teacher_sha256']==index['checkpoint_sha256'] and meta['token_shape']==[14,14,1024] and meta['uni_revision']=='b55a5ec6cade1a39edfe6534189a9b8ca7a022f0'
    assert meta['manifest_sha256']=='c92ca2a20c1695371a8c4fdf894011875d92c4d69bf47cdaf39b552d378012cb'
    lookup={r['id']:r for r in meta['records']}; assert len(lookup)==len(meta['records'])==300
    assert {r['id']:r['sha256'] for r in index['records']}=={k:r['m1_sha256'] for k,r in lookup.items()}
    assert sha(uni/'prototype_bank.npz')==meta['bank_sha256']
    with np.load(uni/'prototype_bank.npz',allow_pickle=False) as v:
        bank=v['bank']; assert tuple(v['class_names'])==CLASSES and bank.shape==(4,4,1024)
    start=time.monotonic(); pairs={}; statuses={n:{} for n in CONFIGS}; times={n:[] for n in CONFIGS}
    for i,(k,y,d,gtpath) in enumerate(read_records(evidence,reference)):
        p=uni/'tokens'/f'{k}.npz'; assert sha(p)==lookup[k]['sha256']
        with np.load(p,allow_pickle=False) as v: tokens=v['tokens']; assert tokens.shape==(14,14,1024) and tokens.dtype==np.float16 and np.isfinite(tokens).all()
        gate=d['prob']>.2
        if not gate.any(): gate[d['prob'].argmax()]=True
        pred={'B11':(d['cam']*gate[:,None,None]).argmax(0).astype(np.uint8),'B11_observed_union':np.where((gate|(y==1))[:,None,None],d['cam'],-np.inf).argmax(0).astype(np.uint8)}
        proto=resize_grid(prototype_scores(tokens,bank),d['cam'].shape[1:]).transpose(2,0,1)
        uf=resize_grid(tokens,(16,16)); cams={w:d['cam']+w*proto for w in {c[0] for c in CONFIGS.values()}}
        for name,(w,edges,part) in CONFIGS.items():
            t=time.monotonic(); cam=cams[w]; reg=regionize(cam,uf if edges else d['features'],d['rgb'],part); pr,_=build_problem(reg,y,d['prob'],beta=32,spatial=.5,probability=.15)
            res=solve(pr,time_limit=2); status='optimal' if res.optimal else res.status; statuses[name][status]=statuses[name].get(status,0)+1
            pred[name]=refine_pixels(cam,reg,res.labels) if res.feasible else np.full(reg.ids.shape,255,np.uint8); times[name].append(time.monotonic()-t)
            if name in ('M2_control','UNI_proto_1_edges','UNI_proto_2'):
                # Same evidence + constraints, no missing label activation cost. Paired control.
                alt=solve(no_label_cost(pr),time_limit=2)
                pred[name+'_no_label_cost']=refine_pixels(cam,reg,alt.labels) if alt.feasible else np.full(reg.ids.shape,255,np.uint8)
        gt=np.asarray(Image.open(gtpath)); assert gt.shape==d['cam'].shape[1:] and np.isin(gt,[0,1,2,3,4]).all()
        for n,m in pred.items(): pairs.setdefault(n,[]).append((m,gt,y))
        if (i+1)%20==0: print('M22 development',i+1,round(time.monotonic()-start,1),flush=True)
    out={n:metrics(v) for n,v in pairs.items()}
    for n in CONFIGS: out[n].update(status=statuses[n],median_s=float(np.median(times[n])),p95_s=float(np.percentile(times[n],95)))
    return dict(partition='development',n=100,uni_index_sha256=sha(uni/'uni_index.json'),configurations=CONFIGS,methods=out,elapsed_s=time.monotonic()-start)
if __name__=='__main__':
    ap=argparse.ArgumentParser();
    for key in ('evidence','reference','uni','out'): ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(evaluate(a.evidence,a.reference,a.uni),indent=2,allow_nan=False))
