"""M3.4 CPU development ablation. Train anchors only; diagnostic untouched."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from mire_engine.discriminative_uni import fit_discriminative
from mire_engine.adaptive_uni import anchor_groups,weighted_fuse
from mire_engine.uni_dense import prototype_scores,resize_grid
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.evidence import pixel_mask
from mire_engine.solver import solve
from tools.mire_m23_development import load_banks,sha
from tools.mire_m2_development import read_records
from tools.mire_m24_diagnostic import measure
from tools.mire_m33_export import dev_records
# Fixed before evaluation. (ridge penalty, mix, pairwise edges)
CONFIGS={
    'D0_M23':(.02,0.,()),
    'D1_ridge25':(.02,.25,()), 'D2_ridge50':(.02,.5,()), 'D3_ridge100':(.02,1.,()),
    'D4_ridge_strong50':(.1,.5,()),
    'D5_TE_TAS':(.02,.5,((0,3),)), 'D6_NEC_TAS':(.02,.5,((1,3),)),
    'D7_both_pairs':(.02,.5,((0,3),(1,3))),
}

def run(evidence,reference,uni,limit=100):
    assert 1<=limit<=100
    start=time.monotonic(); rows=dev_records(evidence)[:limit]; ids=[r['id'] for r in rows]; banks,lookup,_=load_banks(uni,evidence); bank=banks['clean4']
    with np.load(uni/'train_anchors.npz',allow_pickle=False) as z: f,y=z['features'],z['labels']
    index=json.loads((uni/'train_anchor_index.json').read_text()); groups=anchor_groups(index['records'],y); assert not set(groups)&set(ids)
    models={r:fit_discriminative(f,y,groups,bank,reg=r) for r in (.02,.1)}
    preds=[]; status={n:Counter() for n in CONFIGS}; times={n:0. for n in CONFIGS}
    for i,(k,y,d,gpath) in enumerate(read_records(evidence,reference)):
        if i>=limit: break
        assert k==ids[i]; p=uni/'tokens'/f'{k}.npz'; assert sha(p)==lookup[k]['sha256']
        with np.load(p,allow_pickle=False) as z: t=z['tokens']; assert t.shape==(14,14,1024) and t.dtype==np.float16 and np.isfinite(t).all()
        base=prototype_scores(t,bank); disc={r:model.scores(t) for r,model in models.items()}; pred={}; raw={}
        for n,(r,mix,edges) in CONFIGS.items():
            tick=time.monotonic(); s=models[r].pair_update(t,base,edges,mix) if edges else ((1-mix)*base+mix*disc[r]).astype(np.float32)
            proto=resize_grid(s,d['cam'].shape[1:]).transpose(2,0,1); cam=weighted_fuse(d['cam'],proto,(2,1,2,2)); reg=regionize(cam,d['features'],d['rgb'],'grid8'); p,_=build_problem(reg,y,d['prob'],beta=32,spatial=.5,probability=.15)
            res=solve(p,time_limit=2); status[n][res.status]+=1
            if not res.optimal: raise RuntimeError(f'{k} {n}: {res.status}')
            raw[n]=pixel_mask(res.labels,reg.ids); pred[n]=refine_pixels(cam,reg,res.labels); times[n]+=time.monotonic()-tick
        preds.append((y,gpath,pred,raw))
        if (i+1)%20==0: print('M34',i+1,round(time.monotonic()-start,2),flush=True)
    pairs={n:[] for n in CONFIGS}; maps={n:[] for n in CONFIGS}
    # No reference pixels accessed before all candidate predictions are fixed.
    for y,gpath,pred,raw in preds:
        gt=np.asarray(Image.open(gpath)); assert gt.shape==(224,224) and np.isin(gt,[0,1,2,3,4]).all()
        for n in CONFIGS: pairs[n].append((pred[n],gt,y)); maps[n].append((raw[n],gt,y))
    methods={n:dict(measure(pairs[n]),region_map=measure(maps[n]),status=dict(status[n]),total_s=times[n]) for n in CONFIGS}
    best=max(CONFIGS,key=lambda n:methods[n]['miou']); base=methods['D0_M23']['miou']
    return dict(partition='development',n=len(ids),ids=ids,configs=CONFIGS,methods=methods,best_development=best,baseline_miou=base,delta_miou=methods[best]['miou']-base,elapsed_s=time.monotonic()-start,train_anchors_sha256=sha(uni/'train_anchors.npz'),uni_index_sha256=sha(uni/'uni_index.json'),warning='Development only; weak anchor labels may be noisy. Dense refinement is not certified.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); [p.add_argument('--'+k,type=Path,required=True) for k in ('evidence','reference','uni','out')]; p.add_argument('--limit',type=int,default=100); a=p.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(run(a.evidence,a.reference,a.uni,a.limit),indent=2,allow_nan=False))
