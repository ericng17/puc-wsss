"""M3.3 development only. No diagnostic masks. Evaluate fixed config family."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from mire_engine.local_uni import scale_proto
from mire_engine.adaptive_uni import weighted_fuse
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.multiscale import replace_graph
from mire_engine.solver import solve
from mire_engine.evidence import pixel_mask
from mire_engine.uni_dense import unit,resize_grid
from tools.mire_m23_development import load_banks,sha
from tools.mire_m2_development import read_records
from tools.mire_m24_diagnostic import measure
from tools.mire_m33_export import dev_records,REV,WEIGHTS

CONFIGS={
    'S0_M23':(0.,False),
    'S1_local':(1.,False),
    'S2_mix25':(.25,False),
    'S2_mix50':(.5,False),
    'S2_mix75':(.75,False),
    'S3_nec_local':((.25,.75,.25,.25),False),
    'S4_mix50_graph':(.5,True),
}

def run(evidence,reference,uni,local=None,limit=100):
    assert 1<=limit<=100
    rows=dev_records(evidence)[:limit]; ids=[r['id'] for r in rows]; banks,lookup,_=load_banks(uni,evidence); bank=banks['clean4']
    configs=CONFIGS if local else {'S0_M23':CONFIGS['S0_M23']}
    if local:
        m=json.loads((local/'local_index.json').read_text()); assert m['partition']=='development' and m['uni_revision']==REV and m['uni_weights_sha256']==WEIGHTS and m['evidence_index_sha256']==sha(evidence/'evidence_index.json') and m['observed_sha256']==sha(evidence/'observed_val.json') and m['token_shape']==[28,28,1024]
        loc={r['id']:r for r in m['records']}; assert set(ids)<=set(loc) and len(loc)==len(m['records']) and set(loc)<=set(r['id'] for r in dev_records(evidence))
    pairs={n:[] for n in configs}; maps={n:[] for n in configs}; stats={n:Counter() for n in configs}; times={n:[] for n in configs}; t0=time.monotonic()
    predictions=[]
    for i,(k,y,d,gpath) in enumerate(read_records(evidence,reference)):
        if i>=limit: break
        assert k==ids[i]; p=uni/'tokens'/f'{k}.npz'; assert sha(p)==lookup[k]['sha256']
        with np.load(p,allow_pickle=False) as z: g=z['tokens']; assert g.shape==(14,14,1024)
        l=None
        if local:
            p=local/'tokens'/f'{k}.npz'; assert sha(p)==loc[k]['sha256'] and loc[k]['m1_sha256']==rows[i]['sha256']
            with np.load(p,allow_pickle=False) as z: l=z['tokens']; assert l.shape==(28,28,1024) and l.dtype==np.float16 and np.isfinite(l).all()
        pred={}; raw={}
        for name,(alpha,graph) in configs.items():
            t=time.monotonic(); proto=scale_proto(g,l,bank,d['cam'].shape[1:],alpha); cam=weighted_fuse(d['cam'],proto,(2,1,2,2)); reg=regionize(cam,d['features'],d['rgb'],'grid8'); p,_=build_problem(reg,y,d['prob'],beta=32,spatial=.5,probability=.15)
            if graph: p=replace_graph(p,reg,unit(.5*unit(g)+.5*unit(resize_grid(l,(14,14)))),mix=.5,long_fraction=0.)
            b=solve(p,time_limit=2); stats[name][b.status]+=1
            if not b.optimal: raise RuntimeError(f'nonoptimal base {name} {k}: {b.status}')
            raw[name]=pixel_mask(b.labels,reg.ids); pred[name]=refine_pixels(cam,reg,b.labels); times[name].append(time.monotonic()-t)
        predictions.append((y,gpath,pred,raw))
        if (i+1)%10==0: print('M33 development',i+1,round(time.monotonic()-t0,1),flush=True)
    # All candidate predictions fixed before opening GT.
    for y,gpath,pred,raw in predictions:
        gt=np.asarray(Image.open(gpath)); assert gt.shape==(224,224) and np.isin(gt,[0,1,2,3,4]).all()
        for n in configs: pairs[n].append((pred[n],gt,y)); maps[n].append((raw[n],gt,y))
    methods={n:dict(measure(pairs[n]),region_map=measure(maps[n]),status=dict(stats[n]),total_s=float(sum(times[n]))) for n in configs}
    base=methods['S0_M23']['miou']; best=max(configs,key=lambda n:methods[n]['miou']);
    return dict(partition='development',n=len(ids),ids=ids,configs=configs,methods=methods,best_development=best,delta_miou=methods[best]['miou']-base,baseline_miou=base,goal_miou=.8,goal_reached=methods[best]['miou']>=.8,elapsed_s=time.monotonic()-t0,warning='Development ranking only. Do not select using diagnostic/test. Dense refinement is not certified.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); [p.add_argument('--'+k,type=Path,required=True) for k in ('evidence','reference','uni','out')]; p.add_argument('--local',type=Path); p.add_argument('--limit',type=int,default=100); a=p.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(run(a.evidence,a.reference,a.uni,a.local,a.limit),indent=2,allow_nan=False))
