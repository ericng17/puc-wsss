"""M3 development-only pooled context sweep and certificate benchmark."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from mire_engine.adaptive_uni import weighted_fuse
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.multiscale import context_proto,replace_graph
from mire_engine.solver import solve,selective_mask,region_margin,class_gap
from mire_engine.fast_certificates import certify
from mire_engine.evidence import pixel_mask
from tools.mire_m23_development import load_banks,sha
from tools.mire_m2_development import read_records
from tools.mire_m24_diagnostic import measure
CONFIGS={'M23':(0.,0.,0.),'local_context_graph':(0.,.5,0.),'two_hop_graph':(0.,.5,.25),'context_unary_025':(.25,0.,0.),'context_unary_050':(.5,0.,0.),'context_combined':(.25,.5,.25)}
def run(evidence,reference,uni,mode='sweep',limit=100,start=0):
    banks,lookup,_=load_banks(uni,evidence); bank=banks['clean4']; t0=time.monotonic(); pairs={}; counts={}; times={}; mismatch=Counter(); ids=[]
    def log(name,mask,gt,y,t,st):
        pairs.setdefault(name,[]).append((mask,gt,y)); times.setdefault(name,[]).append(t); counts.setdefault(name,Counter()).update(st)
    for i,(k,y,d,gpath) in enumerate(read_records(evidence,reference)):
        if i<start: continue
        if i>=start+limit: break
        path=uni/'tokens'/f'{k}.npz'; assert sha(path)==lookup[k]['sha256']; ids.append(k)
        with np.load(path,allow_pickle=False) as z: tok=z['tokens']
        gt=np.asarray(Image.open(gpath)); assert gt.shape==d['cam'].shape[1:] and np.isin(gt,[0,1,2,3,4]).all()
        for name,(ctx,mix,long) in (CONFIGS.items() if mode=='sweep' else [('M23',CONFIGS['M23'])]):
            t=time.monotonic(); cam=weighted_fuse(d['cam'],context_proto(tok,bank,d['cam'].shape[1:],ctx),(2,1,2,2)); reg=regionize(cam,d['features'],d['rgb'],'grid8'); p,s=build_problem(reg,y,d['prob'],beta=32,spatial=.5,probability=.15)
            if mix or long: p=replace_graph(p,reg,tok,mix=mix,long_fraction=long)
            b=solve(p,time_limit=2); assert b.optimal; pred=refine_pixels(cam,reg,b.labels)
            log(name,pred,gt,y,time.monotonic()-t,{b.status:1})
        if mode=='cert':
            decisions={}; class_decisions={}
            for f in ('none','lp','milp','lp_milp','exact'):
                t=time.monotonic()
                if f=='exact':
                    rg=[region_margin(p,b,j,time_limit=1) for j in range(64)]; cg={int(c):class_gap(p,int(c),time_limit=1) for c in np.unique(b.labels) if not y[c]}; st=Counter(g.status for g in rg); st['alternative_calls']=64+2*len(cg)
                else: rg,cg,st,_=certify(p,b,fallback=f,time_limit=1)
                a=selective_mask(p,b,rg,cg,delta=.002,tau=.05); elapsed=time.monotonic()-t
                decisions[f]=np.array([g.certified(.002) for g in rg]); class_decisions[f]={c:g.certified(.05) for c,g in cg.items()}; log(f,pixel_mask(a,reg.ids),gt,y,elapsed,st)
            for f in ('none','lp','milp','lp_milp'):
                mismatch[f+'_region_false_positive']+=int(np.sum(decisions[f]&~decisions['exact'])); mismatch[f+'_region_missed']+=int(np.sum(~decisions[f]&decisions['exact'])); mismatch[f+'_class_false_positive']+=sum(v and not class_decisions['exact'][c] for c,v in class_decisions[f].items()); mismatch[f+'_class_missed']+=sum(not v and class_decisions['exact'][c] for c,v in class_decisions[f].items())
            assert not any(v for k,v in mismatch.items() if k.endswith('false_positive'))
        if (i+1)%10==0: print(mode,i+1,round(time.monotonic()-t0,1),flush=True)
    return dict(partition='development',mode=mode,ids=ids,n=len(ids),configs=CONFIGS,thresholds=dict(delta=.002,tau=.05),methods={n:dict(measure(v),status=dict(counts[n]),median_s=float(np.median(times[n])),p95_s=float(np.percentile(times[n],95)),total_s=float(sum(times[n])),per_patch_s=times[n]) for n,v in pairs.items()},decision_mismatch=dict(mismatch),elapsed_s=time.monotonic()-t0)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); [ap.add_argument('--'+k,type=Path,required=True) for k in ('evidence','reference','uni','out')]; ap.add_argument('--mode',choices=['sweep','cert'],default='sweep'); ap.add_argument('--limit',type=int,default=100); ap.add_argument('--start',type=int,default=0); a=ap.parse_args(); assert 0<=a.start<100 and 1<=a.limit<=100-a.start; a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(run(a.evidence,a.reference,a.uni,a.mode,a.limit,a.start),indent=2,allow_nan=False))
