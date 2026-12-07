"""Development-only. Reference masks used only for evaluation after inference."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from mire_engine.refinement import regionize,build_problem
from mire_engine.solver import Problem,solve,region_margin,class_gap
from mire_engine.evidence import pixel_mask

CONFIGS={
    'grid8_b16':('grid8',dict(beta=16)), 'grid8_b32':('grid8',dict(beta=32)), 'grid8_b64':('grid8',dict(beta=64)),
    'grid16_b32':('grid16',dict(beta=32)), 'grid16_b64':('grid16',dict(beta=64)),
    'slic64_b32':('slic64',dict(beta=32)), 'slic128_b32':('slic128',dict(beta=32)),
    'grid8_b32_nospatial':('grid8',dict(beta=32,spatial=0)), 'grid8_b32_color':('grid8',dict(beta=32,color=True)),
    'grid8_b32_prob005':('grid8',dict(beta=32,probability=.05)), 'grid8_b32_prob015':('grid8',dict(beta=32,probability=.15)),
    'grid8_b32_proto':('grid8',dict(beta=32,prototype=.15)), 'grid16_b32_prob005':('grid16',dict(beta=32,probability=.05)),
    'slic128_b32_color_prob':('slic128',dict(beta=32,color=True,probability=.05)), 'grid8_logcam_b8':('grid8',dict(beta=8,mode='logcam')),
}
BASE=('B11','B2_grid8','B3_grid8','B4_grid8')

def metrics(pairs):
    h=np.zeros((4,5),np.int64); tp=np.zeros(4,int); fp=tp.copy(); fn=tp.copy(); validn=0; kept=0; wrong=0
    for pred,gt,y in pairs:
        valid=gt<4; pi=pred[valid]; gi=gt[valid].astype(int); pi=np.where(pi==255,4,pi).astype(int)
        h+=np.bincount(5*gi+pi,minlength=20).reshape(4,5)
        validn+=len(gi); kept+=(pi<4).sum(); wrong+=((pi<4)&(pi!=gi)).sum()
        z=np.array([(pred==c).any() for c in range(4)]); truth=np.array([(gt==c).any() for c in range(4)]); missing=y==0
        tp+=missing&truth&z; fp+=missing&~truth&z; fn+=missing&truth&~z
    a=np.diag(h[:,:4]); denom=h.sum(1)+h[:,:4].sum(0)-a; dk=h[:,:4].sum(1)+h[:,:4].sum(0)-a
    def div(a,b): return float(a/b) if b else None
    def miou(a,b): return float(np.mean(a[b>0]/b[b>0])) if (b>0).any() else None
    T,F,N=map(int,[tp.sum(),fp.sum(),fn.sum()]); return dict(miou=miou(a,denom),kept_miou=miou(a,dk),class_iou=[div(x,y) for x,y in zip(a,denom)],precision=div(T,T+F),recall=div(T,T+N),f1=div(2*T,2*T+F+N),tp=T,fp=F,fn=N,per_class=dict(tp=tp.tolist(),fp=fp.tolist(),fn=fn.tolist()),coverage=div(kept,validn),risk=div(wrong,kept),confusion=h.tolist())

def read_records(evidence,ref):
    obs=json.loads((evidence/'observed_val.json').read_text()); index=json.loads((evidence/'evidence_index.json').read_text()); assert obs['nominal_missing_rate']==.3
    assert index['split']=='val' and index['class_names']==['TE','NEC','LYM','TAS']
    hashes={r['id']:r['sha256'] for r in index['records']}; rows=sorted([r for r in obs['records'] if r['partition']=='development'],key=lambda r:r['id']); assert len(rows)==100 and len({r['id'] for r in rows})==100
    for r in rows:
        k=r['id']; path=evidence/'patches'/f'{k}.npz'; assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[k]
        with np.load(path,allow_pickle=False) as data: d={n:data[n] for n in ('cam','features','prob','rgb')}
        yield k,np.array(r['observed']),d,ref/'masks'/f'{k}.png'

def sweep(evidence,ref):
    start=time.monotonic(); pairs={n:[] for n in (*BASE,*CONFIGS)}; stats={n:[] for n in CONFIGS}; statuses={n:{} for n in CONFIGS}; region_counts={n:[] for n in CONFIGS}
    for i,(k,y,d,gtpath) in enumerate(read_records(evidence,ref)):
        g={p:regionize(d['cam'],d['features'],d['rgb'],p) for p in sorted({x[0] for x in CONFIGS.values()})}; q=g['grid8']; gate=d['prob']>.2
        if not gate.any(): gate[d['prob'].argmax()]=True
        pred={'B11':(d['cam']*gate[:,None,None]).argmax(0).astype('uint8'),'B2_grid8':pixel_mask(q.scores.argmax(1),q.ids)}
        p,_=build_problem(q,y,d['prob'],beta=32)
        for n,pr in [('B3_grid8',Problem(p.unary,np.zeros(4,int),1.,p.edges,p.weights,p.spatial)),('B4_grid8',Problem(p.unary,y,np.where(y==1,.3,1.),p.edges,p.weights,p.spatial))]:
            res=solve(pr,time_limit=2); pred[n]=pixel_mask(res.labels,q.ids) if res.feasible else np.full(q.ids.shape,255,np.uint8)
        for n,(part,kw) in CONFIGS.items():
            reg=g[part]; pr,_=build_problem(reg,y,d['prob'],**kw); t=time.monotonic(); res=solve(pr,time_limit=2); stats[n].append(time.monotonic()-t); status='optimal' if res.optimal else res.status; statuses[n][status]=statuses[n].get(status,0)+1; region_counts[n].append(pr.shape[0]); pred[n]=pixel_mask(res.labels,reg.ids) if res.feasible else np.full(reg.ids.shape,255,np.uint8)
        gt=np.asarray(Image.open(gtpath)); assert gt.shape==q.ids.shape and np.isin(gt,[0,1,2,3,4]).all()
        for n,mask in pred.items(): pairs[n].append((mask,gt,y))
        if (i+1)%20==0: print('sweep',i+1,round(time.monotonic()-start,2),flush=True)
    out={n:metrics(v) for n,v in pairs.items()}
    for n in CONFIGS: out[n].update(status=statuses[n],median_s=float(np.median(stats[n])),p95_s=float(np.percentile(stats[n],95)),mean_regions=float(np.mean(region_counts[n])))
    return dict(partition='development',n=100,configurations=CONFIGS,elapsed_s=time.monotonic()-start,methods=out)


def selective(evidence,ref,config,limit=20):
    start=time.monotonic(); rows=[]; counts={'base_optimal':0,'region_compared':0,'region_unresolved':0,'region_forced':0}; part,kw=CONFIGS[config]
    for i,(k,y,d,gtpath) in enumerate(read_records(evidence,ref)):
        if i>=limit: break
        reg=regionize(d['cam'],d['features'],d['rgb'],part); p,s=build_problem(reg,y,d['prob'],**kw); base=solve(p,time_limit=2)
        if not base.optimal: raise RuntimeError(f'nonoptimal base {k}')
        counts['base_optimal']+=1; gaps=[region_margin(p,base,j,time_limit=1) for j in range(p.shape[0])]; cls={int(c):class_gap(p,int(c),time_limit=1) for c in np.flatnonzero((y==0)&np.isin(np.arange(4),base.labels))}
        score=np.array([g.lower if g.status=='compared' and np.isfinite(g.lower) and g.lower>0 else -np.inf for g in gaps]); counts['region_compared']+=sum(g.status=='compared' for g in gaps); counts['region_unresolved']+=sum(g.status=='unresolved' for g in gaps); counts['region_forced']+=sum(g.status=='constraint_forced' for g in gaps)
        prob=np.exp(s-s.max(1,keepdims=True)); prob/=prob.sum(1,keepdims=True); conf=prob[np.arange(len(base.labels)),base.labels]
        gt=np.asarray(Image.open(gtpath)); rows.append((k,y,reg,base.labels,score,conf,cls,gt)); print('margins',i+1,round(time.monotonic()-start,2),flush=True)
    # Match whole-image area (observable); report valid tissue coverage separately.
    def choose(which,target):
        ranked=[]; total=sum(r[2].areas.sum() for r in rows)
        for i,r in enumerate(rows):
            for j,v in enumerate(r[which]):
                if np.isfinite(v): ranked.append((-v,i,j,r[2].areas[j]))
        ranked.sort(); chosen=[np.zeros(len(r[3]),bool) for r in rows]; mass=0
        for _,i,j,a in ranked:
            if mass>=target*total: break
            chosen[i][j]=True; mass+=a
        return chosen,float(mass/total)
    def evaluate(keep): return metrics([(pixel_mask(np.where(m,r[3],255),r[2].ids),r[7],r[1]) for m,r in zip(keep,rows)])
    base=evaluate([np.ones(len(r[3]),bool) for r in rows]); out=[]
    for target in (.5,.7,.9):
        mm,mc=choose(4,target); cf,cc=choose(5,mc); out.append(dict(target=target,margin_area_coverage=mc,confidence_area_coverage=cc,margin=evaluate(mm),confidence=evaluate(cf)))
    robust=[]
    for r in rows:
        keep=(r[4]>.002)
        for j,c in enumerate(r[3]):
            if r[1][c]==0 and (int(c) not in r[6] or not r[6][int(c)].certified(.05)): keep[j]=False
        robust.append(keep)
    return dict(config=config,partition='development_sorted_id_subset',n=len(rows),ids=[r[0] for r in rows],counts=counts,elapsed_s=time.monotonic()-start,base=base,comparisons=out,margin_plus_class_gate=evaluate(robust))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--evidence',type=Path,required=True); ap.add_argument('--reference',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--margins',choices=CONFIGS); ap.add_argument('--limit',type=int,default=20); a=ap.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True)
    result=selective(a.evidence,a.reference,a.margins,a.limit) if a.margins else sweep(a.evidence,a.reference); a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
