"""Compare confidence and MILP min-marginal on identical MAP masks (development only)."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from tools.mire_m23_development import load_banks,sha,predict,CONFIGS
from tools.mire_m2_development import read_records,metrics
from mire_engine.uni_dense import prototype_scores,resize_grid
from mire_engine.solver import region_margin,class_gap
from mire_engine.evidence import pixel_mask

def select(rows,field,target):
    # Equal observable whole-image coverage, not GT-informed filtering.
    ranked=[]; total=sum(r['reg'].areas.sum() for r in rows); masks=[np.zeros(len(r['labels']),bool) for r in rows]
    for i,r in enumerate(rows):
        for j,v in enumerate(r[field]):
            if np.isfinite(v): ranked.append((-v,i,j,r['reg'].areas[j]))
    ranked.sort(); mass=0
    for _,i,j,area in ranked:
        if mass>=target*total: break
        masks[i][j]=True; mass+=area
    return masks,float(mass/total)

def assess(rows,masks):
    return metrics([(pixel_mask(np.where(m,r['labels'],255),r['reg'].ids),r['gt'],r['y']) for r,m in zip(rows,masks)])

def run(evidence,reference,uni,config,limit):
    banks,lookup,_=load_banks(uni,evidence); b,w,part=CONFIGS[config]; rows=[]; start=time.monotonic(); counts={}; cls_counts={}; ms=[]
    for i,(k,y,d,gtpath) in enumerate(read_records(evidence,reference)):
        if i>=limit: break
        path=uni/'tokens'/f'{k}.npz'; assert sha(path)==lookup[k]['sha256']
        with np.load(path,allow_pickle=False) as z: tokens=z['tokens']
        proto=resize_grid(prototype_scores(tokens,banks[b]),d['cam'].shape[1:]).transpose(2,0,1)
        cam,reg,p,s,base=predict(d,y,proto,w,part); assert base.optimal
        t=time.monotonic(); gaps=[region_margin(p,base,j,time_limit=1) for j in range(p.shape[0])]; ms.append(time.monotonic()-t)
        for g in gaps: counts[g.status]=counts.get(g.status,0)+1
        cls={int(c):class_gap(p,int(c),time_limit=1) for c in np.flatnonzero((y==0)&np.isin(np.arange(4),base.labels))}
        for g in cls.values(): cls_counts[g.status]=cls_counts.get(g.status,0)+1
        margin=np.array([g.lower if g.certified() else -np.inf for g in gaps]); exp=np.exp(s-s.max(1,keepdims=True)); prob=exp/exp.sum(1,keepdims=True); conf=prob[np.arange(len(base.labels)),base.labels]
        gt=np.asarray(Image.open(gtpath)); assert gt.shape==reg.ids.shape and np.isin(gt,[0,1,2,3,4]).all()
        rows.append(dict(id=k,reg=reg,y=y,labels=base.labels,margin=margin,confidence=conf,gt=gt,cls=cls))
        if (i+1)%10==0: print('M23 margins',i+1,round(time.monotonic()-start,1),flush=True)
    full=assess(rows,[np.ones(len(r['labels']),bool) for r in rows]); out=[]
    for target in (.5,.7,.9):
        mm,mc=select(rows,'margin',target); cf,cc=select(rows,'confidence',mc); out.append(dict(target=target,margin_area_coverage=mc,confidence_area_coverage=cc,margin=assess(rows,mm),confidence=assess(rows,cf)))
    robust=[]
    for r in rows:
        keep=r['margin']>.002
        for j,c in enumerate(r['labels']):
            if r['y'][c]==0 and not r['cls'][int(c)].certified(.05): keep[j]=False
        robust.append(keep)
    return dict(partition='development_sorted_id_subset',n=len(rows),ids=[r['id'] for r in rows],config=config,counts=counts,class_counts=cls_counts,full_map=full,comparisons=out,margin_plus_class_gate=assess(rows,robust),median_region_s=float(np.median(ms)),elapsed_s=time.monotonic()-start)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); [ap.add_argument('--'+k,type=Path,required=True) for k in ('evidence','reference','uni','out')]; ap.add_argument('--config',choices=CONFIGS,required=True); ap.add_argument('--limit',type=int,default=100); a=ap.parse_args(); assert 1<=a.limit<=100; a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(run(a.evidence,a.reference,a.uni,a.config,a.limit),indent=2,allow_nan=False))
