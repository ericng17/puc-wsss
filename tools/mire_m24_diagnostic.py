"""Frozen M23 on diagnostic validation only; do not tune using this output."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from mire_engine.uni_dense import prototype_scores,resize_grid
from mire_engine.refinement import refine_pixels
from mire_engine.evidence import pixel_mask
from mire_engine.solver import solve,region_margin,class_gap
from tools.mire_m23_development import load_banks,predict,sha,CONFIGS
from tools.mire_m22_development import no_label_cost
from tools.mire_m2_development import metrics
from tools.mire_diagnostic import simulate
NAMES=('A1','A1_observed_union','M2','M22','M23','M23_no_label_cost','M23_MAP')
EXPECTED={'uni_index.json':'38cef3a50f775f5c4721524a874dc2835d043f7a046ef78541307ba2dca4e6cf','train_anchors.npz':'fbc1a03720d0f7b7e2dc4c756016b49755a248728e196d3de1918f4794236ffa'}
def records(evidence):
    obs=json.loads((evidence/'observed_val.json').read_text()); idx=json.loads((evidence/'evidence_index.json').read_text()); assert idx['split']=='val' and idx['selected_epoch']==22 and obs['seed']==11 and obs['nominal_missing_rate']==.3
    lookup={r['id']:r for r in idx['records']}; rows=sorted(obs['records'],key=lambda r:r['id']); assert len(rows)==len(lookup)==300 and len({r['id'] for r in rows})==300 and {r['id'] for r in rows}==set(lookup)
    assert [r['partition'] for r in rows]==['development']*100+['diagnostic']*200
    for r in rows[100:]:
        k=r['id']; p=evidence/'patches'/f'{k}.npz'; assert sha(p)==lookup[k]['sha256']; y=np.array(r['observed']); assert y.shape==(4,) and np.isin(y,[0,1]).all()
        with np.load(p,allow_pickle=False) as z: d={n:z[n] for n in ('cam','features','prob','rgb')}
        yield k,y,d,lookup[k]['filename']
def measure(pairs):
    m=metrics(pairs); h=np.asarray(m['confusion']); a=np.diag(h[:,:4]); den=h[:,:4].sum(0)+h[:,:4].sum(1)-a
    m['kept_miou']=float(np.mean(a[den>0]/den[den>0])) if (den>0).any() else None
    den=h.sum(1)+h[:,:4].sum(0); m['mean_dice']=float(np.mean(2*a[den>0]/den[den>0])) if (den>0).any() else None
    negatives=sum(int(((y==0)&~np.array([(gt==c).any() for c in range(4)])).sum()) for _,gt,y in pairs); m['fpr']=m['fp']/negatives if negatives else None
    return m
def valid_risk(rows,key,target):
    # Evaluation-only fractional interpolation to same valid-pixel coverage.
    ranked=[]; total=sum(int(r['valid'].sum()) for r in rows)
    for i,r in enumerate(rows):
        for j,s in enumerate(r[key]):
            if np.isfinite(s) and r['valid'][j]>0: ranked.append((-float(s),i,j))
    kept=wrong=0.; goal=total*target
    for _,i,j in sorted(ranked):
        if kept>=goal: break
        v=rows[i]['valid'][j]; take=min(v,goal-kept); kept+=take; wrong+=take/v*rows[i]['wrong'][j]
    return dict(coverage=kept/total,risk=wrong/kept if kept else None,target_reached=bool(kept>=goal-1e-8))
def bootstrap(conf,groups):
    u,inv=np.unique(groups,return_inverse=True); k=len(u); sample=np.random.default_rng(23).multinomial(k,np.full(k,1/k),size=2000); ms={}
    for name,arr in conf.items():
        h=np.zeros((k,4,5),np.int64); np.add.at(h,inv,arr); H=(sample@h.reshape(k,-1)).reshape(-1,4,5); a=np.diagonal(H[:,:,:4],axis1=1,axis2=2); den=H.sum(2)+H[:,:,:4].sum(1)-a
        ms[name]=np.nanmean(np.divide(a,den,out=np.full(a.shape,np.nan),where=den>0),axis=1)
    return dict(groups=k,unit='filename prefix, slide proxy not verified',replicates=2000,comparisons={b:np.quantile(ms['M23']-ms[b],[.025,.975]).tolist() for b in ('A1','A1_observed_union','M22','M23_no_label_cost')})
def run(evidence,reference,uni,protocol,out,mode='base',start=0,end=200):
    lock=json.loads(protocol.read_text()); assert lock['config']=='clean4_nec1' and lock['weights']==[2,1,2,2] and CONFIGS['clean4_nec1']==('clean4',(2,1,2,2),'grid8'); assert all(sha(uni/f)==h for f,h in EXPECTED.items())
    banks,lookup,audit=load_banks(uni,evidence); t0=time.monotonic(); rows=[]; statuses=Counter(); class_status=Counter(); times=[]
    for i,(k,y,d,fn) in enumerate(records(evidence)):
        if i<start: continue
        if i>=end: break
        pth=uni/'tokens'/f'{k}.npz'; assert sha(pth)==lookup[k]['sha256']
        with np.load(pth,allow_pickle=False) as z: tok=z['tokens']; assert tok.shape==(14,14,1024) and tok.dtype==np.float16 and np.isfinite(tok).all()
        proto={b:resize_grid(prototype_scores(tok,banks[b]),d['cam'].shape[1:]).transpose(2,0,1) for b in ('original','clean4')}; t=time.monotonic(); pred={}
        if mode=='base':
            gate=d['prob']>.2
            if not gate.any(): gate[d['prob'].argmax()]=True
            pred={'A1':(d['cam']*gate[:,None,None]).argmax(0).astype('uint8'),'A1_observed_union':np.where((gate|(y==1))[:,None,None],d['cam'],-np.inf).argmax(0).astype('uint8')}
            configs=[('M2','original',(0,0,0,0)),('M22','original',(2,2,2,2)),('M23','clean4',(2,1,2,2))]
        else: configs=[('M23','clean4',(2,1,2,2))]
        for name,b,w in configs:
            cam,reg,p,s,res=predict(d,y,proto[b],w,'grid8'); statuses[f'{name}:{res.status}']+=1; assert res.optimal
            pred[name]=refine_pixels(cam,reg,res.labels)
        pred['M23_MAP']=pixel_mask(res.labels,reg.ids); r=dict(id=k,y=y,filename=fn,ids=reg.ids,labels=res.labels,areas=reg.areas,pred=pred)
        if mode=='base':
            alt=solve(no_label_cost(p),time_limit=2); statuses[f'no_cost:{alt.status}']+=1; assert alt.optimal; pred['M23_no_label_cost']=refine_pixels(cam,reg,alt.labels)
        else:
            gaps=[region_margin(p,res,j,time_limit=1) for j in range(64)]; statuses.update(g.status for g in gaps)
            cls={int(c):class_gap(p,int(c),time_limit=1) for c in np.flatnonzero((y==0)&np.isin(np.arange(4),res.labels))}; class_status.update(g.status for g in cls.values())
            margin=np.array([g.lower if g.certified() else -np.inf for g in gaps]); probs=np.exp(s-s.max(1,keepdims=True)); probs/=probs.sum(1,keepdims=True); confidence=probs[np.arange(64),res.labels]; keep=margin>.002
            for j,c in enumerate(res.labels):
                if y[c]==0 and not cls[int(c)].certified(.05): keep[j]=False
            r.update(margin=margin,confidence=confidence,robust=keep)
        rows.append(r); times.append(time.monotonic()-t)
        if (i+1)%20==0: print(mode,i+1,round(time.monotonic()-t0,1),flush=True)
    # All predictions in this run fixed before opening reference masks.
    ref={r['id']:r['complete_presence'] for r in json.loads((reference/'reference.json').read_text())['records']}; pairs={n:[] for n in NAMES}; conf={n:[] for n in NAMES}; groups=[]; hidden=clean=observed=zero=0; region_rows=[]; robust=[]
    for r in rows:
        gt=np.asarray(Image.open(reference/'masks'/f"{r['id']}.png")); assert gt.shape==r['ids'].shape and np.isin(gt,[0,1,2,3,4]).all(); truth=np.array([(gt==c).any() for c in range(4)]); assert np.array_equal(truth,ref[r['id']]) and np.array_equal(simulate(truth,r['id']),r['y']); valid=gt<4
        clean+=int(truth.sum()); observed+=int(r['y'].sum()); hidden+=int((truth&(r['y']==0)).sum()); zero+=int(not r['y'].any()); groups.append(r['filename'].split('-')[0])
        if mode=='base':
            for n in NAMES:
                a=(r['pred'][n],gt,r['y']); pairs[n].append(a); conf[n].append(metrics([a])['confusion'])
        else:
            v=np.bincount(r['ids'][valid],minlength=64); w=np.bincount(r['ids'][valid&(r['pred']['M23_MAP']!=gt)],minlength=64)
            region_rows.append(dict(id=r['id'],margin=[float(x) if np.isfinite(x) else None for x in r['margin']],confidence=r['confidence'].tolist(),valid=v.tolist(),wrong=w.tolist(),areas=r['areas'].tolist())); robust.append((pixel_mask(np.where(r['robust'],r['labels'],255),r['ids']),gt,r['y']))
    result=dict(partition='diagnostic',n=len(rows),ids=[r['id'] for r in rows],protocol_sha256=sha(protocol),status=dict(statuses),class_status=dict(class_status),label_counts=dict(clean=clean,observed=observed,hidden=hidden,all_zero=zero),median_s=float(np.median(times)),p95_s=float(np.percentile(times,95)),elapsed_s=time.monotonic()-t0)
    if mode=='base': result.update(methods={n:measure(v) for n,v in pairs.items()},bootstrap=bootstrap(conf,groups),anchor_agreement=audit)
    else: result.update(regions=region_rows,robust=measure(robust))
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2,allow_nan=False)); return result
if __name__=='__main__':
    ap=argparse.ArgumentParser(); [ap.add_argument('--'+k,type=Path,required=True) for k in ('evidence','reference','uni','protocol','out')]; ap.add_argument('--mode',choices=('base','margins'),default='base'); ap.add_argument('--start',type=int,default=0); ap.add_argument('--end',type=int,default=200); a=ap.parse_args(); assert 0<=a.start<a.end<=200 and (a.mode!='base' or (a.start==0 and a.end==200)); run(a.evidence,a.reference,a.uni,a.protocol,a.out,a.mode,a.start,a.end)
