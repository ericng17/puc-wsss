"""Frozen M2.3 evidence-source evaluation. No tuning on diagnostic/test."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from tools.mire_m23_development import load_banks,predict,sha
from tools.mire_m35_export import WEIGHTS_SHA
from tools.mire_m24_diagnostic import measure
from mire_engine.uni_dense import prototype_scores,resize_grid
from mire_engine.refinement import refine_pixels

EXPECTED=.7139900830712497

def gated(d,y=None):
    gate=d['prob']>.2
    if not gate.any(): gate[d['prob'].argmax()]=True
    if y is None: return (d['cam']*gate[:,None,None]).argmax(0).astype('uint8')
    return np.where((gate|(y==1))[:,None,None],d['cam'],-np.inf).argmax(0).astype('uint8')

def run(a):
    t=time.monotonic(); a1=json.loads((a.a1/'evidence_index.json').read_text()); bce=json.loads((a.bce/'evidence_index.json').read_text()); obs=json.loads((a.a1/'observed_val.json').read_text()); assert bce['checkpoint_sha256']==WEIGHTS_SHA and bce['a1_index_sha256']==sha(a.a1/'evidence_index.json') and a1['dataset_revision']==bce['dataset_revision']; assert bce['class_names']==a1['class_names']==['TE','NEC','LYM','TAS']
    banks,lookup,_=load_banks(a.uni,a.a1); aa={r['id']:r for r in a1['records']}; bb={r['id']:r for r in bce['records']}; assert len(bb)==len(bce['records']) and set(bb)<=set(aa)
    selected=sorted([r for r in obs['records'] if a.partition=='all' or r['partition']==a.partition],key=lambda r:r['id']); missing=[r['id'] for r in selected if r['id'] not in bb]
    if missing and not a.pilot: raise ValueError(f'Missing {len(missing)} evidence records')
    if a.pilot and a.partition!='development': raise ValueError('Pilot only on development')
    if a.partition=='diagnostic':
        if not a.lock: raise ValueError('Diagnostic requires explicit selection lock')
        lock=json.loads(a.lock.read_text()); assert lock['selected']=='BCE_MIRE' and lock['development_sha256']==sha(a.lock.parent/'development.json') and lock['checkpoint_sha256']==WEIGHTS_SHA
        replay=json.loads((a.lock.parent/'replay.json').read_text()); assert replay['n']==300 and replay['partition']=='all' and replay['bce_index_sha256']==sha(a.bce/'evidence_index.json') and replay['replay']['within_0_25pp'], 'Full baseline replay must pass before diagnostic'
    if a.partition=='all' and not a.replay_only: raise ValueError('Full val is baseline replay only, not method selection')
    names=['A1_CAM','BCE_CAM'] if a.replay_only else ['A1_CAM','A1_union','A1_MIRE','BCE_CAM','BCE_union','BCE_MIRE']; pairs={n:[] for n in names}; statuses=Counter(); predictions=[]
    for r in selected:
        k=r['id']; y=np.asarray(r['observed']); assert y.shape==(4,) and np.isin(y,[0,1]).all()
        if k not in bb: continue
        pred={}; data={}
        for label,root,rec in [('A1',a.a1,aa[k]),('BCE',a.bce,bb[k])]:
            p=root/'patches'/f'{k}.npz'; assert sha(p)==rec['sha256']
            with np.load(p,allow_pickle=False) as z: d={n:z[n] for n in ('cam','features','prob','rgb')}
            data[label]=d; pred[label+'_CAM']=gated(d)
            if not a.replay_only: pred[label+'_union']=gated(d,y)
        assert aa[k]['sha256']==bb[k]['a1_sha256'] and aa[k]['filename']==bb[k]['filename'] and np.array_equal(data['A1']['rgb'],data['BCE']['rgb'])
        if not a.replay_only:
            p=a.uni/'tokens'/f'{k}.npz'; assert sha(p)==lookup[k]['sha256']
            with np.load(p,allow_pickle=False) as z: tok=z['tokens']; assert tok.shape==(14,14,1024)
            proto=resize_grid(prototype_scores(tok,banks['clean4']),(224,224)).transpose(2,0,1)
            for label,d in data.items():
                cam,reg,problem,s,res=predict(d,y,proto,(2,1,2,2),'grid8'); statuses[label+':'+res.status]+=1
                if not res.optimal: raise RuntimeError(f'Nonoptimal {label} {k}')
                pred[label+'_MIRE']=refine_pixels(cam,reg,res.labels)
        predictions.append((k,y,pred))
    # Predictions are finalized before reference masks are opened.
    for k,y,pred in predictions:
        gt=np.asarray(Image.open(a.reference/'masks'/f'{k}.png')); assert gt.shape==(224,224) and np.isin(gt,[0,1,2,3,4]).all()
        for n in names: pairs[n].append((pred[n],gt,y))
    methods={n:measure(v) for n,v in pairs.items()}; result=dict(partition=a.partition,pilot=a.pilot,n=len(predictions),ids=[k for k,_,_ in predictions],missing=len(missing),checkpoint_sha256=WEIGHTS_SHA,source_files=bce['source_files'],amp=bce['amp'],device=bce['device'],batch_size=bce['batch_size'],a1_index_sha256=sha(a.a1/'evidence_index.json'),bce_index_sha256=sha(a.bce/'evidence_index.json'),uni_index_sha256=sha(a.uni/'uni_index.json'),bank='fixed A1-derived clean4 75% anchors',config='M23 clean4_nec1 unchanged',methods=methods,solver_status=dict(statuses),elapsed_s=time.monotonic()-t)
    if a.partition=='all': result['replay']=dict(expected=EXPECTED,absolute_delta=abs(methods['BCE_CAM']['miou']-EXPECTED),within_0_25pp=abs(methods['BCE_CAM']['miou']-EXPECTED)<=.0025,exact_source_verified=False)
    if not a.replay_only: result['deltas']={label:methods[label+'_MIRE']['miou']-methods[label+'_CAM']['miou'] for label in ['A1','BCE']}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(dict(n=result['n'],methods={n:v['miou'] for n,v in methods.items()},elapsed=result['elapsed_s']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); [p.add_argument('--'+k,type=Path,required=True) for k in ('a1','bce','uni','reference','out')]; p.add_argument('--partition',choices=['development','diagnostic','all'],default='development'); p.add_argument('--pilot',action='store_true'); p.add_argument('--replay-only',action='store_true'); p.add_argument('--lock',type=Path); run(p.parse_args())
