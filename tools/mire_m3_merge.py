"""Merge disjoint M3 development certificate shards without averaging IoUs."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np

def merge(shards):
    if not shards: raise ValueError('no shards')
    first=shards[0]; ids=sum([s['ids'] for s in shards],[])
    if len(ids)!=len(set(ids)) or any(s['mode']!='cert' or s['partition']!='development' or s['thresholds']!=first['thresholds'] or s['configs']!=first['configs'] or set(s['methods'])!=set(first['methods']) or len(s['ids'])!=s['n'] for s in shards): raise ValueError('inconsistent or duplicate shards')
    result={k:first[k] for k in ('partition','mode','configs','thresholds')}; result.update(n=len(ids),ids=ids,elapsed_s=sum(s['elapsed_s'] for s in shards)); mm=Counter(); methods={}
    for s in shards: mm.update(s['decision_mismatch'])
    def div(a,b): return float(a/b) if b else None
    def miou(a,d): return float(np.mean(a[d>0]/d[d>0])) if (d>0).any() else None
    for name in first['methods']:
        rows=[s['methods'][name] for s in shards]; h=np.sum([r['confusion'] for r in rows],axis=0); a=np.diag(h[:,:4]); den=h.sum(1)+h[:,:4].sum(0)-a; kd=h[:,:4].sum(1)+h[:,:4].sum(0)-a; dd=h.sum(1)+h[:,:4].sum(0); st=Counter(); ts=sum([r['per_patch_s'] for r in rows],[]); tp,fp,fn=[sum(r[k] for r in rows) for k in ('tp','fp','fn')]
        for r in rows: st.update(r['status'])
        methods[name]=dict(miou=miou(a,den),kept_miou=miou(a,kd),mean_dice=miou(2*a,dd),class_iou=[div(x,y) for x,y in zip(a,den)],coverage=div(h[:,:4].sum(),h.sum()),risk=div(h[:,:4].sum()-a.sum(),h[:,:4].sum()),precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),tp=tp,fp=fp,fn=fn,confusion=h.tolist(),status=dict(st),median_s=float(np.median(ts)),p95_s=float(np.percentile(ts,95)),total_s=float(sum(ts)),per_patch_s=ts)
    result.update(methods=methods,decision_mismatch=dict(mm)); return result
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--shards',type=Path,nargs='+',required=True); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(merge([json.loads(p.read_text()) for p in a.shards]),indent=2,allow_nan=False))
