"""Aggregate precomputed disjoint diagnostic shards; no model or GT access."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from tools.mire_m24_diagnostic import valid_risk,sha

def merge(shards,base,allow_partial=False):
    assert shards and all(s['partition']=='diagnostic' and s['protocol_sha256']==base['protocol_sha256'] for s in shards)
    ids=[k for s in shards for k in s['ids']]; assert len(set(ids))==len(ids) and set(ids)<=set(base['ids'])
    if not allow_partial: assert set(ids)==set(base['ids']) and len(ids)==200
    rows=[]; counts=Counter(); classes=Counter()
    for s in shards:
        assert s['ids']==[r['id'] for r in s['regions']]
        counts.update(s['status']); classes.update(s['class_status'])
        for r in s['regions']:
            rows.append(dict(r,margin=np.array([x if x is not None else -np.inf for x in r['margin']]),confidence=np.array(r['confidence']),valid=np.array(r['valid']),wrong=np.array(r['wrong'])))
    assert all(len(r['margin'])==len(r['confidence'])==len(r['valid'])==len(r['wrong'])==64 for r in rows)
    rows.sort(key=lambda r:r['id']); out=[]
    for t in (.5,.7,.9):
        out.append(dict(target=t,margin=valid_risk(rows,'margin',t),confidence=valid_risk(rows,'confidence',t)))
    return dict(partition='diagnostic',n=len(ids),complete=len(ids)==200,protocol_sha256=base['protocol_sha256'],status=dict(counts),class_status=dict(classes),comparisons=out,elapsed_sum_s=sum(s['elapsed_s'] for s in shards),notes='Evaluation-only interpolation on valid pixels; no dense-refinement certificate. Partial subsets are runtime pilots, not evidence of generalization.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,required=True); p.add_argument('--shards',type=Path,nargs='+',required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--allow-partial',action='store_true'); a=p.parse_args(); r=merge([json.loads(x.read_text()) for x in a.shards],json.loads(a.base.read_text()),a.allow_partial); a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
