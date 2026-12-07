"""Separate val-only diagnostics: simulate observations from GT, replay B11.
Never pass complete presence or GT to the MIRE solver. No test reads.
"""
import argparse, hashlib, json, zipfile
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image
from io import BytesIO

def simulate(presence,key,seed=11,rate=.3):
    if not 0<=rate<=1: raise ValueError('bad rate')
    entropy=int.from_bytes(hashlib.sha256(f'MIRE-val:{seed}:{key}'.encode()).digest()[:8],'little')
    return (np.asarray(presence,dtype=bool)&(np.random.default_rng(entropy).random(4)>=rate)).astype(int)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--archive',type=Path,required=True); p.add_argument('--evidence',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    index=json.loads((a.evidence/'evidence_index.json').read_text()); assert index['split']=='val' and len(index['records'])==300
    a.out.mkdir(parents=True,exist_ok=False); (a.out/'masks').mkdir()
    records=index['records']; keys=sorted(r['id'] for r in records); dev=set(keys[:100]); obs=[]; refs=[]; hist=np.zeros((4,4),dtype=np.int64)
    with zipfile.ZipFile(a.archive) as z:
        members={}
        for m in z.infolist():
            q=PurePosixPath(m.filename); parts=q.parts
            if m.is_dir() or len(parts)<3 or parts[-3:-1]!=('val','mask') or '__MACOSX' in parts or q.name.startswith('._') or q.suffix!='.png': continue
            assert q.name not in members; members[q.name]=m
        assert set(members)=={r['filename'] for r in records}
        for r in records:
            key=r['id']; raw=z.read(members[r['filename']]); gt=np.asarray(Image.open(BytesIO(raw)))
            assert gt.ndim==2 and list(gt.shape)==r['shape'] and np.isin(gt,[0,1,2,3,4]).all()
            presence=np.array([(gt==k).any() for k in range(4)],dtype=int)
            y=simulate(presence,key); group='development' if key in dev else 'diagnostic'
            obs.append(dict(id=key,partition=group,observed=y.tolist())); refs.append(dict(id=key,complete_presence=presence.tolist()))
            (a.out/'masks'/f'{key}.png').write_bytes(raw)
            with np.load(a.evidence/'patches'/f'{key}.npz',allow_pickle=False) as v:
                label=v['prob']>.2
                if not label.any(): label[v['prob'].argmax()]=True
                pred=(v['cam']*label[:,None,None]).argmax(axis=0)
            ok=gt<4; hist+=np.bincount(4*gt[ok].astype(int)+pred[ok],minlength=16).reshape(4,4)
    tp=hist.diagonal(); denom=hist.sum(0)+hist.sum(1)-tp; miou=float(np.mean(tp/denom)); expected=.6524424625822715
    (a.evidence/'observed_val.json').write_text(json.dumps(dict(seed=11,nominal_missing_rate=.3,source='synthetic val-only labels derived from masks; not training manifest',partition='hash-based patch split; not patient independent',records=obs),indent=2))
    (a.out/'reference.json').write_text(json.dumps(dict(records=refs,split='val',foreground=[0,1,2,3],background=4),indent=2))
    report=dict(miou=miou,expected=expected,within_tolerance=abs(miou-expected)<=.002,hist=hist.tolist(),patches=300,development=100,diagnostic=200,observed_positives=sum(sum(r['observed']) for r in obs),clean_positives=sum(sum(r['complete_presence']) for r in refs))
    (a.evidence/'replay.json').write_text(json.dumps(report,indent=2)); print(report,flush=True)
    assert report['within_tolerance'],'B11 replay mismatch; do not use evidence for comparison yet'
if __name__=='__main__': main()
