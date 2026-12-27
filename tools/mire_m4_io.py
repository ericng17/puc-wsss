"""Atomic, content-checked M4 artifacts; no implicit overwrite of run configuration."""
import hashlib,json,csv,os
from pathlib import Path,PurePosixPath
import numpy as np
MAN_SHA='c92ca2a20c1695371a8c4fdf894011875d92c4d69bf47cdaf39b552d378012cb'
UNI_REV='b55a5ec6cade1a39edfe6534189a9b8ca7a022f0'
UNI_SHA='56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40'
BCE_SHA='4f717427d7e493e634c2e31fb363945051566c3ad14a716cf25b6f633712cb7e'
DATA_REV='db41ca8ad5fed44d81ce8e6acb3276647a6d9b47'
CLASSES=['TE','NEC','LYM','TAS']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def key_for(s): return hashlib.sha256(('MIRE-train:'+s).encode()).hexdigest()[:24]

def manifest(p):
    if sha(p)!=MAN_SHA: raise ValueError('LUAD30 manifest SHA mismatch')
    with open(p,newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f); assert reader.fieldnames==['image_id',*CLASSES]; rows=list(reader)
    ids=[r['image_id'] for r in rows]; y=np.array([[int(r[c]) for c in CLASSES] for r in rows],np.uint8)
    assert len(ids)==len(set(ids))==16678 and np.isin(y,[0,1]).all(); assert len({key_for(s) for s in ids})==len(ids)
    return list(zip(ids,y))

def members(z,ids):
    wanted=set(ids); result={}
    for m in z.infolist():
        p=PurePosixPath(m.filename)
        if m.is_dir() or 'training' not in p.parts or '__MACOSX' in p.parts or p.name.startswith('._'): continue
        rel=PurePosixPath(*p.parts[p.parts.index('training')+1:]).as_posix()
        if rel in wanted:
            assert rel not in result and not p.is_absolute() and '..' not in p.parts
            result[rel]=m
    if set(result)!=wanted: raise ValueError(f'Missing training RGB members: {len(wanted-set(result))}')
    return result

def atomic_json(p,obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,p)

def atomic_npz(p,**obj):
    tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**obj); os.replace(tmp,p)

def open_run(root,meta):
    root.mkdir(parents=True,exist_ok=True); (root/'patches').mkdir(exist_ok=True)
    path=root/'index.json'; rec={}
    if path.exists():
        old=json.loads(path.read_text()); assert old['config']==meta,'Run configuration changed: use separate output'
        rec=old['records']; assert all(sha(root/'patches'/f'{k}.npz')==r['sha256'] for k,r in rec.items()),'Resume checksum failure'
    else: atomic_json(path,dict(config=meta,records={}))
    return path,rec

def source_hashes(root):
    return {p.name:sha(p) for p in sorted((root/'network').glob('*.py'))}
