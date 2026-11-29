"""Fail-closed manifest and prior contract; never parse labels from filenames."""
import hashlib
import json
from pathlib import Path
import numpy as np
from priors.io import read_manifest

CLASSES = {'luad': ('TE','TAS','LYM','NEC'), 'bcss': ('TUM','STR','LYM','NEC')}

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def load_contract(root, manifest, dataset, prior=None):
    root = Path(root).resolve(strict=True)
    classes = CLASSES[dataset]
    ids, labels = read_manifest(manifest, classes)
    found = {p.relative_to(root).as_posix() for p in root.rglob('*')
             if p.is_file() and p.suffix in ('.png','.jpg')}
    if set(ids) != found:
        raise ValueError(f'Manifest vs train image set mismatch: missing={len(found-set(ids))}, extra={len(set(ids)-found)}')
    for i in ids:
        if not (root / i).resolve(strict=True).is_relative_to(root):
            raise ValueError('Image path escapes training root')
    order = sorted(range(len(ids)), key=ids.__getitem__)
    ids = [ids[i] for i in order]
    labels = labels[order]
    q = labels.mean(axis=0)
    info = dict(class_names=list(classes), n_samples=len(ids), observed_rate=q.tolist(),
                manifest_sha256=sha256(manifest), all_zero_count=int((labels.sum(1)==0).sum()),
                prior_sha256=None)
    if prior is not None:
        payload = json.loads(Path(prior).read_text(encoding='utf-8'))
        if (payload['manifest_sha256'] != info['manifest_sha256'] or
                payload['class_names'] != list(classes) or payload['n_samples'] != len(ids)):
            raise ValueError('Prior provenance does not match training manifest/class order/count')
        p = np.asarray(payload['prior'], dtype=float)
        pq = np.asarray(payload['observed_rate'], dtype=float)
        if (p.shape != q.shape or pq.shape != q.shape or not np.isfinite(p).all() or
                not np.allclose(pq, q, atol=1e-8, rtol=0) or
                not ((q>0)&(q<=p)&(p<=1)).all()):
            raise ValueError('Invalid prior or observed rate mismatch')
        info.update(prior=p.tolist(), prior_sha256=sha256(prior),
                    estimator=payload.get('method'), prior_warnings=[r.get('warnings',[]) for r in payload.get('classes',[])])
    return ids, labels, info

def source_hashes(root):
    root = Path(root)
    paths = [root/'train_puc.py', root/'train_sshr.py']
    paths += sorted((root/'network').rglob('*.py')) + sorted((root/'tool').rglob('*.py'))
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest() for p in paths}
