"""Benchmark construction ONLY. Never import in model training or prior fitting."""
import argparse
import csv
import json
import re
from pathlib import Path, PurePosixPath
import numpy as np
from priors.io import read_manifest
from priors.estimate import sha256

CLASSES = ('TE', 'NEC', 'LYM', 'TAS')
PATTERN = re.compile(r'\[([01]) ([01]) ([01]) ([01])\]\.png$')
REVISION = 'db41ca8ad5fed44d81ce8e6acb3276647a6d9b47'


def parse_original(ids):
    rows = []
    for image_id in ids:
        m = PATTERN.search(PurePosixPath(image_id).name)
        if m is None:
            raise ValueError(f'Invalid LUAD source label suffix: {image_id!r}')
        rows.append([int(v) for v in m.groups()])
    return np.asarray(rows, dtype=np.int8)


def corrupt(labels, rate, seed):
    if not np.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError('rate must lie in [0, 1]')
    y = np.asarray(labels)
    if y.ndim != 2 or y.shape[1] != 4 or not len(y) or not np.isin(y, [0,1]).all():
        raise ValueError('Expected nonempty binary N x 4 labels')
    rng = np.random.Generator(np.random.PCG64(seed))
    return (y * (rng.random(y.shape) >= rate)).astype(np.int8)


def generate(ids_path, provenance_path, output, audit, rate=.30, seed=11):
    ids = sorted(read_manifest(ids_path, ids_only=True))
    prov = json.loads(Path(provenance_path).read_text(encoding='utf-8'))
    if (prov['split'] != 'training' or prov['image_count'] != len(ids)
            or prov['image_ids_sha256'] != sha256(ids_path)
            or prov['dataset_repo'] != 'nttduc/wsss-pathology'
            or prov['dataset_revision'] != REVISION or len(ids) != 16678):
        raise ValueError('Input does not match pinned LUAD training provenance')
    output, audit = Path(output), Path(audit)
    meta = output.with_suffix('.metadata.json')
    if len({p.resolve() for p in (output, audit, meta)}) != 3 or any(p.exists() for p in (output, audit, meta)):
        raise FileExistsError('Use distinct new output paths')
    y = parse_original(ids)
    s = corrupt(y, rate, seed)
    for p in (output, audit, meta): p.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(('image_id', *CLASSES))
        w.writerows((i, *map(int, row)) for i, row in zip(ids, s))
    info = dict(dataset='luad', dataset_repo=prov['dataset_repo'], dataset_revision=REVISION, split='training', n_samples=len(ids), class_names=list(CLASSES), missingness='independent Bernoulli deletion of positive labels', target_missing_rate=rate, corruption_seed=seed, rng='NumPy Generator(PCG64)', numpy_version=np.__version__, draw_order='lexicographically sorted canonical image_id, then TE NEC LYM TAS; one float64 draw per cell', all_zero_policy='keep', observed_positive_counts=s.sum(0).tolist(), observed_all_zero_patches=int((s.sum(1)==0).sum()), input_ids_sha256=sha256(ids_path), manifest_sha256=sha256(output))
    meta.write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    counts=y.sum(0); observed=s.sum(0); removed=counts-observed
    truth=dict(purpose='RESTRICTED POST-HOC ONLY; not prior or trainer input',manifest_sha256=info['manifest_sha256'],n_samples=len(ids), class_names=list(CLASSES), original_positive_counts=counts.tolist(), observed_positive_counts=observed.tolist(), hidden_positive_counts=removed.tolist(), original_prior=(counts/len(ids)).tolist(), realized_missing_rate=np.divide(removed, counts, out=np.zeros(4,dtype=float), where=counts>0).tolist(), total_original_positives=int(counts.sum()),total_hidden_positives=int(removed.sum()),total_realized_missing_rate=float(removed.sum()/counts.sum()),original_all_zero_patches=int((y.sum(1)==0).sum()),observed_all_zero_patches=info['observed_all_zero_patches'])
    audit.write_text(json.dumps(truth, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(info,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', required=True);p.add_argument('--provenance',required=True)
    p.add_argument('--output',required=True);p.add_argument('--audit',required=True)
    p.add_argument('--rate',type=float,default=.30);p.add_argument('--seed',type=int,default=11)
    a=p.parse_args(); generate(a.ids,a.provenance,a.output,a.audit,a.rate,a.seed)

if __name__=='__main__': main()
