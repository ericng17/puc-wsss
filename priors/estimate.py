"""CLI: cached training embeddings + observed-label manifest -> B01 prior JSON."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import sklearn
import scipy
from .io import read_manifest, align_embeddings
from .class_prior import estimate_priors


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--embeddings', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--classes', nargs='+', default=['TE','TAS','LYM','NEC'])
    p.add_argument('--pca-dim', type=int, default=16)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--min-positives', type=int, default=20)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    ids, s = read_manifest(args.manifest, args.classes)
    x = align_embeddings(args.embeddings, ids)
    result = estimate_priors(x, s, class_names=args.classes, pca_dim=args.pca_dim,
                             seed=args.seed, min_positives=args.min_positives)
    result['manifest_sha256'] = sha256(args.manifest)
    result['embeddings_sha256'] = sha256(args.embeddings)
    result['versions'] = dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
    result['min_positives'] = args.min_positives
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for r in result['classes']:
        print(f"{r['class_name']}: q={r['observed_rate']:.4f} pi={r['prior']:.4f} r={r['missing_rate']:.4f} ratio={r['correction_ratio']:.4f} warnings={r['warnings']}")

if __name__ == '__main__': main()
