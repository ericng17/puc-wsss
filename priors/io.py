"""CSV/NPZ alignment: image IDs are opaque identifiers, not a source of labels."""
import csv
from pathlib import PurePosixPath
import numpy as np


def validate_ids(ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Image IDs must be nonempty and unique')
    for s in ids:
        p = PurePosixPath(s)
        if not s or p.is_absolute() or '..' in p.parts or '\\' in s or ':' in s or str(p) != s or s == '.':
            raise ValueError(f'Use canonical relative POSIX image paths, got {s!r}')
    return ids


def read_manifest(path, classes=(), *, ids_only=False):
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if 'image_id' not in fields or len(fields) != len(set(fields)):
            raise ValueError('CSV requires unique columns including image_id')
        if not ids_only and not set(classes).issubset(fields):
            raise ValueError('Missing requested class columns')
        rows = list(reader)
    ids = validate_ids([r['image_id'] for r in rows])
    if ids_only:
        return ids
    # Only explicitly requested observed columns are ever used.
    values = [[r[c] for c in classes] for r in rows]
    if any(v not in ('0','1') for row in values for v in row):
        raise ValueError('Observed labels must be CSV values 0 or 1')
    return ids, np.asarray(values, dtype=np.int8)


def align_embeddings(path, ids):
    with np.load(path, allow_pickle=False) as data:
        if data['image_ids'].ndim != 1 or data['image_ids'].dtype.kind != 'U':
            raise ValueError('image_ids must be a one-dimensional Unicode array')
        cached = validate_ids(data['image_ids'].tolist())
        features = data['features']
    if features.ndim != 2 or len(features) != len(cached) or not np.isfinite(features).all():
        raise ValueError('Invalid embedding cache')
    if set(cached) != set(ids):
        raise ValueError('Embedding and manifest image ID sets do not match')
    idx = {v:i for i,v in enumerate(cached)}
    return features[[idx[v] for v in ids]]
