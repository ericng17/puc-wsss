"""Verify available research files from repo root; no training, no network."""
import argparse, hashlib, json
from pathlib import Path

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', type=Path, default=Path('.')); ap.add_argument('--weights', action='store_true'); args=ap.parse_args()
    root=args.root; manifest=json.loads((root/'results/backup_manifest.json').read_text(encoding='utf-8'))
    ok=0; missing=[]; mismatch=[]
    for row in manifest['files']:
        path=root/row['path']
        if not path.is_file(): missing.append(row['path']); continue
        if path.stat().st_size != row['bytes'] or digest(path)!=row['sha256']: mismatch.append(row['path'])
        else: ok+=1
    print(f'File verification: {ok} OK, {len(missing)} missing, {len(mismatch)} mismatched')
    for tag, group in [('MISSING',missing),('MISMATCH',mismatch)]:
        for p in group[:20]: print(tag,p)
        if len(group)>20: print(f'... {len(group)-20} more {tag.lower()}')
    reg=json.loads((root/'results/experiment_registry.json').read_text(encoding='utf-8'))
    if args.weights:
        available={}
        for folder in ('checkpoints','weights'):
            for p in (root/folder).rglob('*'):
                if p.is_file() and p.suffix.lower() in ('.pth','.pt','.ckpt','.safetensors'): available[digest(p)]=str(p)
        for c in reg['checkpoints']:
            expected=c.get('expected_sha256'); status=available.get(expected,'NOT FOUND') if expected else 'NO RECORDED HASH; manual verification required'
            print(c['run_id'],c['kind'],status)
    else: print('Weights not verified (use --weights); see results/checkpoint_registry.csv')
    print('M3.3 local UNI index:', 'present (verify tokens against original index separately)' if (root/'audit/mire_m33/local/local_index.json').exists() else 'not found; keep original Kaggle output')
    return int(bool(missing or mismatch))

if __name__=='__main__': raise SystemExit(main())
