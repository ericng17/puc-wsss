"""GPU-only, dev RGB re-encoding. Never reads reference masks or clean labels."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from mire_engine.local_uni import OFFSETS,crop_views,stitch_tokens
from mire_engine.uni_dense import unit

REV='b55a5ec6cade1a39edfe6534189a9b8ca7a022f0'
WEIGHTS='56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40'
TEACHER='067fe7a158a9154c180814890980f6c96074e505953d21d9ad640759e0d32b2a'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def dev_records(evidence):
    idx=json.loads((evidence/'evidence_index.json').read_text()); obs=json.loads((evidence/'observed_val.json').read_text())
    assert idx['split']=='val' and idx['selected_epoch']==22 and idx['checkpoint_sha256']==TEACHER
    assert idx['class_names']==['TE','NEC','LYM','TAS'] and obs['seed']==11 and obs['nominal_missing_rate']==.3
    byid={r['id']:r for r in idx['records']}; rows=sorted(obs['records'],key=lambda r:r['id'])
    assert len(rows)==len(byid)==300 and len({r['id'] for r in rows})==300 and {r['id'] for r in rows}==set(byid)
    assert [r['partition'] for r in rows]==['development']*100+['diagnostic']*200
    return [byid[r['id']] for r in rows[:100]]

def main(a):
    import torch,timm
    from huggingface_hub import hf_hub_download
    from torchvision.transforms import functional as TF
    if not torch.cuda.is_available(): raise RuntimeError('enable GPU')
    assert a.batch>=1 and 1<=a.limit<=100 and timm.__version__=='1.0.30'
    rows=dev_records(a.evidence)[:a.limit]
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'tokens').mkdir(exist_ok=True)
    index=a.out/'local_index.json'
    recipe=dict(schema=1,partition='development',uni_revision=REV,uni_weights_sha256=WEIGHTS,teacher_sha256=TEACHER,evidence_index_sha256=sha(a.evidence/'evidence_index.json'),observed_sha256=sha(a.evidence/'observed_val.json'),crop=112,stride=56,offsets=[list(o) for o in OFFSETS],resize='PIL bicubic 224x224',token_shape=[28,28,1024],precision='FP32 forward, unit-normalized, FP16 storage',timm=timm.__version__,torch=str(torch.__version__))
    old={}
    if index.exists():
        m=json.loads(index.read_text()); assert all(m[k]==v for k,v in recipe.items()),'resume recipe mismatch'; old={r['id']:r for r in m['records']}; assert set(old)<=set(r['id'] for r in rows)
    weights=hf_hub_download('MahmoodLab/UNI',filename='pytorch_model.bin',revision=REV)
    assert sha(weights)==WEIGHTS,'wrong UNI weights'
    model=timm.create_model('vit_large_patch16_224',img_size=224,patch_size=16,init_values=1e-5,num_classes=0,dynamic_img_size=True)
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True); model.requires_grad_(False).eval().cuda()
    torch.backends.cuda.matmul.allow_tf32=False
    def extract(views):
        out=[]
        for k in range(0,len(views),a.batch):
            x=torch.stack([TF.normalize(TF.to_tensor(Image.fromarray(v).resize((224,224),Image.Resampling.BICUBIC)),[.485,.456,.406],[.229,.224,.225]) for v in views[k:k+a.batch]]).cuda()
            with torch.inference_mode(): t=model.forward_features(x)
            assert tuple(model.patch_embed.grid_size)==(14,14) and model.num_prefix_tokens==1 and tuple(t.shape[1:])==(197,1024)
            out.append(unit(t[:,1:].reshape(len(x),14,14,1024).float().cpu().numpy()))
        return np.concatenate(out)
    start=time.monotonic(); records=[]
    for i,r in enumerate(rows):
        k=r['id']; p=a.evidence/'patches'/f'{k}.npz'; target=a.out/'tokens'/f'{k}.npz'; assert sha(p)==r['sha256']
        if k in old and target.exists() and old[k]['m1_sha256']==r['sha256'] and sha(target)==old[k]['sha256']:
            records.append(old[k]); continue
        with np.load(p,allow_pickle=False) as z: rgb=z['rgb']
        f=stitch_tokens(extract(crop_views(rgb)))
        np.savez_compressed(target,tokens=f.astype(np.float16)); records.append(dict(id=k,m1_sha256=r['sha256'],sha256=sha(target)))
        # Keep previously completed rows on interrupted resume.
        merged={**old,**{r['id']:r for r in records}}
        tmp=index.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(recipe,records=[merged[k] for k in sorted(merged)]),indent=2)); tmp.replace(index)
        if (i+1)%10==0 or i==0: print(f'Local UNI {i+1}/{len(rows)} | {time.monotonic()-start:.1f}s',flush=True)
    print('Local token cache ready:',len(records),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--evidence',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--batch',type=int,default=4); p.add_argument('--limit',type=int,default=100); main(p.parse_args())
