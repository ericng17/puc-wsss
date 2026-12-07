"""Private GPU extraction: training positive anchors + validation UNI tokens. No masks."""
import argparse, csv, hashlib, io, json, time, zipfile
from pathlib import Path,PurePosixPath
import numpy as np
from PIL import Image
from mire_engine.uni_dense import CLASSES,select_training,anchors,fit_bank,unit
from tools.mire_export_sshr import sha, extract
UNI_REV='b55a5ec6cade1a39edfe6534189a9b8ca7a022f0'
MAN_SHA='c92ca2a20c1695371a8c4fdf894011875d92c4d69bf47cdaf39b552d378012cb'
BEST_SHA='067fe7a158a9154c180814890980f6c96074e505953d21d9ad640759e0d32b2a'
M1_SHA='e58916342ff8c1aba217e45b610a27eee5056ad3726d394cfe954537fa4974a4'

def manifest(path):
    assert sha(path)==MAN_SHA,'wrong training manifest'
    with path.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f); assert reader.fieldnames==['image_id',*CLASSES]; rows=list(reader)
    ids=[r['image_id'] for r in rows]; y=np.array([[int(r[c]) for c in CLASSES] for r in rows]); assert len(ids)==len(set(ids))==16678 and np.isin(y,[0,1]).all()
    return ids,y

def training_members(z,ids):
    wanted=set(ids); result={}
    for m in z.infolist():
        p=PurePosixPath(m.filename)
        if m.is_dir() or 'training' not in p.parts or '__MACOSX' in p.parts or p.name.startswith('._'): continue
        k=p.parts.index('training'); rel=PurePosixPath(*p.parts[k+1:]).as_posix()
        if rel in wanted:
            assert rel not in result and not p.is_absolute() and '..' not in p.parts
            result[rel]=m
    assert set(result)==wanted, 'train archive / manifest mismatch'
    return result

def token_grid(model,x):
    """Exact prefix removal, row-major 14x14 for original UNI at 224."""
    t=model.forward_features(x); grid=tuple(model.patch_embed.grid_size); prefix=model.num_prefix_tokens
    if grid!=(14,14) or prefix!=1 or t.ndim!=3 or tuple(t.shape[1:])!=(197,1024): raise RuntimeError(f'Unexpected UNI token layout {grid}, {prefix}, {t.shape}')
    return t[:,prefix:].reshape(len(x),14,14,1024)

def main(a):
    import torch,timm
    from torchvision.transforms import functional as TF
    from huggingface_hub import HfApi,hf_hub_download
    from network.resnet38_cls import Net_CAM
    assert torch.cuda.is_available() and sha(a.weights)==BEST_SHA and sha(a.evidence)==M1_SHA
    ids,y=manifest(a.manifest); selected=select_training(ids,y,a.per_class); lookup=dict(zip(ids,y)); a.out.mkdir(parents=True,exist_ok=False); (a.out/'tokens').mkdir(); start=time.monotonic()
    print('Selected train patches:',len(selected),'| per-class requested:',[sum(c in v for v in selected.values()) for c in range(4)],flush=True)
    assert HfApi().model_info('MahmoodLab/UNI',revision=UNI_REV).sha==UNI_REV
    weights=hf_hub_download('MahmoodLab/UNI',filename='pytorch_model.bin',revision=UNI_REV)
    uni=timm.create_model('vit_large_patch16_224',img_size=224,patch_size=16,init_values=1e-5,num_classes=0,dynamic_img_size=True)
    uni.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True); uni.requires_grad_(False).eval().cuda()
    teacher=Net_CAM(n_class=4); teacher.load_state_dict(torch.load(a.weights,map_location='cpu',weights_only=True),strict=True); teacher.eval(); teacher.cuda(); teacher.requires_grad_(False)
    def tensor(rgb):
        if rgb.size!=(224,224): raise ValueError(f'unexpected RGB size {rgb.size}; no implicit crop')
        return TF.normalize(TF.to_tensor(rgb),[.485,.456,.406],[.229,.224,.225])[None].cuda()
    def features(x):
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=False): # FP32 UNI matches original feature precision
            return unit(token_grid(uni,x).float().cpu().numpy()[0])
    samples=[]; labels=[]; records=[]
    with zipfile.ZipFile(a.archive) as z:
        members=training_members(z,ids)
        for i,(key,req) in enumerate(selected.items()):
            with Image.open(io.BytesIO(z.read(members[key]))) as im: rgb=im.convert('RGB')
            x=tensor(rgb); f=features(x); d=extract(teacher,x,(224,224),torch.bfloat16)
            row=anchors(d['cam'],f,lookup[key],req)
            opaque=hashlib.sha256(('MIRE-train:'+key).encode()).hexdigest()[:24]
            for c,(idx,vec) in row.items():
                samples.extend(vec); labels.extend([c]*len(idx)); records.append(dict(id=opaque,cls=int(c),token_indices=idx.tolist()))
            if (i+1)%25==0: print('Train anchors',i+1,len(selected),round(time.monotonic()-start,1),flush=True)
    counts=np.bincount(np.asarray(labels,dtype=int),minlength=4); print('Anchors per class',counts.tolist(),flush=True)
    # Save anchors before clustering, even if a rare class is insufficient. Do not silently relax gate.
    np.savez_compressed(a.out/'train_anchors.npz',features=np.asarray(samples,dtype=np.float32).reshape(-1,1024),labels=np.asarray(labels,dtype=np.int64))
    (a.out/'train_anchor_index.json').write_text(json.dumps(dict(split='training',manifest_sha256=MAN_SHA,selection_seed=11,per_class=a.per_class,records=records,counts=counts.tolist(),min_cam=.35,min_margin=.10,top_k=4),indent=2))
    bank=fit_bank(np.asarray(samples),np.asarray(labels),clusters=4); np.savez_compressed(a.out/'prototype_bank.npz',bank=bank,class_names=np.asarray(CLASSES))
    del teacher; torch.cuda.empty_cache()
    val=[]
    with zipfile.ZipFile(a.evidence) as z:
        index=json.loads(z.read('evidence_index.json')); assert index['checkpoint_sha256']==BEST_SHA and index['split']=='val' and len(index['records'])==300
        for i,r in enumerate(index['records']):
            raw=z.read('patches/'+r['id']+'.npz'); assert hashlib.sha256(raw).hexdigest()==r['sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as v: rgb=v['rgb']; assert rgb.shape==(224,224,3) and rgb.dtype==np.uint8
            f=features(tensor(Image.fromarray(rgb))); target=a.out/'tokens'/f"{r['id']}.npz"; np.savez_compressed(target,tokens=f.astype(np.float16))
            val.append(dict(id=r['id'],m1_sha256=r['sha256'],sha256=sha(target)))
            if (i+1)%25==0: print('Val UNI tokens',i+1,300,round(time.monotonic()-start,1),flush=True)
    meta=dict(schema=1,uni_revision=UNI_REV,uni_weights_sha256=sha(weights),teacher_sha256=BEST_SHA,manifest_sha256=MAN_SHA,m1_archive_sha256=M1_SHA,train_selected=len(selected),anchor_counts=counts.tolist(),bank_sha256=sha(a.out/'prototype_bank.npz'),token_shape=[14,14,1024],token_dtype='float16 storage; FP32 extraction; unit normalized',transform='224x224 identity geometry, RGB, ImageNet mean/std',timm=timm.__version__,torch=str(torch.__version__),elapsed_s=time.monotonic()-start,records=val)
    (a.out/'uni_index.json').write_text(json.dumps(meta,indent=2)); print({k:v for k,v in meta.items() if k!='records'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for key in ('archive','manifest','weights','evidence','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--per-class',type=int,default=96); main(p.parse_args())
