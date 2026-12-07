"""Frozen SSHR evidence exporter. Only reads RGB images and a trusted state dict.
Run with exact B11 SSHR source on PYTHONPATH. No label/mask is read here.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def normalize(cam):
    mn=cam.min(axis=(1,2),keepdims=True); mx=cam.max(axis=(1,2),keepdims=True)
    return (cam-mn)/(mx-mn+1e-8)


def extract(model, x, shape, amp):
    # Exact B11 TTA, relu CAMs and normalization; capture HFRM-56 on identity pass.
    feats=[]
    def hook(_module,_args,out):
        if not feats:
            feats.append(F.adaptive_avg_pool2d(out.detach().float(),(16,16))[0].permute(1,2,0).cpu().numpy())
    handle=model.hfrm_56.register_forward_hook(hook)
    maps=[[],[],[]]; native=[[],[],[]]; probs=[]
    try:
        with torch.inference_mode():
            for inp,back in [((),()),((3,),(2,)),((2,),(1,))]:
                t=torch.flip(x,inp) if inp else x
                with torch.autocast(device_type=x.device.type,dtype=amp,enabled=amp is not None):
                    _,a,b,c,y=model.forward_cam(t)
                    orig=[a,b,c]
                    up=[F.interpolate(v,shape,mode='bilinear',align_corners=False)[0] for v in orig]
                for j,(v,n) in enumerate(zip(up,orig)):
                    maps[j].append(torch.flip(v,back) if back else v)
                    q=n[0]; native[j].append(torch.flip(q,back) if back else q)
                probs.append(y)
    finally: handle.remove()
    heads=[torch.stack(v).mean(0).float().cpu().numpy() for v in maps]
    raw=[torch.stack(v).mean(0).float().cpu().numpy() for v in native]
    prob=torch.stack(probs).mean(0).float().cpu().numpy()[0]
    cam=.6*normalize(heads[0])+.2*normalize(heads[1])+.2*normalize(heads[2])
    result=dict(cam=cam,raw_28_1=raw[0],raw_28_2=raw[1],raw_deep=raw[2],prob=prob,features=feats[0])
    if cam.shape!=(4,*shape) or prob.shape!=(4,) or any(not np.isfinite(v).all() for v in result.values()): raise ValueError('invalid model output')
    return result


def main():
    from network.resnet38_cls import Net_CAM
    from torchvision.transforms import functional as TF, InterpolationMode
    p=argparse.ArgumentParser(); p.add_argument('--images',type=Path,required=True); p.add_argument('--weights',type=Path,required=True); p.add_argument('--expected-sha',required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--amp',choices=['bf16','none'],default='bf16'); p.add_argument('--device',choices=['cuda','cpu'],default='cuda'); a=p.parse_args()
    assert sha(a.weights)==a.expected_sha,'wrong best checkpoint'
    paths=sorted(a.images.glob('*.png')); assert len(paths)==300,'expected full LUAD val 300 images'
    a.out.mkdir(parents=True,exist_ok=False); (a.out/'patches').mkdir()
    model=Net_CAM(n_class=4); model.load_state_dict(torch.load(a.weights,map_location='cpu',weights_only=True),strict=True); model.eval(); model.to(a.device)
    amp=torch.bfloat16 if a.amp=='bf16' else None
    records=[]; start=time.monotonic()
    for i,path in enumerate(paths):
        with Image.open(path) as im: rgb=im.convert('RGB')
        arr=np.asarray(rgb); shape=arr.shape[:2]
        img=TF.resize(rgb,[224,224],interpolation=InterpolationMode.BILINEAR) if rgb.size!=(224,224) else rgb
        x=TF.normalize(TF.to_tensor(img),[.485,.456,.406],[.229,.224,.225])[None].to(a.device)
        payload=extract(model,x,shape,amp); payload['rgb']=arr
        key=hashlib.sha256(('LUAD-val:'+path.name).encode()).hexdigest()[:24]
        target=a.out/'patches'/f'{key}.npz'; np.savez_compressed(target,**payload)
        records.append(dict(id=key,filename=path.name,shape=list(shape),sha256=sha(target)))
        if (i+1)%25==0: print(f'Exported {i+1}/{len(paths)} | {time.monotonic()-start:.1f}s',flush=True)
    (a.out/'evidence_index.json').write_text(json.dumps(dict(schema=1,split='val',class_names=['TE','NEC','LYM','TAS'],checkpoint_sha256=a.expected_sha,amp=a.amp,records=records,elapsed_seconds=time.monotonic()-start,feature_source='SSHR identity HFRM-56 adaptive average pooling 16x16; not UNI',cam_source='B11 unmasked fused normalized TTA CAM, native raw TTA means also saved'),indent=2))
if __name__=='__main__': main()
