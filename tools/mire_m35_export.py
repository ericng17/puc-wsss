"""Export BCE evidence from cached RGB only; resumable, never edits input."""
import argparse,json,time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tools.mire_export_sshr import sha,normalize
WEIGHTS_SHA='4f717427d7e493e634c2e31fb363945051566c3ad14a716cf25b6f633712cb7e'

def extract(model,x,amp):
    feats=[]
    def hook(_m,_a,out):
        if not feats: feats.append(F.adaptive_avg_pool2d(out.detach().float(),(16,16)).permute(0,2,3,1).cpu().numpy())
    h=model.hfrm_56.register_forward_hook(hook); maps=[[],[],[]]; raw=[[],[],[]]; probs=[]
    try:
        with torch.inference_mode(),torch.autocast(x.device.type,dtype=amp,enabled=amp is not None):
            for flip in [(),(3,),(2,)]:
                _,a,b,c,p=model.forward_cam(torch.flip(x,flip) if flip else x)
                with torch.autocast(x.device.type,enabled=False):
                    for j,v in enumerate([a,b,c]):
                        v=v.float(); u=F.interpolate(v,size=(224,224),mode='bilinear',align_corners=False)
                        raw[j].append(torch.flip(v,flip) if flip else v); maps[j].append(torch.flip(u,flip) if flip else u)
                    probs.append(p.float())
    finally: h.remove()
    heads=[torch.stack(v).mean(0).cpu().numpy() for v in maps]; native=[torch.stack(v).mean(0).cpu().numpy() for v in raw]; prob=torch.stack(probs).mean(0).cpu().numpy()
    return [dict(cam=.6*normalize(heads[0][i])+.2*normalize(heads[1][i])+.2*normalize(heads[2][i]),raw_28_1=native[0][i],raw_28_2=native[1][i],raw_deep=native[2][i],prob=prob[i],features=feats[0][i]) for i in range(len(x))]

def run(a):
    assert sha(a.weights)==WEIGHTS_SHA,'checkpoint mismatch'
    sys.path.insert(0,str(a.source.resolve())); from network.resnet38_cls import Net_CAM
    idx=json.loads((a.evidence/'evidence_index.json').read_text()); obs=json.loads((a.evidence/'observed_val.json').read_text()); assert idx['class_names']==['TE','NEC','LYM','TAS'] and len(idx['records'])==300 and obs['seed']==11 and obs['nominal_missing_rate']==.3
    rows={r['id']:r for r in idx['records']}; ordered=sorted(obs['records'],key=lambda r:r['id']); assert [r['partition'] for r in ordered]==['development']*100+['diagnostic']*200 and set(rows)=={r['id'] for r in ordered}
    assert a.out.resolve()!=a.evidence.resolve(),'refusing to overwrite original evidence'
    a.out.mkdir(parents=True,exist_ok=True); (a.out/'patches').mkdir(exist_ok=True)
    meta=dict(schema=1,split='val',class_names=idx['class_names'],checkpoint_sha256=WEIGHTS_SHA,source_files={str(p.relative_to(a.source)):sha(p) for p in sorted((a.source/'network').glob('*.py'))},dataset_revision=idx['dataset_revision'],a1_index_sha256=sha(a.evidence/'evidence_index.json'),amp=a.amp,device=a.device,batch_size=a.batch_size,torch_version=torch.__version__,cam_source='BCE TTA float32 interpolation and mean, unmasked',feature_source='identity HFRM-56 pooled 16x16')
    manifest=a.out/'evidence_index.json'; old=json.loads(manifest.read_text()) if manifest.exists() else None
    if old: assert all(old[k]==v for k,v in meta.items()),'resume config mismatch'
    records={r['id']:r for r in old['records']} if old else {}; assert all(sha(a.out/'patches'/f'{k}.npz')==r['sha256'] for k,r in records.items())
    todo=[r['id'] for r in ordered if (a.partition=='all' or r['partition']==a.partition) and r['id'] not in records]; t=time.monotonic()
    model=Net_CAM(n_class=4); model.load_state_dict(torch.load(a.weights,map_location='cpu',weights_only=True),strict=True); model.eval(); model.to(a.device,memory_format=torch.channels_last)
    mean=torch.tensor([.485,.456,.406],device=a.device)[None,:,None,None]; std=torch.tensor([.229,.224,.225],device=a.device)[None,:,None,None]; amp=torch.bfloat16 if a.amp=='bf16' else None
    for j in range(0,len(todo),a.batch_size):
        if a.seconds and time.monotonic()-t>a.seconds: break
        ids=todo[j:j+a.batch_size]; rgbs=[]
        for k in ids:
            path=a.evidence/'patches'/f'{k}.npz'; assert sha(path)==rows[k]['sha256']
            with np.load(path,allow_pickle=False) as z: rgb=z['rgb']; assert rgb.shape==(224,224,3) and rgb.dtype==np.uint8; rgbs.append(rgb)
        x=torch.from_numpy(np.stack(rgbs)).to(a.device).permute(0,3,1,2).float()/255; x=((x-mean)/std).contiguous(memory_format=torch.channels_last)
        for k,rgb,d in zip(ids,rgbs,extract(model,x,amp)):
            assert all(np.isfinite(v).all() for v in d.values()) and d['cam'].shape==(4,224,224) and d['features'].shape==(16,16,256)
            p=a.out/'patches'/f'{k}.npz'; tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**d,rgb=rgb); tmp.replace(p); records[k]=dict(id=k,filename=rows[k]['filename'],shape=[224,224],sha256=sha(p),a1_sha256=rows[k]['sha256'])
        tmp=manifest.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(meta,records=sorted(records.values(),key=lambda r:r['id'])),indent=2)); tmp.replace(manifest)
        print(f'BCE exported {len(records)}/300; {time.monotonic()-t:.1f}s this session',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); [p.add_argument('--'+k,type=Path,required=True) for k in ('source','weights','evidence','out')]; p.add_argument('--device',choices=['cpu','cuda'],default='cuda'); p.add_argument('--amp',choices=['bf16','none'],default='bf16'); p.add_argument('--partition',choices=['development','diagnostic','all'],default='development'); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--seconds',type=float,default=0); a=p.parse_args(); assert a.batch_size>0; run(a)
