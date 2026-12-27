"""GPU only: export compact, fixed-fusion train evidence. No GT mask access."""
import argparse,io,json,time,sys,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from tools.mire_m4_io import *
from tools.mire_m4_core import compact
from mire_engine.uni_dense import unit
from tools.mire_m35_export import extract

def run(a):
    import torch,timm
    from huggingface_hub import hf_hub_download,HfApi
    assert torch.cuda.is_available() and a.batch_size>0 and sha(a.weights)==BCE_SHA
    if a.amp=='bf16' and not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 unsupported; explicitly select --amp none and use separate output')
    sys.path.insert(0,str(a.source.resolve())); from network.resnet38_cls import Net_CAM
    rows=manifest(a.manifest); bank=np.load(a.bank,allow_pickle=False)['bank']; assert bank.shape==(4,4,1024) and np.isfinite(bank).all()
    assert sha(a.bank)==a.bank_sha
    assert HfApi().model_info('MahmoodLab/UNI',revision=UNI_REV).sha==UNI_REV
    uw=Path(hf_hub_download('MahmoodLab/UNI','pytorch_model.bin',revision=UNI_REV)); assert sha(uw)==UNI_SHA
    meta=dict(schema=1,split='training',dataset_revision=DATA_REV,archive_sha256=sha(a.archive),manifest_sha256=MAN_SHA,checkpoint_sha256=BCE_SHA,uni_revision=UNI_REV,uni_weights_sha256=UNI_SHA,bank_sha256=a.bank_sha,probe_sha256=sha(a.probe),source=source_hashes(a.source),amp=a.amp,uni_precision='float32; unit normalize then fp16 storage equivalent',batch_size=a.batch_size,torch=str(torch.__version__),timm=timm.__version__,gpu=torch.cuda.get_device_name(),fusion=[2,1,2,2],partition='grid8',classes=CLASSES,core_sha256=sha(Path(__file__).with_name('mire_m4_core.py')))
    idx,rec=open_run(a.out,meta); assert set(rec)<={key_for(n) for n,_ in rows}
    todo=[(n,y) for n,y in rows if key_for(n) not in rec]; todo.sort(key=lambda r:key_for(r[0])); todo=todo[:a.limit] if a.limit else todo
    if not todo: print('No remaining patches in this invocation'); return
    teacher=Net_CAM(n_class=4); teacher.load_state_dict(torch.load(a.weights,map_location='cpu',weights_only=True),strict=True); teacher.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    uni=timm.create_model('vit_large_patch16_224',img_size=224,patch_size=16,init_values=1e-5,num_classes=0,dynamic_img_size=True); uni.load_state_dict(torch.load(uw,map_location='cpu',weights_only=True),strict=True); uni.eval().requires_grad_(False).cuda()
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]; std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]; amp=torch.bfloat16 if a.amp=='bf16' else None
    # Small development-only reproducibility probe, no GT or tuning. It catches
    # gross device/precision/model changes before spending quota on train export.
    with np.load(a.probe,allow_pickle=False) as z: probe={k:z[k] for k in z.files}
    probe_results=[]
    for i in range(0,len(probe['rgb']),a.batch_size):
        rgb=probe['rgb'][i:i+a.batch_size]; x=torch.from_numpy(rgb.copy()).cuda().permute(0,3,1,2).float()/255; x=((x-mean)/std).contiguous()
        with torch.inference_mode(),torch.autocast('cuda',enabled=False):
            tok=uni.forward_features(x); assert tok.shape==(len(rgb),197,1024)
            tok=unit(tok[:,1:].reshape(len(rgb),14,14,1024).float().cpu().numpy()).astype(np.float16)
        for j,(d,f) in enumerate(zip(extract(teacher,x.contiguous(memory_format=torch.channels_last),amp),tok)):
            k=i+j; d['rgb']=rgb[j]; q=compact(d,probe['observed'][k],f,bank)
            probe_results.append(dict(union_agreement=float((q['union']==probe['union'][k]).mean()),fused_top_agreement=float(((q['rank']&3)==probe['top'][k]).mean())))
    report=dict(n=len(probe_results),amp=a.amp,rows=probe_results,mean_union=float(np.mean([r['union_agreement'] for r in probe_results])),mean_top=float(np.mean([r['fused_top_agreement'] for r in probe_results])))
    report['passed']=min(report['mean_union'],report['mean_top'])>=.95
    atomic_json(a.out/'device_probe.json',report); print('Device probe:',report,flush=True)
    if not report['passed']: raise RuntimeError('Device probe differs from cached M3.5; stop before train export')
    t=time.monotonic(); initial=len(rec); last=t
    with zipfile.ZipFile(a.archive) as z:
        lookup=members(z,[n for n,_ in rows])
        for start in range(0,len(todo),a.batch_size):
            if a.seconds and time.monotonic()-t>=a.seconds: break
            batch=todo[start:start+a.batch_size]; rgbs=[]
            for name,y in batch:
                with Image.open(io.BytesIO(z.read(lookup[name]))) as im: rgb=np.array(im.convert('RGB'))
                if rgb.shape!=(224,224,3): raise ValueError(f'Bad RGB size for {key_for(name)}')
                rgbs.append(rgb)
            x=torch.from_numpy(np.stack(rgbs)).cuda().permute(0,3,1,2).float()/255; x=((x-mean)/std).contiguous()
            with torch.inference_mode(),torch.autocast('cuda',enabled=False):
                tok=uni.forward_features(x); assert tok.shape==(len(batch),197,1024) and uni.num_prefix_tokens==1
                tok=unit(tok[:,1:].reshape(len(batch),14,14,1024).float().cpu().numpy()).astype(np.float16)
            ds=extract(teacher,x.contiguous(memory_format=torch.channels_last),amp)
            for (name,y),rgb,d,f in zip(batch,rgbs,ds,tok):
                d['rgb']=rgb; assert all(np.isfinite(v).all() for v in d.values()); q=compact(d,y,f,bank); key=key_for(name); target=a.out/'patches'/f'{key}.npz'; atomic_npz(target,**q); rec[key]=dict(image_id=name,sha256=sha(target))
            # commit every batch: at most a batch repeated after interruption
            atomic_json(idx,dict(config=meta,records=rec))
            if time.monotonic()-last>=15 or start==0 or start+a.batch_size>=len(todo):
                elapsed=time.monotonic()-t; print(f'Export {len(rec)}/16678 | this session {(len(rec)-initial)/max(elapsed,1e-6):.2f} patches/s | {elapsed:.0f}s',flush=True); last=time.monotonic()
    print('Export stopped safely; completed:',len(rec),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); [p.add_argument('--'+k,type=Path,required=True) for k in ('archive','manifest','weights','source','bank','probe','out')]; p.add_argument('--bank-sha',required=True); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--amp',choices=['bf16','none'],default='bf16'); p.add_argument('--limit',type=int,default=0); p.add_argument('--seconds',type=float,default=0); run(p.parse_args())
