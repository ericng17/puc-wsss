"""Exercise generated CUDA trainer's orchestration on CPU using an explicit toy model.
The CUDA calls are mocked ONLY in this test process; not a CUDA or AMP test.
Actual SSHR transforms, manifest contract and PolyOptimizer are used.
"""
import argparse
from pathlib import Path
import sys
import importlib.util
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import torch
from torch import nn
from PIL import Image
import numpy as np


class ToyNet(nn.Module):
    def __init__(self,n_class):
        super().__init__();self.head=nn.Conv2d(3,n_class,1)
        with torch.no_grad(): self.head.weight.fill_(1.);self.head.bias.fill_(3.)
    def forward(self,x):
        a=self.head(x);z=a.mean((-2,-1));return z,z,z,z,z.sigmoid(),a,a,a,a,x
    def get_parameter_groups(self): return [list(self.parameters()),[],[],[]]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sshr-root',type=Path,required=True);a=p.parse_args()
    root=a.sshr_root.resolve();sys.path.insert(0,str(root))
    from puc_engine.prepare_sshr import check_tree
    from puc_engine.prepare_sshr_v2 import generate
    from puc_engine.contract import sha256
    check_tree(root)
    dest=root/'train_puc_v2.py';content=generate((root/'train_sshr.py').read_text(encoding='utf-8'))
    if dest.exists() and dest.read_text(encoding='utf-8')!=content: raise ValueError('Regenerate trainer or use fresh verified checkout')
    dest.write_text(content,encoding='utf-8',newline='\n')
    spec=importlib.util.spec_from_file_location('b07_generated',dest);trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer)
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        t=Path(tmp);train=t/'train';train.mkdir()
        ids=[f'patch{i}-[1 1 1 1].png' for i in range(4)]
        for i in ids:
            rgb=np.full((16,16,3),35,np.uint8);rgb[3:13,3:13]=220;Image.fromarray(rgb).save(train/i)
        manifest=t/'manifest.csv';manifest.write_text('image_id,TE,TAS,LYM,NEC\n'+'\n'.join(i+','+','.join(map(str,row)) for i,row in zip(ids,np.eye(4,dtype=int)))+'\n')
        prior=t/'prior.json';prior.write_text(json.dumps(dict(manifest_sha256=sha256(manifest),class_names=['TE','TAS','LYM','NEC'],n_samples=4,prior=[.5]*4,observed_rate=[.25]*4)))
        weights=t/'init.pth';torch.save(ToyNet(4).state_dict(),weights)
        kwargs=dict(seed=11,network='toy_test_model',n_class=4,amp_dtype='none',trainroot=str(train),manifest=str(manifest),dataset='luad',prior_json=str(prior),img_size=16,method='ablation2',pu_loss='logistic',weights=str(weights),init_sha256=sha256(weights),dataset_revision='synthetic',eval_every=0,infer_thr=None,cam_w_28_1=.6,cam_w_28_2=.2,cam_w_deep=.2,train_cls_thr=.2,batch_size=2,num_workers=0,max_epoches=3,lr=.01,wt_dec=.0005,loss_w_56=.1,loss_w_28_1=.15,loss_w_28_2=.25,loss_w_deep=.5,save_checkpoints=True,save_last_k_checkpoints=0,checkpoint_name='stage1_last.pth',smoke_batches=0,session_hours=0,warmup_epochs=1,ema_decay=.99,aux_weighting='uncertainty',lambda_cons=1.,lambda_corr=1.,observed_threshold=.5,confidence_threshold=[.5],stability_threshold=[.6],brightness=.1,contrast=.1,saturation=.1,flip_prob=.5,quarter_turn=True)
        sys.modules['toy_test_model']=SimpleNamespace(Net=ToyNet)
        with patch.object(nn.Module,'cuda',lambda self,*args,**kwargs:self),patch.object(torch.Tensor,'cuda',lambda self,*args,**kwargs:self),patch.object(torch.cuda,'get_rng_state_all',return_value=[]),patch.object(torch.cuda,'set_rng_state_all',return_value=None):
            def run(folder,resume=None,session_epochs=0):
                args=SimpleNamespace(**kwargs,save_folder=str(folder),resume=resume,session_epochs=session_epochs)
                trainer.train_phase(args)
                return torch.load(folder/'training_resume.pth',map_location='cpu',weights_only=False)
            full=run(t/'full');a=run(t/'split',session_epochs=1)
            assert a['epoch']==1 and a['ema']['teacher'] is None
            b=run(t/'split',str(t/'split'/'training_resume.pth'),session_epochs=1)
            assert b['epoch']==2 and b['ema']['num_updates']==2
            c=run(t/'split',str(t/'split'/'training_resume.pth'))
            assert c['epoch']==3 and c['ema']['num_updates']==4
            for key in ('model','aux_weighting'):
                assert all(torch.equal(c[key][n],v) for n,v in full[key].items())
            assert all(torch.equal(c['ema']['teacher'][n],v) for n,v in full['ema']['teacher'].items())
            assert c['global_step']==full['global_step']==6
            for ep in range(1,4):
                assert (t/'split'/f'aux_epoch_{ep:04d}.json').read_text()==(t/'full'/f'aux_epoch_{ep:04d}.json').read_text()
                assert (t/'split'/f'recovered_epoch_{ep:04d}.jsonl').read_text()==(t/'full'/f'recovered_epoch_{ep:04d}.jsonl').read_text()
            assert (t/'split'/'recovered_epoch_0002.jsonl').stat().st_size>0
            print('Generated trainer CPU toy: uninterrupted == resumed; nonempty recovery audit PASS')

if __name__=='__main__': main()
