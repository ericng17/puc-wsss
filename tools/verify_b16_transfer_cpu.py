"""CPU toy orchestration check. Requires SSHR dir containing EXACT patched B10 and generated B12 trainers.
Not a real GPU or dataset check. Does exercise the actual train_phase functions.
"""
import argparse, importlib.util, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
import numpy as np
from PIL import Image

class ToyNet(nn.Module):
    def __init__(self,n_class):
        super().__init__();self.head=nn.Conv2d(3,n_class,1)
        with torch.no_grad(): self.head.weight.fill_(1.);self.head.bias.fill_(3.)
    def forward(self,x):
        a=self.head(x);z=a.mean((-2,-1));return z,z,z,z,z.sigmoid(),a,a,a,a,x
    def get_parameter_groups(self): return [list(self.parameters()),[],[],[]]


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sshr-root',required=True,type=Path);a=p.parse_args();root=a.sshr_root.resolve();sys.path.insert(0,str(root))
    from puc_engine.prepare_b16 import generate
    from puc_engine.contract import sha256
    from contextlib import ExitStack
    assert (root/'train_b16.py').read_text()==generate((root/'train_puc.py').read_text())
    b10=load(root/'train_puc.py','b10_test');b12=load(root/'train_b16.py','b12_test')
    torch.set_num_threads(2);sys.modules['toy_test_model']=SimpleNamespace(Net=ToyNet)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        t=Path(tmp);train=t/'train';train.mkdir();ids=[f'patch{i}-[1 1 1 1].png' for i in range(4)]
        for i in ids:
            rgb=np.full((16,16,3),35,np.uint8);rgb[3:13,3:13]=220;Image.fromarray(rgb).save(train/i)
        manifest=t/'manifest.csv';manifest.write_text('image_id,TE,NEC,LYM,TAS\n'+'\n'.join(i+','+','.join(map(str,row)) for i,row in zip(ids,np.eye(4,dtype=int)))+'\n')
        prior=t/'prior.json';prior.write_text(json.dumps(dict(manifest_sha256=sha256(manifest),class_names=['TE','NEC','LYM','TAS'],n_samples=4,prior=[.5]*4,observed_rate=[.25]*4)))
        weights=t/'init.pth';torch.save(ToyNet(4).state_dict(),weights)
        kwargs=dict(seed=11,network='toy_test_model',n_class=4,amp_dtype='none',trainroot=str(train),valroot=str(t/'val'),manifest=str(manifest),dataset='luad',prior_json=str(prior),img_size=16,pu_loss='logistic',weights=str(weights),init_sha256=sha256(weights),dataset_revision='synthetic',eval_every=1,infer_thr=None,cam_w_28_1=.6,cam_w_28_2=.2,cam_w_deep=.2,train_cls_thr=.2,batch_size=4,num_workers=0,max_epoches=25,lr=.001,wt_dec=.0005,grad_clip=5.,loss_w_56=.1,loss_w_28_1=.15,loss_w_28_2=.25,loss_w_deep=.5,save_checkpoints=True,save_last_k_checkpoints=0,checkpoint_name='stage1_last.pth',smoke_batches=0,session_hours=0)
        for obj,attr,replacement in [(nn.Module,'cuda',lambda self,*a,**k:self),(torch.Tensor,'cuda',lambda self,*a,**k:self),(torch.cuda,'get_rng_state_all',lambda:[]),(torch.cuda,'set_rng_state_all',lambda _:None),(torch.cuda,'synchronize',lambda:None)]:stack.enter_context(patch.object(obj,attr,replacement))
        def validate(*a,**k): torch.rand(1);return {'Mean IoU':.25,'Mean Dice':.4}
        stack.enter_context(patch.object(b10,'test_phase',validate));stack.enter_context(patch.object(b12,'test_phase',validate))
        def run(trainer,folder,method,resume=None,session_epochs=0,fork=False,smoke=0):
            args=SimpleNamespace(**dict(kwargs,save_folder=str(folder),resume=resume,session_epochs=session_epochs,method=method,warmup_fork=fork,smoke_batches=smoke,save_checkpoints=not smoke))
            trainer.train_phase(args)
            if smoke: assert not (folder/'training_resume.pth').exists();return
            return torch.load(folder/'training_resume.pth',map_location='cpu',weights_only=False)
        a=run(b10,t/'a','ablation1',session_epochs=15)
        assert a['epoch']==15 and a['global_step']==15
        ck=str(t/'a'/'training_resume.pth');old_hash=sha256(ck)
        run(b12,t/'smoke','fixedcorr',ck,fork=True,smoke=1)
        assert sha256(ck)==old_hash
        direct=run(b12,t/'direct','fixedcorr',ck,2,True)
        first=run(b12,t/'split','fixedcorr',ck,1,True)
        resumed=run(b12,t/'split','fixedcorr',str(t/'split'/'training_resume.pth'),1)
        assert first['epoch']==16 and first['ema']['num_updates']==1
        assert first['aux_weighting']['raw_corr'].item()==0 and resumed['aux_weighting']['raw_corr'].item()==0
        assert resumed['puc_contract']['correction_weighting']['coefficient']==1.0
        assert resumed['puc_contract']['method']=='fixedcorr'
        assert 'pathology' not in resumed['puc_contract']
        assert resumed['epoch']==17 and resumed['global_step']==17 and resumed['ema']['num_updates']==2
        for key in ('model','aux_weighting'):
            assert all(torch.equal(resumed[key][n],v) for n,v in direct[key].items())
        assert all(torch.equal(resumed['ema']['teacher'][n],v) for n,v in direct['ema']['teacher'].items())
        for k in ('torch_rng','loader_rng'):assert torch.equal(resumed[k],direct[k])
        assert resumed['optimizer']['param_groups']==direct['optimizer']['param_groups']
        for pid,states in resumed['optimizer']['state'].items():
            assert all(torch.equal(v,direct['optimizer']['state'][pid][k]) for k,v in states.items())
        assert len(resumed['eval_history'])==17 and sha256(ck)==old_hash
        for ep in (16,17):
            for name in (f'aux_epoch_{ep:04d}.json',f'recovered_epoch_{ep:04d}.jsonl'):
                assert (t/'direct'/name).read_text()==(t/'split'/name).read_text()
        print('B16 CPU toy orchestration PASS: exact B10 warm-up, isolated smoke, fork, and split vs uninterrupted active run')

if __name__=='__main__':main()
