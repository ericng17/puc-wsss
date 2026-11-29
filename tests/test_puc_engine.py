import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from puc_engine.contract import load_contract, sha256
from puc_engine.objective import classification_loss, RiskMeter, ClasswiseNNPU
from puc_engine.prepare_sshr import generate

@pytest.fixture
def case(tmp_path):
    root=tmp_path/'train';root.mkdir()
    # Filename labels deliberately conflict with observed labels.
    ids=['b-[1 1 1 1].png','a-[1 1 1 1].png','c-[1 1 1 1].png','d-[1 1 1 1].png']
    for i in ids: (root/i).touch()
    manifest=tmp_path/'manifest.csv'
    manifest.write_text('image_id,TE,NEC,LYM,TAS\n'+'\n'.join(i+','+s for i,s in zip(ids,['1,0,0,0','0,1,0,0','0,0,1,1','0,0,0,0']))+'\n')
    prior=tmp_path/'prior.json'
    p=dict(manifest_sha256=sha256(manifest),class_names=['TE','NEC','LYM','TAS'],n_samples=4,prior=[.5]*4,observed_rate=[.25]*4)
    prior.write_text(json.dumps(p))
    return root,manifest,prior,p

def test_contract_alignment(case):
    root,m,p,_=case
    ids,s,info=load_contract(root,m,'luad',p)
    assert ids==sorted(ids) and s[0].tolist()==[0,1,0,0]
    assert info['all_zero_count']==1 and info['observed_rate']==[.25]*4

def test_extra_image(case):
    root,m,p,_=case;(root/'extra.png').touch()
    with pytest.raises(ValueError,match='image set mismatch'):load_contract(root,m,'luad',p)

def test_manifest_hash_mismatch(case):
    root,m,p,_=case;m.write_text(m.read_text().replace('1,0,0,0','0,0,0,0'))
    with pytest.raises(ValueError,match='provenance'):load_contract(root,m,'luad',p)

@pytest.mark.parametrize('key,value',[('observed_rate',[.3]*4),('prior',[.1]*4),('class_names',['NEC','LYM','TAS','TE']),('n_samples',5)])
def test_prior_mismatch(case,key,value):
    root,m,p,d=case;d[key]=value;p.write_text(json.dumps(d))
    with pytest.raises(ValueError):load_contract(root,m,'luad',p)

def test_bce_equivalence():
    heads=[torch.randn(4,4,requires_grad=True) for _ in range(4)]
    y=torch.eye(4); w=(.1,.15,.25,.5)
    expected=sum(a*F.multilabel_soft_margin_loss(x,y) for a,x in zip(w,heads))
    actual=classification_loss(heads,y,w)
    assert torch.equal(actual,expected)
    actual.backward();assert all(torch.isfinite(x.grad).all() for x in heads)

def test_nnpu_diagnostics_and_backward():
    heads=[torch.randn(4,4,requires_grad=True) for _ in range(4)]
    y=torch.tensor([[1.,1,0,0],[1,0,0,0],[0,1,1,0],[0,0,0,0]])
    criterion=ClasswiseNNPU([.7,.6,.3,.15],[.42,.36,.18,.09]);meter=RiskMeter()
    for _ in range(2):
        loss=classification_loss(heads,y,(.1,.15,.25,.5),criterion,meter);loss.backward()
    stats=meter.summary(['TE','NEC','LYM','TAS'])
    assert stats['batches']==2 and len(stats['heads'])==4
    assert stats['heads']['out_deep']['no_positive_fraction']==[0,0,0,1]
    assert all(torch.isfinite(x.grad).all() for x in heads)

def test_unrecognized_sshr_refused():
    with pytest.raises(ValueError,match='snapshot differs'):generate('print(1)')
