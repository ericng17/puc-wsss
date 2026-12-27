import numpy as np
import torch
from torch import nn
from tools.mire_m35_export import extract
from tools.mire_m35_evaluate import gated

class FakeCAM(nn.Module):
    def __init__(self):
        super().__init__(); self.hfrm_56=nn.Identity()
    def forward_cam(self,x):
        z=self.hfrm_56(x[:,0:1].repeat(1,256,1,1)); v=x[:,0:1].repeat(1,4,1,1)
        return v,v,v,v,torch.full((len(x),4),.6,device=x.device)

def test_export_tta_alignment_and_batch():
    m=FakeCAM(); x=torch.linspace(0,1,224*224).reshape(1,1,224,224).repeat(2,3,1,1)
    results=extract(m,x,None)
    assert len(results)==2 and len(m.hfrm_56._forward_hooks)==0
    for d in results:
        assert d['cam'].shape==(4,224,224) and d['features'].shape==(16,16,256)
        assert np.allclose(d['cam'][0],x[0,0].numpy(),atol=2e-6)
        assert np.allclose(d['prob'],.6)

def test_gating_fallback_and_observed_union():
    d={'prob':np.array([.1,.15,.05,.03]),'cam':np.array([[[.5]],[[.1]],[[.9]],[[.2]]])}
    assert gated(d).item()==1
    assert gated(d,np.array([0,0,1,0])).item()==2
