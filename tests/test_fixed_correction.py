import pytest
import torch
from puc_engine.ablation2 import Ablation2Config, AuxiliaryWeighting
from puc_engine.fixed_correction import FixedCorrectionWeighting, correction_contract

@pytest.mark.parametrize('cons_active',[False,True])
@pytest.mark.parametrize('corr_active',[False,True])
def test_formula_and_gradients(cons_active,corr_active):
    m=FixedCorrectionWeighting(Ablation2Config())
    ref=AuxiliaryWeighting(Ablation2Config())
    with torch.no_grad():
        m.raw_cons.fill_(-1.3); ref.raw_cons.copy_(m.raw_cons)
        m.raw_corr.fill_(-5.)
    pu,cons,corr=[torch.tensor(x,requires_grad=True) for x in (.4,.01,.05)]
    loss=m(pu,cons,corr,cons_active=cons_active,corr_active=corr_active)
    expected=ref(pu,cons,corr,cons_active=cons_active,corr_active=False)+(corr if corr_active else 0)
    assert torch.equal(loss,expected)
    loss.backward()
    assert pu.grad==1 and m.raw_corr.grad is None
    assert (m.raw_cons.grad is not None)==cons_active
    assert (corr.grad is not None)==corr_active
    if corr_active: assert corr.grad==1
    assert m.coefficient('corr')==1 and torch.equal(m.coefficient('cons'),ref.coefficient('cons'))

def test_optimizer_and_state_roundtrip():
    m=FixedCorrectionWeighting(Ablation2Config()); opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9)
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        m(torch.tensor(.4),torch.tensor(.01),torch.tensor(.05),cons_active=True,corr_active=True).backward();opt.step()
    assert m.raw_corr.item()==0 and m.raw_corr not in opt.state and m.raw_cons.item()!=0
    n=FixedCorrectionWeighting(Ablation2Config());n.load_state_dict(m.state_dict(),strict=True)
    assert n.coefficient('corr')==1 and torch.equal(n.raw_cons,m.raw_cons)
    assert correction_contract()['uncertainty_regularizer'] is False
    assert AuxiliaryWeighting(Ablation2Config()).raw_corr.requires_grad

@pytest.mark.parametrize('cfg',[Ablation2Config(weighting='fixed'),Ablation2Config(lambda_corr=.5)])
def test_invalid_config(cfg):
    with pytest.raises(ValueError): FixedCorrectionWeighting(cfg)
