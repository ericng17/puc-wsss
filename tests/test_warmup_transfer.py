import copy
import pytest
import torch
from puc_engine.warmup_transfer import extend_optimizer_state, validate_warmup
from puc_engine.ema_teacher import WarmupEMA
from puc_engine.ablation2 import Ablation2Config, AuxiliaryWeighting


def dummy():
    recipe={'batch_size':4}
    state=dict(puc_contract={'method':'ablation1'},recipe=recipe,epoch=15,dataset_size=16678,global_step=62535,
               eval_history=[dict(epoch=i,val_mean_iou=i/100) for i in range(1,16)],best_val_miou=.15)
    for key in ('model','optimizer','scaler','python_rng','numpy_rng','torch_rng','cuda_rng','loader_rng'):
        state[key]={}
    return state,recipe


def test_boundary_ema():
    state,recipe=dummy(); e=WarmupEMA(); net=torch.nn.Linear(2,2)
    e.load_state_dict(validate_warmup(state,state['puc_contract'],recipe),net,next_epoch=15)
    assert not e.active and e.last_epoch==14
    assert e.begin_epoch(15,net) and e.num_updates==0
    for a,b in zip(net.parameters(),e.teacher.parameters()):
        assert torch.equal(a,b) and a.data_ptr()!=b.data_ptr() and not b.requires_grad

@pytest.mark.parametrize('key,value',[('epoch',20),('global_step',62534),('dataset_size',16677),('best_val_miou',.9),('eval_history',[])])
def test_reject_wrong_state(key,value):
    state,recipe=dummy();state[key]=value
    with pytest.raises(ValueError): validate_warmup(state,state['puc_contract'],recipe)


def test_optimizer_state_and_poly_schedule():
    # Actual SSHR PolyOptimizer is small and importable without CUDA.
    PolyOptimizer = pytest.importorskip("tool.torchutils").PolyOptimizer
    a=[torch.nn.Parameter(torch.tensor(1.)) for _ in range(4)]
    def groups(params): return [dict(params=[p],lr=(i+1)*.001,weight_decay=0.) for i,p in enumerate(params)]
    opt=PolyOptimizer(groups(a),lr=.001,weight_decay=.0005,max_step=104225)
    opt.global_step=62534
    for p in a:p.grad=torch.ones_like(p)
    opt.step(); saved=copy.deepcopy(opt.state_dict()); b=[torch.nn.Parameter(p.detach().clone()) for p in a]
    aux=AuxiliaryWeighting(Ablation2Config())
    fork=PolyOptimizer(groups(b)+[dict(params=list(aux.parameters()),lr=.001,weight_decay=0.)],lr=.001,weight_decay=.0005,max_step=104225)
    fork.load_state_dict(extend_optimizer_state(saved,fork.state_dict())); fork.global_step=62535
    for x,y in zip(a,b): x.grad=torch.ones_like(x);y.grad=torch.ones_like(y)
    opt.step();fork.step()
    assert opt.global_step==fork.global_step==62536
    assert [g['lr'] for g in opt.param_groups]==[g['lr'] for g in fork.param_groups[:4]]
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    assert all(p.item()==0 and p not in fork.state for p in aux.parameters())


def test_reject_wrong_recipe():
    state,recipe=dummy()
    with pytest.raises(ValueError):validate_warmup(state,{'method':'ablation2'},recipe)
    with pytest.raises(ValueError):validate_warmup(state,state['puc_contract'],{'batch_size':2})
