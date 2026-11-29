"""B07 optional smoke on verified old SSHR (CPU only; no real dataset)."""
import argparse
from pathlib import Path
import sys
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sshr-root',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.sshr_root.resolve()))
    from puc_engine.prepare_sshr import check_tree
    from puc_engine.prepare_sshr_v2 import generate
    from puc_engine.ablation2 import Ablation2Config, AuxiliaryWeighting, ablation2_batch, AuxiliaryMeter
    from puc_engine.ema_teacher import WarmupEMA
    from puc_engine.objective import ClasswiseNNPU, RiskMeter
    check_tree(args.sshr_root)
    generate((args.sshr_root/'train_sshr.py').read_text(encoding='utf-8'))
    from network.resnet38_cls import Net
    torch.set_num_threads(2);torch.manual_seed(11)
    student=Net(n_class=4);student.train()
    for name,p in student.named_parameters():
        p.requires_grad_(name.split('.')[0] in ('ic_56','ic1','ic2','fc8'))
    cfg=Ablation2Config(warmup_epochs=1,observed_threshold=0.,quarter_turn=True)
    ema=WarmupEMA(cfg.warmup_epochs,cfg.decay);weighting=AuxiliaryWeighting(cfg)
    opt=torch.optim.SGD([p for p in student.parameters() if p.requires_grad]+list(weighting.parameters()),lr=.01)
    x=torch.randn(2,3,32,32);y=torch.tensor([[1.,0,1,0],[0.,1,0,0]])
    criterion=ClasswiseNNPU([.5]*4,[.25]*4);weights=(.1,.15,.25,.5)
    for ep in range(2):
        ema.begin_epoch(ep,student); opt.zero_grad(set_to_none=True)
        meter=AuxiliaryMeter(('TE','TAS','LYM','NEC'));risk=RiskMeter()
        result=ablation2_batch(student,x,y,criterion,weights,ema,weighting,risk_meter=risk)
        assert torch.isfinite(result.total)
        result.total.backward()
        assert all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None)
        if ema.active:
            assert result.eligible.sum()==3 and all(p.grad is None for p in ema.teacher.parameters())
        else:
            assert result.total==result.pu and all(p.grad is None for p in weighting.parameters())
        opt.step();ema.after_optimizer_step(student,step_succeeded=True);meter.update(result,y,['synthetic_a','synthetic_b'])
        print(f'Epoch {ep+1} active={ema.active} updates={ema.num_updates}',meter.summary(ema,weighting)['losses'])
        del result
    assert ema.num_updates==1
    print('Actual SSHR B07 warm-up + active forward/backward PASS')

if __name__=='__main__': main()
