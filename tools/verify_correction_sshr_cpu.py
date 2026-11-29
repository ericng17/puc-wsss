"""Optional B06 smoke on the verified old SSHR snapshot, synthetic inputs."""
import argparse
import sys
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sshr-root',required=True,type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(args.sshr_root.resolve()))
    from puc_engine.prepare_sshr import check_tree, generate
    check_tree(args.sshr_root)
    generate((args.sshr_root/'train_sshr.py').read_text(encoding='utf-8'))
    from network.resnet38_cls import Net
    from puc_engine.ema_teacher import WarmupEMA
    from puc_engine.views import make_views
    from puc_engine.consistency import sshr_outputs, presence_gate, cam_consistency
    from puc_engine.label_correction import recover_positives, correction_loss
    from puc_engine.objective import ClasswiseNNPU, classification_loss
    torch.set_num_threads(2); torch.manual_seed(11)
    student=Net(n_class=4); student.train()
    ema=WarmupEMA(1,.99)
    ema.begin_epoch(0,student); ema.begin_epoch(1,student)
    # Only the four classification heads receive gradients in this CPU check.
    for name,p in student.named_parameters():
        p.requires_grad_(name.split('.')[0] in ('ic_56','ic1','ic2','fc8'))
    opt=torch.optim.SGD([p for p in student.parameters() if p.requires_grad],lr=.01)
    rgb=torch.rand(2,3,32,32)
    x=(rgb-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    views=make_views(x,quarter_turn=True,generator=torch.Generator().manual_seed(11))
    labels=torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,0.]])
    tl,tc=sshr_outputs(ema.predict(views.weak)); sl,sc=sshr_outputs(student(views.strong))
    tl_strong,tc_strong=sshr_outputs(ema.predict(views.strong))
    recovered=recover_positives(labels,tl[-1],tl_strong[-1],tc[-1],tc_strong[-1],views.geometry)
    corr=correction_loss(sl,labels,recovered)
    assert not (recovered.accepted & (labels==1)).any()
    # Threshold 0 makes observed pairs eligible on random-weight synthetic smoke only.
    gate=presence_gate(labels,tl[-1],observed_threshold=0.)
    cons,stats=cam_consistency(sc,tc,views.geometry,gate,return_stats=True)
    pu=classification_loss(sl,labels,(.1,.15,.25,.5),ClasswiseNNPU([.5]*4,[.25]*4))
    opt.zero_grad(); (pu+cons+corr).backward()
    assert torch.isfinite(corr)
    assert torch.isfinite(cons) and cons>0 and stats['eligible_count']==3
    for name,p in student.named_parameters():
        if p.requires_grad: assert p.grad is not None and torch.isfinite(p.grad).all()
    assert all(p.grad is None for p in ema.teacher.parameters())
    opt.step(); ema.after_optimizer_step(student,step_succeeded=True)
    print('Actual SSHR CAM shapes:',[tuple(a.shape) for a in sc])
    print(f'PU={pu.item():.6f} consistency={cons.item():.6f} eligible={stats["eligible_count"].item()} EMA updates={ema.num_updates}')
    print(f'Correction={corr.item():.6f} accepted={recovered.accepted.sum().item()}')
    print('Actual SSHR B06 forward/backward + EMA PASS')

if __name__=='__main__':
    main()
