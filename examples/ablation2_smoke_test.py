"""Quick standalone CPU smoke, no SSHR checkout required."""
import torch
from torch import nn
from puc_engine.ablation2 import Ablation2Config, AuxiliaryWeighting, ablation2_batch, AuxiliaryMeter
from puc_engine.ema_teacher import WarmupEMA
from puc_engine.objective import ClasswiseNNPU

class ToySSHR(nn.Module):
    def __init__(self):
        super().__init__(); self.head=nn.Conv2d(3,4,1)
        with torch.no_grad(): self.head.weight.fill_(1.);self.head.bias.fill_(3.)
    def forward(self,x):
        a=self.head(x);z=a.mean((-2,-1));return z,z,z,z,z.sigmoid(),a,a,a,a,x

def main():
    torch.set_num_threads(2); torch.manual_seed(11)
    student=ToySSHR();cfg=Ablation2Config(warmup_epochs=1,confidence_threshold=.5,quarter_turn=True)
    ema=WarmupEMA(cfg.warmup_epochs,cfg.decay);w=AuxiliaryWeighting(cfg)
    optimizer=torch.optim.SGD([*student.parameters(),*w.parameters()],lr=.01)
    x=torch.full((2,3,8,8),-1.);x[:,:,1:6,1:6]=2.
    y=torch.tensor([[1.,0,1,0],[0,1,0,0]])
    criterion=ClasswiseNNPU([.5]*4,[.25]*4)
    for ep in range(3):
        ema.begin_epoch(ep,student);optimizer.zero_grad(set_to_none=True)
        r=ablation2_batch(student,x,y,criterion,(.1,.15,.25,.5),ema,w)
        r.total.backward();optimizer.step();ema.after_optimizer_step(student,step_succeeded=True)
        meter=AuxiliaryMeter(('TE','TAS','LYM','NEC'));meter.update(r,y,['a','b']);s=meter.summary(ema,w)
        print(f'Epoch {ep+1} active={ema.active} updates={ema.num_updates} accepted={sum(s["accepted"])} total={r.total.item():.6f}')
        if ep==0: assert r.total==r.pu and not ema.active
        else: assert sum(s['accepted'])>0 and all(p.grad is None for p in ema.teacher.parameters())
    assert ema.num_updates==2
    print('B07 Ablation 2 smoke PASS')

if __name__=='__main__': main()
