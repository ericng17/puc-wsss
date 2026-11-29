"""CPU example: four-head nnPU warm-up, EMA update and checkpoint restore."""
from copy import deepcopy
import torch
from torch import nn
from puc_engine.ema_teacher import WarmupEMA
from puc_engine.objective import ClasswiseNNPU, classification_loss


class TinyStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(8, 8)
        self.heads = nn.ModuleList(nn.Linear(8, 4) for _ in range(4))

    def forward(self, x):
        h = self.encoder(x).relu()
        return tuple(layer(h) for layer in self.heads)


def main():
    torch.manual_seed(11)
    student = TinyStudent(); optimizer = torch.optim.SGD(student.parameters(), lr=.01)
    ema = WarmupEMA(warmup_epochs=2, decay=.99)  # shortened demo only
    criterion = ClasswiseNNPU([.7,.6,.3,.15], [.42,.36,.18,.09])
    x = torch.randn(4, 8)
    labels = torch.tensor([[1.,1.,0.,0.],[1.,0.,0.,0.],[0.,1.,1.,0.],[1.,0.,0.,0.]])
    for ep in range(4):
        ema.begin_epoch(ep, student)
        student.train()
        loss = classification_loss(student(x), labels, (.1,.15,.25,.5), criterion)
        if ema.active:
            # Demonstrate teacher inference only. B05/B06 losses are NOT yet added.
            teacher_heads = ema.predict(x)
            assert all(not h.requires_grad for h in teacher_heads)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        ema.after_optimizer_step(student, step_succeeded=True)
        print(f'Epoch {ep+1}: teacher_active={ema.active}, ema_updates={ema.num_updates}, PU_loss={loss.item():.6f}')
    restored = WarmupEMA(2,.99)
    restored.load_state_dict(deepcopy(ema.state_dict()), student, next_epoch=4)
    assert torch.equal(restored.predict(x)[-1], ema.predict(x)[-1])
    print('EMA state restore PASS (synthetic; no CAM consistency or real training)')

if __name__ == '__main__':
    main()
