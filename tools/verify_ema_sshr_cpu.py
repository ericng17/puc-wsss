"""Optional B04 check on verified SSHR with synthetic images, random weights."""
import argparse
import sys
from pathlib import Path
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sshr-root', required=True, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.sshr_root.resolve()))
    from puc_engine.prepare_sshr import check_tree, generate
    from puc_engine.ema_teacher import WarmupEMA
    from puc_engine.objective import ClasswiseNNPU, classification_loss
    check_tree(args.sshr_root)
    generate((args.sshr_root/'train_sshr.py').read_text(encoding='utf-8'))
    from network.resnet38_cls import Net
    from tool.torchutils import PolyOptimizer
    torch.set_num_threads(2); torch.manual_seed(11)
    student = Net(n_class=4); student.train()
    ema = WarmupEMA(1,.99)
    assert not ema.begin_epoch(0, student)
    assert ema.begin_epoch(1, student)
    x = torch.randn(2,3,32,32)
    labels = torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,0.]])
    t = ema.predict(x)
    assert len(t)==10 and all(not v.requires_grad for v in t)
    assert all(not p.requires_grad for p in ema.teacher.parameters())
    print('Actual SSHR Teacher forward: 4 logits, 4 CAMs, no gradients PASS', flush=True)
    # Update only the deep classification head in this small CPU smoke to limit RAM.
    # Actual GPU integration uses the unchanged agreed SSHR optimizer groups.
    for name, param in student.named_parameters():
        param.requires_grad_(name=='fc8.weight')
    optimizer = PolyOptimizer([student.fc8.weight], lr=.01, weight_decay=.0005, max_step=2)
    old = ema.teacher.fc8.weight.detach().clone()
    criterion = ClasswiseNNPU([.5]*4,[.25]*4)
    loss = classification_loss(student(x)[:4], labels, (.1,.15,.25,.5), criterion)
    optimizer.zero_grad(); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(student.fc8.weight.grad).all()
    before = optimizer.global_step
    optimizer.step()
    assert ema.after_optimizer_step(student, step_succeeded=optimizer.global_step > before)
    expected = torch.lerp(old, student.fc8.weight.detach(), .01)
    assert not torch.equal(old, student.fc8.weight.detach())
    assert torch.allclose(ema.teacher.fc8.weight, expected)
    assert all(p.grad is None for p in ema.teacher.parameters())
    print(f'Actual SSHR nnPU head update + EMA PASS; loss={loss.item():.6f}; updates={ema.num_updates}', flush=True)

if __name__ == '__main__':
    main()
