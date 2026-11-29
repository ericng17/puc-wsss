"""Synthetic demonstration of why CAM coordinates must be aligned."""
import torch
from puc_engine.views import Geometry, transform_batch
from puc_engine.consistency import cam_consistency, presence_gate


def main():
    torch.manual_seed(11)
    geometry=(Geometry(hflip=True), Geometry(k=1,vflip=True))
    teacher=tuple(torch.randn(2,4,n,n) for n in (8,4,4,2))
    student=tuple(transform_batch(a,geometry).requires_grad_() for a in teacher)
    labels=torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,0.]])
    gate=presence_gate(labels, torch.full_like(labels,2.))
    wrong=cam_consistency(student,teacher,(Geometry(),Geometry()),gate)
    right,stats=cam_consistency(student,teacher,geometry,gate,return_stats=True)
    print(f'Without alignment: {wrong.item():.8f}')
    print(f'With alignment:    {right.item():.8f}')
    print(f'Eligible pairs: {stats["eligible_count"].item()}')
    assert wrong>0 and right.item()==0
    right.backward()
    assert all(a.grad is not None for a in student)
    print('CAM alignment smoke PASS')

if __name__=='__main__':
    main()
