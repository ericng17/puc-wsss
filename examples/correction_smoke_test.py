"""Synthetic candidates: accepted, low confidence, unstable, flat, observed."""
import torch
from puc_engine.views import Geometry, transform_batch
from puc_engine.label_correction import recover_positives, correction_loss


def main():
    # Five illustrative class entries, not actual LUAD results.
    observed=torch.tensor([[0.,0.,0.,0.,1.]])
    weak=torch.full((1,5,4,4),-1.)
    weak[:,:,:2,:]=7.
    weak[:,3]=3.  # flat high CAM, no localization evidence
    strong=weak.clone()
    strong[:,1]=-3.  # weak presence on second view
    strong[:,2]=weak[:,2].flip(-2)  # same score, different region
    geom=(Geometry(hflip=True),)
    r=recover_positives(observed,weak.mean((-2,-1)),strong.mean((-2,-1)),weak,transform_batch(strong,geom),geom)
    heads=[torch.zeros_like(observed,requires_grad=True) for _ in range(4)]
    loss=correction_loss(heads,observed,r); loss.backward()
    print('Observed:  ',observed.int().tolist())
    print('Accepted:  ',r.accepted.int().tolist())
    print('Confidence:',[round(x,4) for x in r.confidence[0].tolist()])
    print('Stability: ',r.stability[0].tolist())
    print('Evidence:  ',r.evidence[0].int().tolist())
    print(f'Correction loss: {loss.item():.6f}')
    assert r.accepted.tolist()==[[True,False,False,False,False]]
    assert all(z.grad[0,0]<0 and (z.grad[0,1:]==0).all() for z in heads)
    print('Pseudo-positive correction smoke PASS')

if __name__=='__main__':
    main()
