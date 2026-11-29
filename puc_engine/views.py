"""Paired views from a shared, already normalized SSHR batch (B05).

Only whole-patch bijective geometry: no crops, cutout, or changed labels.
All geometry metadata lives on CPU as immutable Python objects.
"""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class Geometry:
    """Forward: CCW quarter-turn, then horizontal/vertical flip."""
    k: int = 0
    hflip: bool = False
    vflip: bool = False

    def __post_init__(self):
        if type(self.k) is not int or not 0 <= self.k <= 3:
            raise ValueError('k must be an integer in [0,3]')
        if type(self.hflip) is not bool or type(self.vflip) is not bool:
            raise TypeError('flip flags must be bool')


def transform_batch(x, geometry, *, inverse=False):
    """Apply/invert per-sample geometry on BCHW images or CAMs; differentiable."""
    if x.ndim != 4 or x.shape[0] == 0 or len(geometry) != x.shape[0]:
        raise ValueError('Expected nonempty BCHW and one Geometry per sample')
    out = []
    for a, g in zip(x.unbind(0), geometry):
        if not isinstance(g, Geometry):
            raise TypeError('Expected Geometry objects')
        if g.k % 2 and a.shape[-2] != a.shape[-1]:
            raise ValueError('Odd quarter-turn requires square images/CAMs')
        if not inverse and g.k:
            a = torch.rot90(a, g.k, (-2, -1))
        if g.hflip:
            a = a.flip(-1)
        if g.vflip:
            a = a.flip(-2)
        if inverse and g.k:
            a = torch.rot90(a, -g.k, (-2, -1))
        out.append(a)
    return torch.stack(out)


@dataclass(frozen=True)
class PairedViews:
    weak: torch.Tensor
    strong: torch.Tensor
    geometry: tuple


def make_views(x, *, brightness=.10, contrast=.10, saturation=.10,
               flip_prob=.5, quarter_turn=False, generator=None,
               mean=(.485,.456,.406), std=(.229,.224,.225)):
    """Weak = base SSHR view; strong = relative geometry + mild RGB jitter.

    x is normalized float BCHW (ImageNet by default). RNG is CPU; pass a
    CPU Generator or use the checkpointed global CPU RNG. No label access.
    Jitter is performed in RGB [0,1], not normalized space.
    """
    if x.ndim != 4 or x.shape[1] != 3 or not x.shape[0] or not x.is_floating_point():
        raise ValueError('Expected nonempty floating BCHW RGB tensor')
    for v in (brightness, contrast, saturation, flip_prob):
        if not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError('Jitter magnitudes and flip_prob must be in [0,1]')
    if quarter_turn and x.shape[-2] != x.shape[-1]:
        raise ValueError('quarter_turn requires square inputs')
    if len(mean)!=3 or len(std)!=3 or not all(math.isfinite(v) for v in (*mean,*std)) or min(std)<=0:
        raise ValueError('Invalid normalization')
    if generator is not None and generator.device.type != 'cpu':
        raise ValueError('Use a CPU torch.Generator')
    n=x.shape[0]
    draws=torch.rand(n,5, generator=generator, device='cpu')
    ks=torch.randint(4,(n,),generator=generator,device='cpu').tolist() if quarter_turn else [0]*n
    geom=tuple(Geometry(k, bool(r[0]<flip_prob), bool(r[1]<flip_prob)) for k,r in zip(ks,draws))
    strong=transform_batch(x,geom)
    if brightness or contrast or saturation:
        m=x.new_tensor(mean,dtype=torch.float32).view(1,3,1,1)
        s=x.new_tensor(std,dtype=torch.float32).view(1,3,1,1)
        rgb=(strong.float()*s+m).clamp(0,1)
        factors=draws[:,2:].to(device=x.device,dtype=torch.float32)
        b,c,sa=(1+(2*factors[:,i]-1)*v for i,v in enumerate((brightness,contrast,saturation)))
        rgb=(rgb*b[:,None,None,None]).clamp(0,1)
        luma_weights=rgb.new_tensor((.299,.587,.114)).view(1,3,1,1)
        center=(rgb*luma_weights).sum(1,keepdim=True).mean((-2,-1),keepdim=True)
        rgb=(center+c[:,None,None,None]*(rgb-center)).clamp(0,1)
        gray=(rgb*luma_weights).sum(1,keepdim=True)
        rgb=(gray+sa[:,None,None,None]*(rgb-gray)).clamp(0,1)
        strong=((rgb-m)/s).to(x.dtype)
    return PairedViews(x,strong,geom)
