"""M3.3: re-encode overlapping local fields of view of an existing 224px patch.
No new optical resolution is implied. Token centers are aligned to 8px steps.
"""
import numpy as np
from .uni_dense import unit, prototype_scores, resize_grid

OFFSETS = tuple((y,x) for y in (0,56,112) for x in (0,56,112))

def crop_views(rgb):
    rgb=np.asarray(rgb)
    if rgb.shape!=(224,224,3) or rgb.dtype!=np.uint8:
        raise ValueError('expected original 224x224 RGB uint8')
    return np.stack([rgb[y:y+112,x:x+112] for y,x in OFFSETS])

def stitch_tokens(tiles):
    """9 independently encoded 14x14 grids -> aligned 28x28 unit grid.
    Positive taper avoids gaps at external boundaries; overlap reduces seams.
    """
    tiles=np.asarray(tiles,np.float32)
    if tiles.ndim!=4 or tiles.shape[:3]!=(9,14,14):
        raise ValueError('expected 9 x 14 x 14 x D tiles')
    tiles=unit(tiles)
    ramp=np.minimum(np.arange(14)+.5,14-(np.arange(14)+.5))/7
    w=np.maximum(.15,ramp[:,None]*ramp[None,:]).astype(np.float32)
    acc=np.zeros((28,28,tiles.shape[-1]),np.float32); mass=np.zeros((28,28),np.float32)
    for tile,(y,x) in zip(tiles,OFFSETS):
        yy,xx=y//8,x//8
        acc[yy:yy+14,xx:xx+14]+=w[...,None]*tile
        mass[yy:yy+14,xx:xx+14]+=w
    if np.any(mass<=0): raise RuntimeError('uncovered local token')
    return unit(acc/mass[...,None])

def scale_proto(global_tokens,local_tokens,bank,shape,alpha):
    """Interpolate each scale's prototype scores before classwise mixing."""
    a=np.asarray(alpha,np.float32)
    if a.ndim==0: a=np.full(4,a,dtype=np.float32)
    if a.shape!=(4,) or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
        raise ValueError('alpha outside [0,1]')
    g=resize_grid(prototype_scores(global_tokens,bank),shape).transpose(2,0,1)
    if not np.any(a): return g
    l=resize_grid(prototype_scores(local_tokens,bank),shape).transpose(2,0,1)
    return (1-a[:,None,None])*g+a[:,None,None]*l
