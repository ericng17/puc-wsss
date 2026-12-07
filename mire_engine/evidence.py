"""MIRE M1: CPU grid adapter for frozen SSHR evidence. No GT inputs."""
import numpy as np
from .solver import Problem, grid_edges, unary_from_scores

CLASSES = ('TE','NEC','LYM','TAS')

def grid_partition(shape, size):
    h,w=map(int,shape)
    if size not in (8,16) or min(h,w)<size: raise ValueError('grid must be 8 or 16, within image size')
    # Balanced contiguous bins, row-major IDs.
    y=np.arange(h)*size//h; x=np.arange(w)*size//w
    return (y[:,None]*size+x[None,:]).astype(np.int32)

def grid_problem(cam, features, observed, missing_rate, *, size=8, beta=4., temperature=1., spatial=.5, sigma=1.):
    """cam (4,H,W), features (16,16,D), both aligned to original image.
    Whole-image grid, no GT/ROI. Edge affinities from normalized feature vectors.
    Returns problem, region map and mean CAM scores. Settings are starting values only.
    """
    cam=np.asarray(cam,dtype=np.float64); f=np.asarray(features,dtype=np.float64)
    if cam.ndim!=3 or cam.shape[0]!=4 or not np.isfinite(cam).all(): raise ValueError('invalid CAM')
    if f.ndim!=3 or f.shape[:2]!=(16,16) or f.shape[2]<1 or not np.isfinite(f).all(): raise ValueError('invalid spatial features')
    if not np.isfinite(sigma) or sigma<=0: raise ValueError('sigma must be positive')
    regions=grid_partition(cam.shape[1:],size); n=size**2; ids=regions.ravel()
    counts=np.bincount(ids,minlength=n).astype(float)
    scores=np.stack([np.bincount(ids,weights=a.ravel(),minlength=n)/counts for a in cam],axis=1)
    if size==8: f=f.reshape(8,2,8,2,f.shape[2]).mean(axis=(1,3))
    f=f.reshape(n,-1); f=f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-12)
    edges=grid_edges(size,size); a,b=np.asarray(edges).T
    dist=((f[a]-f[b])**2).sum(axis=1)
    weights=np.exp(-dist/(2*sigma**2)); weights/=weights.sum()
    p=Problem(unary_from_scores(scores,counts,beta=beta,temperature=temperature),observed,missing_rate,edges,weights,spatial)
    return p,regions,scores

def pixel_mask(labels, regions):
    labels=np.asarray(labels); regions=np.asarray(regions)
    if labels.ndim!=1 or not np.isin(labels,[0,1,2,3,255]).all() or regions.ndim!=2 or not np.issubdtype(regions.dtype,np.integer) or regions.min()<0 or regions.max()>=len(labels): raise ValueError('invalid labels or region map')
    return labels[regions].astype(np.uint8)
