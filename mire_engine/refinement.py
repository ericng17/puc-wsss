"""M2 regional evidence, no GT. Inspired by PBIP/SimPseudo/MPGR, not their implementations."""
from dataclasses import dataclass
import numpy as np
from .evidence import grid_partition
from .solver import Problem, unary_from_scores

@dataclass
class Regions:
    ids: np.ndarray
    areas: np.ndarray
    scores: np.ndarray
    features: np.ndarray
    edges: tuple
    weights: np.ndarray
    color_weights: np.ndarray


def regionize(cam, features, rgb, partition='grid8'):
    cam=np.asarray(cam,float); f=np.asarray(features,float); rgb=np.asarray(rgb)
    if cam.ndim!=3 or cam.shape[0]!=4 or f.ndim!=3 or f.shape[:2]!=(16,16) or rgb.shape!=(*cam.shape[1:],3) or not np.isfinite(cam).all() or not np.isfinite(f).all(): raise ValueError('invalid evidence')
    h,w=cam.shape[1:]
    if partition in ('grid8','grid16'): ids=grid_partition((h,w),int(partition[4:]))
    elif partition in ('slic64','slic128'):
        from skimage.segmentation import slic
        ids=slic(rgb,n_segments=int(partition[4:]),compactness=10.,sigma=1.,start_label=0,channel_axis=-1,enforce_connectivity=True)
    else: raise ValueError('invalid partition')
    _, inv=np.unique(ids,return_inverse=True); ids=inv.reshape(h,w).astype(np.int32); n=int(ids.max())+1; k=ids.ravel()
    areas=np.bincount(k,minlength=n).astype(float)
    scores=np.stack([np.bincount(k,weights=a.ravel(),minlength=n)/areas for a in cam],axis=1)
    token=(np.arange(h)[:,None]*16//h)*16+(np.arange(w)[None,:]*16//w)
    mix=np.bincount(k*256+token.ravel(),minlength=n*256).reshape(n,256)
    feat=(mix@f.reshape(256,-1))/areas[:,None]; feat/=np.maximum(np.linalg.norm(feat,axis=1,keepdims=True),1e-12)
    color=np.stack([np.bincount(k,weights=a.ravel(),minlength=n)/areas for a in (rgb.astype(float)/255.).transpose(2,0,1)],axis=1)
    a=np.r_[ids[:,:-1].ravel(),ids[:-1,:].ravel()]; b=np.r_[ids[:,1:].ravel(),ids[1:,:].ravel()]; m=a!=b
    u,counts=np.unique(np.minimum(a[m],b[m])*n+np.maximum(a[m],b[m]),return_counts=True); i,j=u//n,u%n
    weights=np.exp(-((feat[i]-feat[j])**2).sum(1)/2.); cw=weights*counts*np.exp(-((color[i]-color[j])**2).sum(1)/(2*.15**2))
    if len(weights): weights/=weights.sum(); cw/=cw.sum()
    return Regions(ids,areas,scores,feat,tuple(zip(i.tolist(),j.tolist())),weights,cw)


def positive_prototype_bonus(scores, features, observed, prob, *, min_margin=.15, teacher_threshold=.8):
    """Within-patch positive anchors, leave target out; no presumed negatives.
    Shared SSHR features, not independent evidence. Missing anchor => zero bonus."""
    scores=np.asarray(scores,float); f=np.asarray(features,float); y=np.asarray(observed); p=np.asarray(prob,float)
    top=scores.argmax(1); sort=np.sort(scores,axis=1); margin=sort[:,-1]-sort[:,-2]; out=np.zeros_like(scores)
    for c in range(scores.shape[1]):
        if not (y[c] or p[c]>=teacher_threshold): continue
        anchors=(top==c)&(margin>=min_margin)
        if anchors.sum()<2: continue
        sums=f[anchors].sum(0)[None,:]-anchors[:,None]*f
        norms=np.linalg.norm(sums,axis=1); good=norms>1e-12
        out[good,c]=(np.sum(f[good]*sums[good],axis=1)/norms[good]).clip(-1,1)
    return out


def build_problem(regions, observed, prob, missing_rate=.3, *, beta=16., spatial=.5, probability=0., prototype=0., color=False, mode='cam'):
    """Extra visual scores are heuristic, not independent calibrated likelihoods."""
    y=np.asarray(observed); p=np.asarray(prob,float)
    if p.shape!=(4,) or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('invalid probability')
    s=regions.scores.copy()
    if mode=='logcam': s=np.log(np.maximum(s,.02))
    elif mode!='cam': raise ValueError('invalid mode')
    s+=probability*np.log(np.maximum(np.where(y==1,1.,p),.01))[None,:]
    if prototype: s+=prototype*positive_prototype_bonus(regions.scores,regions.features,y,p)
    return Problem(unary_from_scores(s,regions.areas,beta=beta),y,missing_rate,regions.edges,regions.color_weights if color else regions.weights,spatial),s


def refine_pixels(cam, regions, labels, *, region_bias=0.):
    """Heuristic dense refinement within MAP-active classes, NOT certified MAP.
    Keep one original region per active class as an anchor (max mean CAM),
    guaranteeing class presence without GT or a one-pixel fake repair.
    """
    from .evidence import pixel_mask
    a=np.asarray(labels); cam=np.asarray(cam,float)
    if a.shape!=(len(regions.areas),) or not np.isin(a,np.arange(4)).all() or cam.shape!=(4,*regions.ids.shape) or not np.isfinite(cam).all() or not np.isfinite(region_bias) or region_bias<0: raise ValueError('invalid refinement inputs')
    active=np.unique(a); original=pixel_mask(a,regions.ids); s=cam.copy(); s[~np.isin(np.arange(4),active)]=-np.inf
    s[original,np.arange(original.shape[0])[:,None],np.arange(original.shape[1])[None,:]]+=region_bias
    out=s.argmax(0).astype(np.uint8)
    # Always reserve anchors so all MAP-present classes remain present.
    for c in active:
        idx=np.flatnonzero(a==c); best=idx[np.argmax(regions.scores[idx,c])]; out[regions.ids==best]=c
    return out
