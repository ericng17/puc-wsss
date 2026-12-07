"""M2.2: train-only positive prototype bank, spatial UNI features; no dense GT."""
import hashlib
import numpy as np

CLASSES=('TE','NEC','LYM','TAS')

def select_training(ids, observed, per_class=96, seed=11):
    """Sample each observed-positive stratum deterministically; IDs are opaque."""
    ids=list(ids); y=np.asarray(observed)
    if len(set(ids))!=len(ids) or y.shape!=(len(ids),4) or not np.isin(y,[0,1]).all() or per_class<1: raise ValueError('invalid manifest/sample size')
    chosen={}
    for c in range(4):
        eligible=[i for i in range(len(ids)) if y[i,c]==1]
        eligible.sort(key=lambda i: hashlib.sha256(f'MIRE-M22:{seed}:{c}:{ids[i]}'.encode()).hexdigest())
        for i in eligible[:per_class]: chosen.setdefault(ids[i],[]).append(c)
    return {k:tuple(v) for k,v in sorted(chosen.items())}

def unit(x):
    x=np.asarray(x,np.float32); n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<1e-8): raise ValueError('nonfinite or zero vector')
    return x/n

def resize_grid(x, shape):
    """Center-aligned bilinear spatial resize of H,W,D, edge replication."""
    x=np.asarray(x,np.float32); h,w=map(int,shape)
    if x.ndim!=3 or min(x.shape)<1 or min(h,w)<1 or not np.isfinite(x).all(): raise ValueError('invalid grid')
    if x.shape[:2]==(h,w): return x.copy()
    # Vectorized bilinear interpolation; identical center convention to align_corners=False.
    yy=np.clip((np.arange(h)+.5)*x.shape[0]/h-.5,0,x.shape[0]-1); xx=np.clip((np.arange(w)+.5)*x.shape[1]/w-.5,0,x.shape[1]-1)
    a=yy.astype(int); b=xx.astype(int); aa=np.minimum(a+1,x.shape[0]-1); bb=np.minimum(b+1,x.shape[1]-1)
    wy=(yy-a)[:,None,None]; wx=(xx-b)[None,:,None]
    return ((1-wy)*((1-wx)*x[a[:,None],b]+wx*x[a[:,None],bb])+wy*((1-wx)*x[aa[:,None],b]+wx*x[aa[:,None],bb])).astype(np.float32)

def pool_cam(cam, shape):
    """Average pixel CAM in each aligned UNI token footprint (224 divisible by 14)."""
    cam=np.asarray(cam,np.float32); h,w=map(int,shape)
    if cam.ndim!=3 or cam.shape[0]!=4 or min(h,w)<1 or cam.shape[1]%h or cam.shape[2]%w or not np.isfinite(cam).all(): raise ValueError('CAM/token footprint mismatch')
    return cam.reshape(4,h,cam.shape[1]//h,w,cam.shape[2]//w).mean((2,4)).transpose(1,2,0)

def anchors(cam, tokens, observed, requested, *, top_k=4, min_cam=.35, min_margin=.10):
    """Observed positive + teacher CAM winner/margin; no assumed negative.
    Requested subset is sampled before teacher inference. Weak region labels may be wrong.
    """
    f=unit(tokens); y=np.asarray(observed); requested=list(requested)
    if f.ndim!=3 or y.shape!=(4,) or not np.isin(y,[0,1]).all() or top_k<1 or any(c not in range(4) or y[c]!=1 for c in requested): raise ValueError('anchor class not observed')
    s=pool_cam(cam,f.shape[:2]).reshape(-1,4); f=f.reshape(-1,f.shape[-1]); result={}
    for c in requested:
        margin=s[:,c]-np.max(np.delete(s,c,axis=1),axis=1); idx=np.flatnonzero((s[:,c]>=min_cam)&(margin>=min_margin)); idx=idx[np.argsort(-margin[idx],kind='stable')[:top_k]]
        result[c]=(idx,f[idx])
    return result

def fit_bank(features, labels, clusters=4, iterations=30, min_anchors=16):
    """Deterministic spherical k-means (farthest-first init), per observed class."""
    f=unit(features); y=np.asarray(labels)
    if f.ndim!=2 or y.shape!=(len(f),) or not np.isin(y,range(4)).all() or not 1<=clusters<=min_anchors or iterations<1: raise ValueError('invalid bank input')
    out=[]
    for c in range(4):
        a=f[y==c]
        if len(a)<min_anchors: raise ValueError(f'insufficient class {CLASSES[c]} anchors: {len(a)}')
        centers=[a[0]]
        for _ in range(1,clusters): centers.append(a[np.argmin((a@np.stack(centers).T).max(1))])
        centers=np.stack(centers)
        for _ in range(iterations):
            sim=a@centers.T; group=sim.argmax(1); new=[]
            for k in range(clusters):
                if (group==k).any():
                    v=a[group==k].mean(0); new.append(unit(v) if np.linalg.norm(v)>1e-8 else centers[k])
                else: new.append(a[np.argmin(sim.max(1))])
            new=np.stack(new)
            if np.allclose(new,centers,atol=1e-6): break
            centers=new
        out.append(centers)
    return np.stack(out)

def prototype_scores(tokens, bank):
    f=unit(tokens); b=unit(bank)
    if f.ndim!=3 or b.ndim!=3 or b.shape[0]!=4 or b.shape[-1]!=f.shape[-1]: raise ValueError('invalid token/bank shapes')
    s=(f@b.reshape(-1,b.shape[-1]).T).reshape(*f.shape[:2],4,b.shape[1]).max(-1)
    return s-s.mean(-1,keepdims=True) # common offset removed; not a calibrated probability

def fuse(cam,tokens,bank,weight):
    cam=np.asarray(cam,np.float32)
    if cam.ndim!=3 or cam.shape[0]!=4 or not np.isfinite(cam).all() or not np.isfinite(weight) or weight<0: raise ValueError('invalid CAM/weight')
    if weight==0: return cam.copy()
    return cam+weight*resize_grid(prototype_scores(tokens,bank),cam.shape[1:]).transpose(2,0,1)
