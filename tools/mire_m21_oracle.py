"""Development-only oracle audit. Never use oracle outputs as pseudo-labels or training data."""
import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from mire_engine.refinement import regionize, build_problem, refine_pixels
from mire_engine.evidence import pixel_mask
from mire_engine.solver import solve
from tools.mire_m2_development import read_records, metrics

PARTITIONS=('grid8','grid16','slic64','slic128')
CLASSES=('TE','NEC','LYM','TAS')

def region_counts(ids, gt):
    valid=gt<4
    return np.bincount(4*ids[valid]+gt[valid],minlength=4*(int(ids.max())+1)).reshape(-1,4)

def relaxed_iou_bound(counts,c):
    """Independent binary class optimization over all regions, ignoring exclusivity.
    Prefix by decreasing purity is exact for this relaxation (fractional ratio optimum).
    Its macro average upper-bounds any single-label region assignment's dataset mIoU.
    """
    p=counts[:,c].astype(float); q=counts.sum(1)-p; P=p.sum()
    if P==0: return None
    order=np.argsort(-np.divide(p,p+q,out=np.zeros_like(p),where=(p+q)>0),kind='stable')
    return float(np.max(np.cumsum(p[order])/(P+np.cumsum(q[order]))))

def boundary_distance(gt):
    valid=gt<4; b=np.zeros(gt.shape,bool)
    a=valid[:,:-1]&valid[:,1:]&(gt[:,:-1]!=gt[:,1:]); b[:,:-1]|=a; b[:,1:]|=a
    a=valid[:-1,:]&valid[1:,:]&(gt[:-1,:]!=gt[1:,:]); b[:-1,:]|=a; b[1:,:]|=a
    return distance_transform_edt(~b) if b.any() else np.full(gt.shape,np.inf)

def error_counts(pred,gt,dist):
    valid=gt<4; present=np.bincount(gt[valid],minlength=4)>0; wrong=valid&(pred!=gt)
    absent=wrong&~present[pred]; near=wrong&(dist<=8); interior=wrong&(dist>8)
    return np.array([valid.sum(),wrong.sum(),absent.sum(),(wrong&~absent).sum(),near.sum(),interior.sum(),(valid&(dist<=8)).sum(),(valid&(dist>8)).sum()],dtype=np.int64)

def main(evidence,reference):
    start=time.monotonic(); pairs={}; errors={}; counts={k:[] for k in PARTITIONS}; gate_counts=np.zeros(5,int); transitions=np.zeros(2,int); n=0
    for k,y,d,gtpath in read_records(evidence,reference):
        cam=d['cam']; prob=d['prob']; gate=prob>.2
        if not gate.any(): gate[prob.argmax()]=True
        # Generate non-oracle outputs before reading mask.
        def gated(g): return np.where(g[:,None,None],cam,-np.inf).argmax(0).astype(np.uint8)
        pred={'A1_original':(cam*gate[:,None,None]).argmax(0).astype(np.uint8),'A1_union_observed':gated(gate|(y==1)),'unmasked_CAM':cam.argmax(0).astype(np.uint8)}
        regs={p:regionize(cam,d['features'],d['rgb'],p) for p in PARTITIONS}
        reg=regs['grid8']; problem,_=build_problem(reg,y,prob,beta=32,probability=.15); sol=solve(problem,time_limit=2)
        if not sol.optimal: raise RuntimeError(f'nonoptimal {k}')
        pred['MIRE_M2_MAP']=pixel_mask(sol.labels,reg.ids); pred['MIRE_M2_dense']=refine_pixels(cam,reg,sol.labels)
        # ORACLE starts here. Nothing below is allowed in training/inference.
        gt=np.asarray(Image.open(gtpath)); assert gt.shape==cam.shape[1:] and np.isin(gt,[0,1,2,3,4]).all()
        truth=np.array([(gt==c).any() for c in range(4)]); assert truth.any() and not np.any((y==1)&~truth)
        pred['oracle_presence_CAM']=gated(truth)
        gate_counts+=np.array([truth.sum(),(truth&~gate).sum(),(~truth&gate).sum(),(truth&~(gate|(y==1))).sum(),(~truth&(gate|(y==1))).sum()])
        dist=boundary_distance(gt); valid=gt<4; a=pred['A1_original']; b=pred['oracle_presence_CAM']; transitions+=np.array([(valid&(a!=gt)&(b==gt)).sum(),(valid&(a==gt)&(b!=gt)).sum()])
        for p,r in regs.items():
            h=region_counts(r.ids,gt); counts[p].append(h); pred['oracle_majority_'+p]=pixel_mask(h.argmax(1),r.ids)
        for name,mask in pred.items():
            pairs.setdefault(name,[]).append((mask,gt,y)); errors[name]=errors.get(name,np.zeros(8,np.int64))+error_counts(mask,gt,dist)
        n+=1
    result={name:metrics(v) for name,v in pairs.items()}
    for name,x in errors.items():
        v,w,a,p,b,i,bn,inn=map(int,x)
        result[name]['error_audit']=dict(valid_pixels=v,wrong_pixels=w,predicted_absent_class=a,predicted_present_wrong_class=p,within_8px_of_gt_class_boundary=b,beyond_8px=i,near_boundary_pixels=bn,interior_pixels=inn,near_boundary_error_rate=b/bn if bn else None,interior_error_rate=i/inn if inn else None)
    bounds={}
    for p,arr in counts.items():
        h=np.concatenate(arr); b=[relaxed_iou_bound(h,c) for c in range(4)]; bounds[p]=dict(mean_regions=len(h)/n,independent_class_iou_upper_bound=b,relaxed_miou_upper_bound=float(np.mean([x for x in b if x is not None])))
        assert result['oracle_majority_'+p]['miou']<=bounds[p]['relaxed_miou_upper_bound']+1e-10
    return dict(partition='development',n=n,classes=CLASSES,oracle_warning='GT used exclusively for offline evaluation. Oracle presence is a counterfactual, not a mathematical ceiling. Majority maximizes pixel accuracy, not mIoU. Relaxed independent class bound is a genuine upper bound for fixed single-label regions only.',gate_counts=dict(zip(['true_present','A1_gate_missed','A1_gate_false','union_gate_missed','union_gate_false'],map(int,gate_counts))),oracle_vs_a1_pixels=dict(fixed=int(transitions[0]),regressed=int(transitions[1])),methods=result,partition_bounds=bounds,elapsed_s=time.monotonic()-start)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--evidence',type=Path,required=True); ap.add_argument('--reference',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(main(a.evidence,a.reference),indent=2,allow_nan=False))
