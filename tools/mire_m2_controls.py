"""Matched evidence controls. Compare MIRE with observed-label-aware baselines."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.solver import Problem,solve
from mire_engine.evidence import pixel_mask
from tools.mire_m2_development import read_records,metrics

def main(evidence,reference):
    start=time.monotonic(); pairs={}; status={}
    for k,y,d,gtpath in read_records(evidence,reference):
        cam=d['cam']; prob=d['prob']; gate=prob>.2
        if not gate.any(): gate[prob.argmax()]=True
        def gated(g): return np.where(g[:,None,None],cam,-np.inf).argmax(0).astype(np.uint8)
        pred={'B11_gate':(cam*gate[:,None,None]).argmax(0).astype(np.uint8),'B11_gate_union_y':gated(gate|(y==1)), 'observed_gate_fallback':gated((y==1) if y.any() else gate), 'pixel_soft_prob_y':(cam+.15*np.log(np.maximum(np.where(y==1,1.,prob),.01))[:,None,None]).argmax(0).astype(np.uint8)}
        reg=regionize(cam,d['features'],d['rgb'],'grid8'); p,s=build_problem(reg,y,prob,beta=32,probability=.15)
        for name,pr in [('B4_matched',Problem(p.unary,y,np.where(y==1,.3,1.),p.edges,p.weights,p.spatial)),('MIRE',p)]:
            b=solve(pr,time_limit=2); status[name]=status.get(name,0)+int(b.optimal)
            if not b.optimal: raise RuntimeError('nonoptimal base')
            pred[name+'_map']=pixel_mask(b.labels,reg.ids); pred[name+'_dense']=refine_pixels(cam,reg,b.labels)
        gt=np.asarray(Image.open(gtpath))
        for name,mask in pred.items(): pairs.setdefault(name,[]).append((mask,gt,y))
    return dict(partition='development',n=100,elapsed_s=time.monotonic()-start,optimal_counts=status,methods={k:metrics(v) for k,v in pairs.items()})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(main(a.evidence,a.reference),indent=2,allow_nan=False))
