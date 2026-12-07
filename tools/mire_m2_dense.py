"""Optional boundary-refinement ablation on the same development partition."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.evidence import pixel_mask
from mire_engine.solver import solve
from tools.mire_m2_development import read_records,metrics
CONFIGS={'grid8':('grid8',.15),'grid16':('grid16',.15)}
def main(evidence,reference):
    start=time.monotonic(); pairs={}; counts={}
    for i,(k,y,d,gtpath) in enumerate(read_records(evidence,reference)):
        predictions={}
        for name,(part,weight) in CONFIGS.items():
            reg=regionize(d['cam'],d['features'],d['rgb'],part); p,_=build_problem(reg,y,d['prob'],beta=32,probability=weight); base=solve(p,time_limit=2)
            if not base.optimal: raise RuntimeError('nonoptimal base')
            predictions[name+'_map']=pixel_mask(base.labels,reg.ids)
            for bias in (0.,.05,.15):
                mask=refine_pixels(d['cam'],reg,base.labels,region_bias=bias); assert np.array_equal(np.unique(mask),np.unique(base.labels)); predictions[f'{name}_dense_{bias}']=mask
        gt=np.asarray(Image.open(gtpath))
        for name,pred in predictions.items(): pairs.setdefault(name,[]).append((pred,gt,y))
        if (i+1)%20==0: print('dense',i+1,round(time.monotonic()-start,2),flush=True)
    return dict(partition='development',n=100,elapsed_s=time.monotonic()-start,methods={k:metrics(v) for k,v in pairs.items()})
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(main(a.evidence,a.reference),indent=2,allow_nan=False))
