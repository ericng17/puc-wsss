"""Paired ablation and oracle diagnostic for the selected M23 configuration."""
import argparse,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from tools.mire_m23_development import load_banks,sha,predict,CONFIGS
from tools.mire_m2_development import read_records,metrics
from mire_engine.uni_dense import prototype_scores,resize_grid
from mire_engine.refinement import refine_pixels
from mire_engine.evidence import pixel_mask
from mire_engine.solver import solve
from tools.mire_m22_development import no_label_cost

def run(evidence,reference,uni,config):
    banks,lookup,_=load_banks(uni,evidence); b,w,part=CONFIGS[config]; pairs={}; counts={}; start=time.monotonic()
    for k,y,d,gtpath in read_records(evidence,reference):
        path=uni/'tokens'/f'{k}.npz'; assert sha(path)==lookup[k]['sha256']
        with np.load(path,allow_pickle=False) as z: tokens=z['tokens']
        proto=resize_grid(prototype_scores(tokens,banks[b]),d['cam'].shape[1:]).transpose(2,0,1)
        cam,reg,p,s,base=predict(d,y,proto,w,part); alt=solve(no_label_cost(p),time_limit=2); assert base.optimal and alt.optimal
        pred={'map':pixel_mask(base.labels,reg.ids),'dense':refine_pixels(cam,reg,base.labels),'no_label_cost':refine_pixels(cam,reg,alt.labels),'unmasked_fused':cam.argmax(0).astype('uint8')}
        gt=np.asarray(Image.open(gtpath)); assert gt.shape==reg.ids.shape and np.isin(gt,[0,1,2,3,4]).all()
        active=np.array([(gt==c).any() for c in range(4)]); assert active.any()
        pred['oracle_presence_fused']=np.where(active[:,None,None],cam,-np.inf).argmax(0).astype('uint8')
        pred['oracle_presence_cam']=np.where(active[:,None,None],d['cam'],-np.inf).argmax(0).astype('uint8')
        for n,m in pred.items(): pairs.setdefault(n,[]).append((m,gt,y))
    return dict(partition='development',config=config,n=100,elapsed_s=time.monotonic()-start,methods={n:metrics(v) for n,v in pairs.items()})
if __name__=='__main__':
    ap=argparse.ArgumentParser(); [ap.add_argument('--'+k,type=Path,required=True) for k in ('evidence','reference','uni','out')]; ap.add_argument('--config',choices=CONFIGS,required=True); a=ap.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(run(a.evidence,a.reference,a.uni,a.config),indent=2,allow_nan=False))
