"""Fixed dev100 verification on new BCE evidence. No threshold tuning."""
import json,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from tools.mire_m23_development import load_banks,sha,predict
from tools.mire_m24_diagnostic import measure
from tools.mire_m4_core import compact,problem,dense,GRID
from mire_engine.uni_dense import prototype_scores,resize_grid
from mire_engine.refinement import refine_pixels
from mire_engine.solver import solve,region_margin,class_gap,selective_mask
from mire_engine.fast_certificates import certify
from mire_engine.evidence import pixel_mask

def main():
    a1=Path('audit/mire_m1/evidence'); uni=Path('audit/mire_m22/uni'); bce=Path('audit/mire_m35/sshr_bce'); ref=Path('audit/mire_m1/reference'); out=Path('audit/mire_m4/certificate_dev.json'); out.parent.mkdir(parents=True,exist_ok=True)
    bank,lookup,_=load_banks(uni,a1); bank=bank['clean4']; idx={r['id']:r for r in json.loads((bce/'evidence_index.json').read_text())['records']}; obs=json.loads((a1/'observed_val.json').read_text())['records']; rows=[]; times=Counter(); mismatch=Counter(); counts=Counter(); t0=time.monotonic()
    for r in sorted(obs,key=lambda r:r['id']):
        if r['partition']!='development': continue
        k=r['id']; y=np.array(r['observed']); bp=bce/'patches'/f'{k}.npz'; tp=uni/'tokens'/f'{k}.npz'; assert sha(bp)==idx[k]['sha256'] and sha(tp)==lookup[k]['sha256']
        with np.load(bp,allow_pickle=False) as z: d={n:z[n] for n in ('cam','features','rgb','prob')}
        with np.load(tp,allow_pickle=False) as z: tok=z['tokens']
        q=compact(d,y,tok,bank); p=problem(q); b=solve(p,time_limit=2); assert b.optimal
        cam,reg,orig,_,base=predict(d,y,resize_grid(prototype_scores(tok,bank),(224,224)).transpose(2,0,1),(2,1,2,2),'grid8'); assert base.optimal and np.allclose(orig.unary,p.unary,atol=0,rtol=0) and np.array_equal(orig.weights,p.weights) and np.array_equal(dense(q,b.labels),refine_pixels(cam,reg,base.labels))
        t=time.monotonic(); rg,cg,ct,_=certify(p,b,fallback='lp_milp',time_limit=1); times['cascade']+=time.monotonic()-t; counts.update(ct)
        t=time.monotonic(); er=[region_margin(p,b,i,time_limit=1) for i in range(64)]; ec={int(c):class_gap(p,int(c),time_limit=1) for c in np.unique(b.labels) if not y[c]}; times['exact']+=time.monotonic()-t
        a=selective_mask(p,b,rg,cg,delta=.002,tau=.05); e=selective_mask(p,b,er,ec,delta=.002,tau=.05); mismatch['false_kept']+=int(np.sum((a!=255)&(e==255))); mismatch['missed']+=int(np.sum((a==255)&(e!=255))); mismatch['different']+=int(np.sum(a!=e)); full=dense(q,b.labels); region=pixel_mask(a,GRID); raw=pixel_mask(b.labels,GRID); agree=np.where((region!=255)&(full==region),full,255).astype(np.uint8)
        rows.append((k,y,dict(dense=full,region=region,agreement=agree,raw_region=raw,union=q['union'])))
        if len(rows)%10==0: print('cert',len(rows),round(time.monotonic()-t0,1),flush=True)
    pairs={n:[] for n in rows[0][2]}
    for k,y,ms in rows:
        gt=np.asarray(Image.open(ref/'masks'/f'{k}.png'))
        for n,m in ms.items(): pairs[n].append((m,gt,y))
    result=dict(n=len(rows),partition='development',config=dict(delta=.002,tau=.05,fallback='lp_milp'),mismatch=dict(mismatch),calls=dict(counts),times=dict(times),speedup=times['exact']/times['cascade'],methods={n:measure(v) for n,v in pairs.items()},elapsed_s=time.monotonic()-t0,checkpoint_sha256=json.loads((bce/'evidence_index.json').read_text())['checkpoint_sha256'],uni_index_sha256=sha(uni/'uni_index.json'))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)); print(json.dumps({k:v for k,v in result.items() if k!='methods'},indent=2)); print({n:(m['miou'],m['coverage'],m['risk']) for n,m in result['methods'].items()}); assert mismatch['different']==0
if __name__=='__main__': main()
