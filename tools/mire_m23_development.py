"""Development only, M22 lineage checked; all configurations use the same patch set."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from mire_engine.adaptive_uni import anchor_groups,agreement,retain_by_class,weighted_fuse
from mire_engine.uni_dense import fit_bank,prototype_scores,resize_grid
from mire_engine.refinement import regionize,build_problem,refine_pixels
from mire_engine.solver import solve
from tools.mire_m2_development import read_records,metrics
from tools.mire_m22_development import no_label_cost

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
CONFIGS={
    'baseline':('original',(2,2,2,2),'grid8'),
    'nec0':('original',(2,0,2,2),'grid8'), 'nec05':('original',(2,.5,2,2),'grid8'), 'nec1':('original',(2,1,2,2),'grid8'), 'nec15':('original',(2,1.5,2,2),'grid8'),
    'all3':('original',(3,3,3,3),'grid8'), 'all4':('original',(4,4,4,4),'grid8'), 'other3_nec1':('original',(3,1,3,3),'grid8'), 'other4_nec1':('original',(4,1,4,4),'grid8'),
    'k8':('k8',(2,2,2,2),'grid8'), 'clean4':('clean4',(2,2,2,2),'grid8'), 'clean8':('clean8',(2,2,2,2),'grid8'), 'clean4_nec1':('clean4',(2,1,2,2),'grid8'), 'clean8_nec1':('clean8',(2,1,2,2),'grid8'),
    'grid16':('original',(2,2,2,2),'grid16'), 'grid16_nec1':('original',(2,1,2,2),'grid16'), 'grid16_other3_nec1':('original',(3,1,3,3),'grid16'), 'grid16_clean8':('clean8',(2,2,2,2),'grid16')}

def load_banks(uni,evidence):
    m=json.loads((uni/'uni_index.json').read_text()); e=json.loads((evidence/'evidence_index.json').read_text()); a=json.loads((uni/'train_anchor_index.json').read_text())
    assert m['teacher_sha256']==e['checkpoint_sha256'] and m['manifest_sha256']==a['manifest_sha256']=='c92ca2a20c1695371a8c4fdf894011875d92c4d69bf47cdaf39b552d378012cb' and a['split']=='training' and m['uni_revision']=='b55a5ec6cade1a39edfe6534189a9b8ca7a022f0'
    assert sha(uni/'prototype_bank.npz')==m['bank_sha256']
    lookup={r['id']:r for r in m['records']}; assert len(lookup)==len(m['records'])==300 and {r['id']:r['sha256'] for r in e['records']}=={k:r['m1_sha256'] for k,r in lookup.items()}
    with np.load(uni/'train_anchors.npz',allow_pickle=False) as z: f,y=z['features'],z['labels']
    with np.load(uni/'prototype_bank.npz',allow_pickle=False) as z: bank=z['bank']; assert tuple(z['class_names'])==('TE','NEC','LYM','TAS')
    assert np.bincount(y,minlength=4).tolist()==m['anchor_counts']; assert np.allclose(fit_bank(f,y),bank,atol=2e-6)
    groups=anchor_groups(a['records'],y); s=agreement(f,y,groups); keep=retain_by_class(s,y,.75)
    audit=[dict(count=int((y==c).sum()),mean_agreement=float(s[y==c].mean()),median_agreement=float(np.median(s[y==c])),below_half=int(((y==c)&(s<.5)).sum()),retained=int(((y==c)&keep).sum())) for c in range(4)]
    return dict(original=bank,k8=fit_bank(f,y,clusters=8),clean4=fit_bank(f[keep],y[keep]),clean8=fit_bank(f[keep],y[keep],clusters=8)),lookup,audit

def predict(d,y,proto,w,part,remove_cost=False):
    cam=weighted_fuse(d['cam'],proto,w); reg=regionize(cam,d['features'],d['rgb'],part); p,s=build_problem(reg,y,d['prob'],beta=32,spatial=.5,probability=.15)
    if remove_cost: p=no_label_cost(p)
    res=solve(p,time_limit=2)
    return cam,reg,p,s,res

def sweep(evidence,reference,uni):
    banks,lookup,audit=load_banks(uni,evidence); pairs={n:[] for n in CONFIGS}; status={n:{} for n in CONFIGS}; start=time.monotonic()
    for i,(k,y,d,gtpath) in enumerate(read_records(evidence,reference)):
        path=uni/'tokens'/f'{k}.npz'; assert sha(path)==lookup[k]['sha256']
        with np.load(path,allow_pickle=False) as z: tokens=z['tokens']; assert tokens.shape==(14,14,1024) and tokens.dtype==np.float16
        protos={n:resize_grid(prototype_scores(tokens,b),d['cam'].shape[1:]).transpose(2,0,1) for n,b in banks.items()}
        pred={}
        for n,(b,w,part) in CONFIGS.items():
            cam,reg,p,s,res=predict(d,y,protos[b],w,part); st='optimal' if res.optimal else res.status; status[n][st]=status[n].get(st,0)+1
            pred[n]=refine_pixels(cam,reg,res.labels) if res.feasible else np.full(reg.ids.shape,255,np.uint8)
        gt=np.asarray(Image.open(gtpath)); assert gt.shape==d['cam'].shape[1:] and np.isin(gt,[0,1,2,3,4]).all()
        for n,m in pred.items(): pairs[n].append((m,gt,y))
        if (i+1)%20==0: print('M23',i+1,round(time.monotonic()-start,1),flush=True)
    out={n:dict(metrics(v),solver_status=status[n]) for n,v in pairs.items()}
    return dict(partition='development',n=100,anchor_agreement=audit,anchor_fraction=.75,anchor_neighbors=15,configs=CONFIGS,methods=out,elapsed_s=time.monotonic()-start,uni_index_sha256=sha(uni/'uni_index.json'),train_anchors_sha256=sha(uni/'train_anchors.npz'))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); [ap.add_argument('--'+k,type=Path,required=True) for k in ('evidence','reference','uni','out')]; a=ap.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(sweep(a.evidence,a.reference,a.uni),indent=2,allow_nan=False))
