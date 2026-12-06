"""CPU-only retrospective B15 audit. Never use hidden labels for model fitting."""
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
C=['TE','NEC','LYM','TAS']
def sha(b): return hashlib.sha256(b).hexdigest()
def j(z,n): return json.loads(z.read(n))
def div(a,b): return float(a/b) if b else np.nan
def auc(y,s): return roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan
def stats(d,h):
    t=int(d.truth.sum()); f=len(d)-t
    return dict(n=len(d),tp=t,fp=f,precision=div(t,len(d)),recall=div(t,h),f1=div(2*t,len(d)+h),weighted_precision=div(d.loc[d.truth,'weight'].sum(),d.weight.sum()),weighted_before=div(d.loc[d.truth,'base_weight'].sum(),d.base_weight.sum()),confidence_auc=auc(d.truth,d.confidence),stability_auc=auc(d.truth,d.stability))
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    zi,za,zf=map(zipfile.ZipFile,[a.inputs,a.a2,a.full]);mb=zi.read('manifests/pilot_luad30_seed11/observed.csv');pb=zi.read('results/pilot_luad30_seed11/prior.json');p=json.loads(pb);obs=pd.read_csv(io.BytesIO(mb)).set_index('image_id'); assert list(obs)==C and obs.index.is_unique and obs.isin([0,1]).all().all()
    cs=[j(z,'checkpoints/puc_contract.json') for z in [za,zf]]
    for c in cs: assert c['manifest_sha256']==sha(mb) and c['prior_sha256']==sha(pb) and c['class_names']==C
    for k in ['ablation2','warmup_source_contract','init_sha256','evaluation','dataset_revision']: assert cs[0][k]==cs[1][k],k
    for z in [za,zf]:
        marker=j(z,'hf_backup_verified.json')['files_sha256'];bad=[k for k,v in marker.items() if k in z.namelist() and sha(z.read(k))!=v];assert set(bad)<= {'train.log'},bad
    # Fit observed-label probe before parsing hidden labels. Group by filename prefix.
    probe=None
    if a.uni:
        with zipfile.ZipFile(a.uni) as zu: raw=zu.read('b02_uni_luad/luad_uni.npz')
        assert sha(raw)==p['embeddings_sha256'];data=np.load(io.BytesIO(raw),allow_pickle=False);ids=data['image_ids'].astype(str);X=data['features'];assert len(set(ids))==len(ids)==len(obs) and set(ids)==set(obs.index) and np.isfinite(X).all()
        s=obs.loc[ids].to_numpy();groups=np.array([x.split('-')[0] for x in ids]);scores=np.full(s.shape,np.nan)
        with threadpool_limits(limits=2):
            for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(X,groups=groups),1):
                assert not set(groups[tr])&set(groups[te]);sc=StandardScaler();xt=sc.fit_transform(X[tr]);xv=sc.transform(X[te])
                for k in range(4):
                    clf=LogisticRegression(C=.1,max_iter=500,solver='lbfgs',random_state=11);clf.fit(xt,s[tr,k]);assert clf.n_iter_.max()<500;scores[te,k]=clf.predict_proba(xv)[:,1]
                print('Probe fold',fold,flush=True)
        assert np.isfinite(scores).all();probe=pd.DataFrame(scores,index=ids,columns=C).loc[obs.index]
    # Hidden ground truth from official filename, post-hoc ONLY.
    truth=pd.DataFrame([list(map(int,re.search(r'\[([01] [01] [01] [01])\]\.png$',i).group(1).split())) for i in obs.index],index=obs.index,columns=C).astype(bool);assert not (obs.astype(bool)&~truth).any().any();hidden=truth&~obs.astype(bool);H=hidden.sum();N=(~truth).sum()
    rows=[];pri=[];path=[];fil=[];pr=[];trn=[];co=[];frames={};vals=[]
    for k,c in enumerate(C):
        pri.append(dict(cls=c,observed=int(obs[c].sum()),hidden=int(H[c]),negative=int(N[c]),true_prior=truth[c].mean(),gmm_prior=p['prior'][k],true_alpha=div(H[c],(obs[c]==0).sum()),gmm_alpha=p['classes'][k]['alpha']))
        if probe is not None:
            m=obs[c]==0;y=truth.loc[m,c];s=probe.loc[m,c];pr.append(dict(method='unknown',epoch=0,cls=c,n=len(y),base_precision=y.mean(),probe_auc=auc(y,s),probe_ap=average_precision_score(y,s)))
    for target,partner in [('NEC','TE'),('LYM','TAS')]:
        t=truth[target];h=hidden[target];co.append(dict(target=target,partner=partner,true_target=int(t.sum()),true_target_partner_absent=int((t&~truth[partner]).sum()),hidden_target=int(h.sum()),hidden_target_partner_absent=int((h&~truth[partner]).sum()),hidden_target_partner_unobserved=int((h&(obs[partner]==0)).sum()),negative_target_partner_present_fraction=truth.loc[~t,partner].mean()))
    for method,z,epochs in [('A2',za,range(16,26)),('B14',zf,range(16,18))]:
        for v in j(z,'validation_summary.json')['eval_history']: vals.append(dict(method=method,epoch=v['epoch'],miou=v['val_mean_iou'],dice=v['val_mean_dice'],**v['class_iou']))
        for e in epochs:
            d=pd.read_json(io.BytesIO(z.read(f'checkpoints/recovered_epoch_{e:04}.jsonl')),lines=True);assert not d.duplicated(['image_id','class_name']).any();ix=obs.index.get_indexer(d.image_id);cx=np.array([C.index(c) for c in d.class_name]);assert (ix>=0).all() and (obs.to_numpy()[ix,cx]==0).all();d['truth']=truth.to_numpy()[ix,cx];d['base_weight']=d.confidence*d.stability;aux=j(z,f'checkpoints/aux_epoch_{e:04}.json');assert [int((d.class_name==c).sum()) for c in C]==aux['accepted']
            if probe is not None:d['probe']=probe.to_numpy()[ix,cx]
            if method=='B14':
                q=pd.read_json(io.BytesIO(z.read(f'checkpoints/pathology_epoch_{e:04}.jsonl')),lines=True);assert not q.duplicated(['image_id','class_name']).any() and q.accepted.all();d=d.merge(q[['image_id','class_name','support','factor']],on=['image_id','class_name'],validate='one_to_one');assert len(d)==sum(aux['accepted']) and np.allclose(d.weight,d.base_weight*d.factor,atol=2e-6)
                for target,partner in [('NEC','TE'),('LYM','TAS')]:
                    k=d[d.class_name==target].copy();k['pt']=truth.loc[k.image_id,partner].to_numpy();k['po']=obs.loc[k.image_id,partner].to_numpy().astype(bool)
                    for label,h in [('all',k),('partner_true',k[k.pt]),('partner_absent',k[~k.pt]),('partner_observed',k[k.po]),('partner_unobserved',k[~k.po])]:
                        path.append(dict(epoch=e,cls=target,stratum=label,n=len(h),tp=int(h.truth.sum()),fp=int((~h.truth).sum()),factor_tp=h.loc[h.truth,'factor'].mean(),factor_fp=h.loc[~h.truth,'factor'].mean(),support_auc=auc(h.truth,h.support),zero_support_tp=int((h.truth&(h.support==0)).sum()),zero_support_fp=int((~h.truth&(h.support==0)).sum())))
            else: assert np.allclose(d.weight,d.base_weight,atol=2e-6)
            frames[method,e]=d
            for c,h in [('ALL',d)]+[(c,d[d.class_name==c]) for c in C]:
                total=int(H.sum() if c=='ALL' else H[c]);r=stats(h,total);rows.append(dict(method=method,epoch=e,cls=c,**r,fpr=div(r['fp'],N.sum() if c=='ALL' else N[c]),cons_coefficient=aux['coefficients']['cons'],corr_coefficient=aux['coefficients']['corr']))
                for name,mask in [('baseline',np.ones(len(h),bool)),('conf90',h.confidence>=.9),('conf95',h.confidence>=.95),('conf98',h.confidence>=.98),('spatial80',h.stability>=.8),('spatial90',h.stability>=.9)]:
                    r2=stats(h[mask],total);fil.append(dict(method=method,epoch=e,cls=c,rule=name,**{k:r2[k] for k in ['n','tp','fp','precision','recall','f1']}))
                if probe is not None and c!='ALL':
                    top=h.sort_values('probe',ascending=False,kind='stable').iloc[:len(h)//2];r3=stats(top,total);ct=h.sort_values('confidence',ascending=False,kind='stable').iloc[:len(h)//2];st=h.sort_values('stability',ascending=False,kind='stable').iloc[:len(h)//2];pr.append(dict(method=method,epoch=e,cls=c,n=len(h),base_precision=h.truth.mean(),probe_auc=auc(h.truth,h.probe),probe_ap=average_precision_score(h.truth,h.probe),top_half_precision=r3['precision'],top_half_recall=r3['recall'],top_half_n=len(top),confidence_top_half_precision=ct.truth.mean(),spatial_top_half_precision=st.truth.mean()))
            if (method,e-1) in frames:
                prev=frames[method,e-1]
                for c in C:
                    x=prev[prev.class_name==c].set_index('image_id');y=d[d.class_name==c].set_index('image_id');keep=x.index.intersection(y.index);lost=x.index.difference(y.index);new=y.index.difference(x.index)
                    trn.append(dict(method=method,epoch=e,cls=c,retained_tp=int(x.loc[keep,'truth'].sum()),retained_fp=int((~x.loc[keep,'truth']).sum()),lost_tp=int(x.loc[lost,'truth'].sum()),lost_fp=int((~x.loc[lost,'truth']).sum()),new_tp=int(y.loc[new,'truth'].sum()),new_fp=int((~y.loc[new,'truth']).sum())))
    for name,data in [('recovery_metrics',rows),('prior_audit',pri),('pathology_strata',path),('threshold_diagnostics',fil),('transition_audit',trn),('probe_diagnostics',pr),('validation_history',vals),('cooccurrence_audit',co)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    print('Complete',out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--a2',required=True);p.add_argument('--full',required=True);p.add_argument('--uni');p.add_argument('--out',default='b15_audit');main(p.parse_args())
