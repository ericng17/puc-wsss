"""Generate Full trainer from unmodified stability B10 and B12 generator."""
from puc_engine.prepare_b12 import generate as generate_b12


def generate(source):
    source=generate_b12(source)
    def rep(old,new):
        nonlocal source
        if source.count(old)!=1: raise ValueError('B14 anchor mismatch: '+old[:100])
        source=source.replace(old,new)
    rep('from puc_engine.warmup_transfer import validate_warmup, extend_optimizer_state','from puc_engine.warmup_transfer import validate_warmup, extend_optimizer_state\nfrom puc_engine.full import full_batch, PathologyMeter\nfrom puc_engine.pathology_prior import PathologyConfig')
    rep("if args.method == 'ablation2' else None)","if args.method == 'full' else None)")
    rep("contract = dict(contract, ablation2=cfg.contract(), evaluation_model='student',","pathology = PathologyConfig()\n    contract = dict(contract, ablation2=cfg.contract(), pathology=pathology.contract(), evaluation_model='student',")
    rep("'warmup_transfer','prepare_b12'):","'warmup_transfer','prepare_b12','pathology_prior','full','prepare_b14'):")
    rep("{'train_b12.py':sha256(__file__)}","{'train_b14.py':sha256(__file__)}")
    rep("aux_meter = AuxiliaryMeter(contract['class_names'])","aux_meter = PathologyMeter(contract['class_names'])")
    rep('batch_result = ablation2_batch(model,img,label,criterion,get_loss_weights(args),ema,weighting,risk_meter=risk_meter)','batch_result = full_batch(model,img,label,criterion,get_loss_weights(args),ema,weighting,risk_meter=risk_meter,pathology=pathology)')
    rep("print('[Ablation2]'","print('[Full]'")
    rep("(f'recovered_epoch_{ep+1:04d}.jsonl',''.join(json.dumps(r)+'\\n' for r in aux_meter.records))]", "(f'recovered_epoch_{ep+1:04d}.jsonl',''.join(json.dumps(r)+'\\n' for r in aux_meter.records)),\n                           (f'pathology_epoch_{ep+1:04d}.jsonl',''.join(json.dumps(r)+'\\n' for r in aux_meter.pathology_records))]")
    rep("choices=['ablation2'], default='ablation2'","choices=['full'], default='full'")
    rep('same B12 recipe','same B14 recipe')
    compile(source,'train_b14.py','exec')
    return source
