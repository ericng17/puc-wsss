"""Generate B16 from the exact B10 trainer via unchanged B12 generator."""
from puc_engine.prepare_b12 import generate as generate_b12


def generate(source):
    source = generate_b12(source)
    def rep(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('B16 anchor mismatch: '+old[:100])
        source=source.replace(old,new)
    rep('from puc_engine.warmup_transfer import validate_warmup, extend_optimizer_state',
        'from puc_engine.warmup_transfer import validate_warmup, extend_optimizer_state\nfrom puc_engine.fixed_correction import FixedCorrectionWeighting, correction_contract')
    rep("if args.method == 'ablation2' else None)","if args.method == 'fixedcorr' else None)")
    rep('weighting = AuxiliaryWeighting(cfg).cuda()', 'weighting = FixedCorrectionWeighting(cfg).cuda()')
    rep('contract = dict(contract, ablation2=cfg.contract(), evaluation_model=',
        'contract = dict(contract, ablation2=cfg.contract(), correction_weighting=correction_contract(), evaluation_model=')
    rep("'warmup_transfer','prepare_b12'):","'warmup_transfer','prepare_b12','fixed_correction','prepare_b16'):")
    rep("{'train_b12.py':sha256(__file__)}", "{'train_b16.py':sha256(__file__)}")
    rep("choices=['ablation2'], default='ablation2'", "choices=['fixedcorr'], default='fixedcorr'")
    rep("print('[Ablation2]'", "print('[FixedCorr]'")
    rep('same B12 recipe','same B16 recipe')
    compile(source,'train_b16.py','exec')
    return source
