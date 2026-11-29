"""Generate train_puc_v2.py from verified SSHR + B03, leaving B03 intact."""
import argparse
from pathlib import Path
from puc_engine.prepare_sshr import check_tree, generate as generate_b03


def generate(source):
    source = generate_b03(source)
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'B07 patch anchor mismatch: {old[:100]}')
        source=source.replace(old,new)
    replace('import math\n', '''import math
from puc_engine.ablation2 import Ablation2Config, AuxiliaryWeighting, ablation2_batch, AuxiliaryMeter
from puc_engine.ema_teacher import WarmupEMA
''')
    replace("if args.method == 'ablation1' else None)", "if args.method in ('ablation1','ablation2') else None)")
    replace("    if not args.resume and sha256(args.weights)", '''    ema = weighting = None
    if args.method == 'ablation2':
        cfg = ablation2_config(args)
        ema = WarmupEMA(cfg.warmup_epochs, cfg.decay)
        weighting = AuxiliaryWeighting(cfg).cuda()
    if not args.resume and sha256(args.weights)''')
    replace('source_sha256=source_hashes(Path(__file__).resolve().parent))', '''source_sha256=v2_source_hashes(Path(__file__).resolve().parent),
                    ablation2=cfg.contract() if ema is not None else None,
                    train_cls_thr=args.train_cls_thr,
                    evaluation_model='student')''')
    # use exact separate anchor
    replace("    print('[Contract]', json.dumps(contract, sort_keys=True), flush=True)", '''    import puc_engine.ablation2 as a2_module
    import puc_engine.ema_teacher as ema_module
    import puc_engine.views as views_module
    import puc_engine.consistency as cons_module
    import puc_engine.label_correction as corr_module
    contract['module_sha256'].update({m.__name__:sha256(m.__file__) for m in
                         (a2_module, ema_module, views_module, cons_module, corr_module)})
    print('[Contract]', json.dumps(contract, sort_keys=True), flush=True)''')
    replace('    optimizer = torchutils.PolyOptimizer', '''    if weighting is not None and list(weighting.parameters()):
        optim_params.append({'params':list(weighting.parameters()),'lr':args.lr,'weight_decay':0.})
    optimizer = torchutils.PolyOptimizer''')
    replace("        optimizer.load_state_dict(state['optimizer'])", '''        if ema is not None:
            weighting.load_state_dict(state['aux_weighting'], strict=True)
            ema.load_state_dict(state['ema'], model, next_epoch=state['epoch'])
        optimizer.load_state_dict(state['optimizer'])''')
    replace('        model.train()\n', '''        model.train()
        if ema is not None:
            ema.begin_epoch(ep, model)
            aux_meter = AuxiliaryMeter(contract['class_names'])
''')
    start=source.index('                out_56, out_28_1, out_28_2, out_deep, y_deep, cam_56')
    end=source.index('            if not torch.isfinite(loss):',start)
    original=source[start:end].rstrip()
    source=source[:start]+'''                if ema is not None:
                    batch_result = ablation2_batch(model, img, label, criterion, get_loss_weights(args),
                                                  ema, weighting, risk_meter=risk_meter)
                    loss, loss_cls, y_deep = batch_result.total, batch_result.pu, batch_result.probability
                    aux_meter.update(batch_result, label, filename)
                else:
'''+ '\n'.join('    '+line for line in original.splitlines())+'\n\n'+source[end:]
    replace('            optimizer.zero_grad()','''            optimizer.zero_grad(set_to_none=True)
            step_before = optimizer.global_step''')
    # Two identical gradient checks, intentionally update both.
    anchor='for p in model.parameters() if p.grad is not None)'
    if source.count(anchor)!=2: raise ValueError('Gradient checks changed')
    source=source.replace(anchor,'for group in optimizer.param_groups for p in group["params"] if p.grad is not None)')
    replace('            if args.smoke_batches and iter + 1', '''            if ema is not None:
                ema.after_optimizer_step(model, step_succeeded=bool(optimizer.global_step > step_before))
                del batch_result
            if args.smoke_batches and iter + 1''')
    replace("'risk':risk_meter.summary(contract['class_names'])}), flush=True)", "'risk':risk_meter.summary(contract['class_names']),\n                      'aux':aux_meter.summary(ema,weighting) if ema is not None else None}), flush=True)")
    replace("        diagnostic = risk_meter.summary", '''        if ema is not None:
            summary = dict(epoch=ep+1, **aux_meter.summary(ema,weighting))
            print('[Ablation2]',json.dumps(summary),flush=True)
            # One atomic file per epoch: retrying an epoch replaces its audit.
            for path, data in [(Path(args.save_folder)/f'aux_epoch_{ep+1:04d}.json',json.dumps(summary,indent=2)+'\\n'),
                               (Path(args.save_folder)/f'recovered_epoch_{ep+1:04d}.jsonl',
                                ''.join(json.dumps(r)+'\\n' for r in aux_meter.records))]:
                tmp = path.with_suffix(path.suffix+'.tmp')
                tmp.write_text(data,encoding='utf-8'); os.replace(tmp,path)
        diagnostic = risk_meter.summary''')
    replace("            resume_path = os.path.join", '''            if ema is not None:
                state.update(ema=ema.state_dict(), aux_weighting=weighting.state_dict())
            resume_path = os.path.join''')
    replace("choices=['baseline','ablation1']", "choices=['baseline','ablation1','ablation2']")
    replace("    args = parser.parse_args()", '''    parser.add_argument('--warmup-epochs',type=int,default=15)
    parser.add_argument('--ema-decay',type=float,default=.99)
    parser.add_argument('--aux-weighting',choices=['fixed','uncertainty'],default='uncertainty')
    parser.add_argument('--lambda-cons',type=float,default=1.)
    parser.add_argument('--lambda-corr',type=float,default=1.)
    parser.add_argument('--observed-threshold',type=float,default=.5)
    parser.add_argument('--confidence-threshold',type=float,nargs='+',default=[.8])
    parser.add_argument('--stability-threshold',type=float,nargs='+',default=[.6])
    parser.add_argument('--brightness',type=float,default=.1)
    parser.add_argument('--contrast',type=float,default=.1)
    parser.add_argument('--saturation',type=float,default=.1)
    parser.add_argument('--flip-prob',type=float,default=.5)
    parser.add_argument('--quarter-turn',action='store_true')
    args = parser.parse_args()
    if not args.evaluate_only and args.method=='ablation2':
        cfg = ablation2_config(args)
        if args.max_epoches <= cfg.warmup_epochs:
            parser.error('Ablation 2 must have at least one post-warmup epoch')
        if cfg.lambda_cons == 0 and cfg.lambda_corr == 0:
            parser.error('Ablation 2 must enable at least one auxiliary loss')''')
    replace("if (args.method == 'ablation1') != bool(args.prior_json):", "if (args.method in ('ablation1','ablation2')) != bool(args.prior_json):")
    replace('Only ablation1 requires --prior-json','Ablation 1 and 2 require --prior-json; baseline does not')
    replace("if __name__ == '__main__':", '''def ablation2_config(args):
    return Ablation2Config(warmup_epochs=args.warmup_epochs,decay=args.ema_decay,
        weighting=args.aux_weighting,lambda_cons=args.lambda_cons,lambda_corr=args.lambda_corr,
        observed_threshold=args.observed_threshold,confidence_threshold=args.confidence_threshold,
        stability_threshold=args.stability_threshold,brightness=args.brightness,contrast=args.contrast,
        saturation=args.saturation,flip_prob=args.flip_prob,quarter_turn=args.quarter_turn)


def v2_source_hashes(root):
    import hashlib
    paths=[root/'train_puc_v2.py',root/'train_sshr.py']
    paths+=sorted((root/'network').rglob('*.py'))+sorted((root/'tool').rglob('*.py'))
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest() for p in paths}


if __name__ == '__main__':''')
    compile(source,'train_puc_v2.py','exec')
    return source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sshr-root',required=True,type=Path)
    args=p.parse_args()
    check_tree(args.sshr_root)
    dest=args.sshr_root/'train_puc_v2.py'
    content=generate((args.sshr_root/'train_sshr.py').read_text(encoding='utf-8'))
    if dest.exists() and dest.read_text(encoding='utf-8')!=content:
        raise FileExistsError('Refusing to overwrite modified train_puc_v2.py')
    dest.write_text(content,encoding='utf-8',newline='\n')
    print('Generated',dest)

if __name__=='__main__': main()
