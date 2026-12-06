"""Generate B12 from the EXACT stability-patched B10 trainer (not B07 trainer)."""
from pathlib import Path


def generate(source):
    def rep(old,new):
        nonlocal source
        if source.count(old)!=1: raise ValueError('B12 anchor mismatch: '+old[:100])
        source=source.replace(old,new)
    rep('import math\n', '''import math
from puc_engine.ablation2 import Ablation2Config, AuxiliaryWeighting, ablation2_batch, AuxiliaryMeter
from puc_engine.ema_teacher import WarmupEMA
from puc_engine.warmup_transfer import validate_warmup, extend_optimizer_state
''')
    rep("if args.method == 'ablation1' else None)", "if args.method == 'ablation2' else None)")
    rep('    print(\'[Contract]\', json.dumps(contract, sort_keys=True), flush=True)', '''    cfg = Ablation2Config()
    ema = WarmupEMA(cfg.warmup_epochs,cfg.decay)
    weighting = AuxiliaryWeighting(cfg).cuda()
    # Old contract must be the actual B10 contract derived from unchanged sources.
    old_contract = dict(contract, method='ablation1')
    contract = dict(contract, ablation2=cfg.contract(), evaluation_model='student',
                    warmup_source_contract=old_contract)
    from importlib import import_module
    contract['module_sha256'] = dict(contract['module_sha256'])
    for name in ('ablation2','ema_teacher','views','consistency','label_correction','warmup_transfer','prepare_b12'):
        m = import_module('puc_engine.'+name)
        contract['module_sha256'][m.__name__] = sha256(m.__file__)
    contract['source_sha256'] = dict(contract['source_sha256'], **{'train_b12.py':sha256(__file__)})
    print('[Contract]', json.dumps(contract, sort_keys=True), flush=True)''')
    rep('    optimizer = torchutils.PolyOptimizer', '''    optim_params.append({'params':list(weighting.parameters()),'lr':args.lr,'weight_decay':0.})
    optimizer = torchutils.PolyOptimizer''')
    rep("        if state.get('puc_contract') != contract or state['recipe'] != recipe or state['dataset_size'] != len(train_dataset):\n            raise ValueError('Resume requires the same training recipe and dataset size.')\n        model.load_state_dict(state['model'])\n        optimizer.load_state_dict(state['optimizer'])", '''        if args.warmup_fork:
            ema_state = validate_warmup(state, old_contract, recipe, dataset_size=len(train_dataset))
            optimizer_state = extend_optimizer_state(state['optimizer'],optimizer.state_dict())
        else:
            if state.get('puc_contract') != contract or state['recipe'] != recipe or state['dataset_size'] != len(train_dataset):
                raise ValueError('Resume requires the same B12 recipe and dataset size.')
            ema_state = state['ema']
            weighting.load_state_dict(state['aux_weighting'],strict=True)
            optimizer_state = state['optimizer']
        model.load_state_dict(state['model'],strict=True)
        ema.load_state_dict(ema_state,model,next_epoch=state['epoch'])
        optimizer.load_state_dict(optimizer_state)''')
    rep("        print(f'Resuming epoch {start_epoch + 1}; global step {optimizer.global_step}', flush=True)", '''        print(f'Resuming epoch {start_epoch + 1}; global step {optimizer.global_step}', flush=True)
        if start_epoch < cfg.warmup_epochs or start_epoch >= args.max_epoches:
            raise ValueError('B12 requires a checkpoint in the post-warm-up training range')
        del state, optimizer_state, ema_state''')
    rep('        model.train()\n', '''        model.train()
        ema.begin_epoch(ep,model)
        aux_meter = AuxiliaryMeter(contract['class_names'])
        print('[EMA]', 'epoch=',ep+1,'active=',ema.active,'updates=',ema.num_updates,flush=True)\n''')
    start=source.index('                out_56, out_28_1, out_28_2, out_deep, y_deep, cam_56')
    end=source.index('            if not torch.isfinite(loss):',start)
    source=source[:start]+'''                batch_result = ablation2_batch(model,img,label,criterion,get_loss_weights(args),ema,weighting,risk_meter=risk_meter)
                loss,loss_cls,y_deep = batch_result.total,batch_result.pu,batch_result.probability
                aux_meter.update(batch_result,label,filename)

'''+source[end:]
    rep('        for iter, (filename, img, label) in enumerate(train_data_loader):', '''        batch_start = time.monotonic()
        for iter, (filename, img, label) in enumerate(train_data_loader):''')
    rep('            optimizer.zero_grad()','''            optimizer.zero_grad(set_to_none=True)
            step_before = optimizer.global_step''')
    rep("'grad_norm_preclip=',float(grad_norm),'logit_absmax=',\n                      [float(z.detach().abs().max()) for z in (out_56,out_28_1,out_28_2,out_deep)],flush=True)","'grad_norm_preclip=',float(grad_norm),'pu=',float(loss_cls.detach()),'cons=',float(batch_result.cons.detach()),'corr=',float(batch_result.corr.detach()),flush=True)")
    rep('            if args.smoke_batches and iter + 1', '''            ema.after_optimizer_step(model,step_succeeded=optimizer.global_step>step_before)
            del batch_result
            if args.smoke_batches and iter + 1''')
    rep("                print('[Smoke]', json.dumps", "                torch.cuda.synchronize()\n                print('[Smoke]', json.dumps")
    rep("'risk':risk_meter.summary(contract['class_names'])}), flush=True)","'risk':risk_meter.summary(contract['class_names']), 'aux':aux_meter.summary(ema,weighting), 'batch_seconds':time.monotonic()-batch_start, 'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30, 'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}), flush=True)")
    rep('        diagnostic = risk_meter.summary', '''        summary = dict(epoch=ep+1,**aux_meter.summary(ema,weighting))
        print('[Ablation2]',json.dumps(summary),flush=True)
        for name, data in [(f'aux_epoch_{ep+1:04d}.json',json.dumps(summary,indent=2)+'\\n'),
                           (f'recovered_epoch_{ep+1:04d}.jsonl',''.join(json.dumps(r)+'\\n' for r in aux_meter.records))]:
            path=Path(args.save_folder)/name
            tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(data,encoding='utf-8'); os.replace(tmp,path)
        diagnostic = risk_meter.summary''')
    rep("            val_score = test_phase(args, dataroot=args.valroot, split_name='val', checkpoint_path=checkpoint_path, state_dict=state_dict)",'''            # Teacher is not used for validation. Move it off GPU during the separate Net_CAM inference.
            ema.teacher.cpu()
            torch.cuda.empty_cache()
            try:
                val_score = test_phase(args, dataroot=args.valroot, split_name='val', checkpoint_path=checkpoint_path, state_dict=state_dict)
            finally:
                ema.teacher.cuda()''')
    rep("            resume_path = os.path.join", "            state.update(ema=ema.state_dict(),aux_weighting=weighting.state_dict())\n            resume_path = os.path.join")
    rep("choices=['baseline','ablation1'], default='baseline'", "choices=['ablation2'], default='ablation2'")
    rep('    args = parser.parse_args()', "    parser.add_argument('--warmup-fork',action='store_true')\n    args = parser.parse_args()")
    rep("        if (args.method == 'ablation1') != bool(args.prior_json):\n            parser.error('Only ablation1 requires --prior-json')", "        if not args.prior_json or not args.resume:\n            parser.error('B12 requires a trusted B10 epoch-15 or B12 checkpoint and prior')")
    rep("        if args.smoke_batches < 0 or (args.smoke_batches and (args.resume or args.save_checkpoints or args.save_last_k_checkpoints or args.eval_every)):\n            parser.error('Smoke requires --no-save_checkpoints --save-last-k-checkpoints 0 --eval_every 0, no resume')", "        if args.smoke_batches < 0 or (args.smoke_batches and (args.save_checkpoints or args.save_last_k_checkpoints or args.eval_every != 1)):\n            parser.error('B12 smoke uses external resume, --no-save-checkpoints, eval_every 1 (returns before eval)')")
    rep('    if args.resume and not args.save_checkpoints:', '    if args.resume and not args.save_checkpoints and not args.smoke_batches:')
    compile(source,'train_b12.py','exec')
    return source
