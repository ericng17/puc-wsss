"""Generate train_puc.py beside the verified SSHR snapshot, without changing train_sshr.py."""
import argparse
import hashlib
from pathlib import Path

# SHA-256 over universal-newline text (allows Windows checkout).
EXPECTED = 'e8b3d4fbc6859683136a429c0d23e27c26d8b76d01fb4f813e95efc05493353e'

EXPECTED_FILES = {
    'tool/GenDataset.py':'8066300d876d78ce6e6e9714b4152ab5006415092ffe1ddcb7779202ecfc5038',
    'network/resnet38_cls.py':'570c9cffdeb0beb22eadd05a748c3917e48a26d48fdf1b6b4563b529d774b0ec',
    'network/resnet38d.py':'77b699d2db5321393320de5a59382ac07e87ecb999797a914dda1f38eebb73fa',
    'tool/torchutils.py':'cce24c7096d6b02688dc3b3e0c60edbca65ad9cc8bc643e8624e784fbc67ac1b',
    'tool/infer_fun.py':'1c5b09ff81f4e0b1dde00d0a58b8cd418095e61c699727ff6da57584fb52e8ca',
    'tool/iouutils.py':'7614fd9b75f13c65cfe6121efe1e44fa2b3a0d9a0d441f6985e8c307dc460490',
}

def check_tree(root):
    for name, expected in EXPECTED_FILES.items():
        p = root/name
        if hashlib.sha256(p.read_text(encoding='utf-8').encode()).hexdigest() != expected:
            raise ValueError(f'SSHR file changed: {name}. Review/rebase required.')

def generate(source):
    if hashlib.sha256(source.encode()).hexdigest() != EXPECTED:
        raise ValueError('SSHR snapshot differs. Review/rebase integration on teammate final source; do not bypass.')
    def replace(old,new,count=1):
        nonlocal source
        if source.count(old)!=count: raise ValueError(f'Patch anchor mismatch: {old[:80]}')
        source=source.replace(old,new)
    replace('import os\n', '''import os
from pathlib import Path
from puc_engine.contract import load_contract, sha256, source_hashes, CLASSES
from puc_engine.dataset import ManifestDataset
from puc_engine.objective import ClasswiseNNPU, RiskMeter, classification_loss
''')
    replace('    train_dataset = Stage1_TrainDataset(data_path=args.trainroot, transform=transform_train, dataset=args.dataset, img_size=args.img_size)', '''    ids, labels, contract = load_contract(args.trainroot, args.manifest, args.dataset, args.prior_json)
    train_dataset = ManifestDataset(args.trainroot, ids, labels, dataset=args.dataset, img_size=args.img_size)
    criterion = (ClasswiseNNPU(contract['prior'], contract['observed_rate'], loss=args.pu_loss).cuda()
                 if args.method == 'ablation1' else None)
    if not args.resume and sha256(args.weights) != args.init_sha256:
        raise ValueError('Pretrained initialization SHA-256 mismatch')
    contract.update(method=args.method, pu_loss=args.pu_loss, init_sha256=args.init_sha256,
                    dataset_revision=args.dataset_revision,
                    evaluation=dict(every=args.eval_every, infer_thr=args.infer_thr, cam_weights=list(get_cam_weights(args))),
                    source_sha256=source_hashes(Path(__file__).resolve().parent))
    # Also bind the actual B01 and integration implementation to resume.
    import losses.nnpu as nnpu_module
    import puc_engine.contract as contract_module
    import puc_engine.dataset as dataset_module
    import puc_engine.objective as objective_module
    contract['module_sha256'] = {m.__name__:sha256(m.__file__) for m in
                                 (nnpu_module, contract_module, dataset_module, objective_module)}
    print('[Contract]', json.dumps(contract, sort_keys=True), flush=True)''')
    replace('    train_dataset.object.sort(key=lambda item: os.path.relpath(item[0], args.trainroot))', '    # ManifestDataset already sorted by canonical relative ID.')
    replace('    start_epoch = 0\n', '''    contract_path = Path(args.save_folder) / 'puc_contract.json'
    if args.resume:
        if not contract_path.exists() and Path(args.resume).resolve().parent == Path(args.save_folder).resolve():
            raise ValueError('Missing contract in resume output folder')
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError('Output contract mismatch')
    elif any(Path(args.save_folder).iterdir()):
        raise ValueError('Use a new empty save_folder for a fresh run')
    contract_path.write_text(json.dumps(contract, indent=2)+'\\n')
    start_epoch = 0
''')
    replace("        if state['recipe'] != recipe or state['dataset_size'] != len(train_dataset):", "        if state.get('puc_contract') != contract or state['recipe'] != recipe or state['dataset_size'] != len(train_dataset):")
    replace('        ep_count = ep_EM = ep_acc = 0','        ep_count = ep_EM = ep_acc = 0\n        avg_meter.pop()\n        risk_meter = RiskMeter()')
    start=source.index('                loss_cls = (')
    end=source.index('                loss = loss_cls', start)
    source=source[:start]+'''                loss_cls = classification_loss((out_56, out_28_1, out_28_2, out_deep), label,
                                               get_loss_weights(args), criterion, risk_meter)
'''+source[end:]
    replace('            loss_adapt_val = torch.zeros((), device=img.device)', '''            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss_adapt_val = torch.zeros((), device=img.device)''')
    replace('                scaler.step(optimizer)', '''                if args.smoke_batches:
                    scaler.unscale_(optimizer)
                    if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                        raise FloatingPointError('Nonfinite gradients in smoke')
                scaler.step(optimizer)''')
    replace('                optimizer.step()', '''                if args.smoke_batches and not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError('Nonfinite gradients in smoke')
                optimizer.step()''')
    replace('    for ep in range(start_epoch, args.max_epoches):', '''    if args.smoke_batches > len(train_data_loader):
        raise ValueError('smoke_batches exceeds one epoch')
    for ep in range(start_epoch, args.max_epoches):''')
    replace('            if (optimizer.global_step) % 100', '''            if args.smoke_batches and iter + 1 >= args.smoke_batches:
                print('[Smoke]', json.dumps({'batches':iter+1, 'loss':loss.item(),
                      'risk':risk_meter.summary(contract['class_names'])}), flush=True)
                return {'smoke':True}
            if (optimizer.global_step) % 100''')
    # exact indentation prevents matching nested checkpoint assignment in test_phase
    replace('\n        checkpoint_path = get_checkpoint_path(args)\n', '''
        diagnostic = risk_meter.summary(contract['class_names'])
        if diagnostic is not None:
            record = dict(epoch=ep+1, **diagnostic)
            print('[PU risk]', json.dumps(record), flush=True)
            with open(Path(args.save_folder)/'pu_risk.jsonl','a',encoding='utf-8') as f:
                f.write(json.dumps(record)+'\\n')
        checkpoint_path = get_checkpoint_path(args)
''')
    replace("            test_score = test_phase(args, dataroot=args.testroot, split_name='test', checkpoint_path=checkpoint_path, state_dict=state_dict)\n",'')
    replace("            test_miou = test_score.get('Mean IoU') if test_score is not None else None\n",'')
    replace("                'test_mean_iou': test_miou,\n",'')
    replace("                'test_mean_dice': test_score.get('Mean Dice') if test_score is not None else None,\n",'')
    replace("                best_val_miou = val_miou\n", "                best_val_miou = val_miou\n                if args.save_checkpoints:\n                    torch.save(model.state_dict(), os.path.join(args.save_folder, 'stage1_best_val.pth'))\n")
    replace("                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),", "                'puc_contract': contract,\n                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),")
    replace("    print(f'[{split_name}] {score}', flush=True)","    if score is None or not np.isfinite(score.get('Mean IoU', float('nan'))):\n        raise RuntimeError(f'Evaluation failed: {split_name}')\n    print(f'[{split_name}] {score}', flush=True)")
    replace('    args = parser.parse_args()', '''    parser.add_argument('--method', choices=['baseline','ablation1'], default='baseline')
    parser.add_argument('--manifest')
    parser.add_argument('--prior-json')
    parser.add_argument('--pu-loss', choices=['logistic','sigmoid'], default='logistic')
    parser.add_argument('--dataset-revision', help='Agreed dataset snapshot/version identifier')
    parser.add_argument('--init-sha256', help='Agreed pretrained initialization SHA-256 (not a clean-trained checkpoint)')
    parser.add_argument('--smoke-batches', type=int, default=0)
    parser.add_argument('--eval-split', choices=['val','test'], default='val')
    args = parser.parse_args()
    if not args.evaluate_only:
        if args.dataset not in CLASSES or args.n_class != len(CLASSES[args.dataset]):
            parser.error('Unsupported dataset/class count')
        if not args.manifest or not args.dataset_revision or not args.init_sha256 or len(args.init_sha256)!=64:
            parser.error('Training requires --manifest, --dataset-revision and agreed --init-sha256')
        if not args.resume and Path(args.weights).suffix not in ('.params','.pth'):
            parser.error('Expected agreed pretrained .params or .pth weights')
        if args.eval_every and Path(args.valroot).resolve() in (Path(args.trainroot).resolve(), Path(args.testroot).resolve()):
            parser.error('Validation root must differ from training and test roots')
        if (args.method == 'ablation1') != bool(args.prior_json):
            parser.error('Only ablation1 requires --prior-json')
        if args.smoke_batches < 0 or (args.smoke_batches and (args.resume or args.save_checkpoints or args.save_last_k_checkpoints or args.eval_every)):
            parser.error('Smoke requires --no-save-checkpoints --save-last-k-checkpoints 0 --eval_every 0, no resume')'''.replace('--no-save-checkpoints','--no-save_checkpoints'))
    replace('        test_phase(args, dataroot=args.testroot, split_name="test_tta", checkpoint_path=args.weights)', '        test_phase(args, dataroot=args.valroot if args.eval_split=="val" else args.testroot, split_name=args.eval_split, checkpoint_path=args.weights)')
    compile(source,'train_puc.py','exec')
    return source

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sshr-root', required=True, type=Path)
    args=p.parse_args()
    src=args.sshr_root/'train_sshr.py'
    dest=args.sshr_root/'train_puc.py'
    check_tree(args.sshr_root)
    content=generate(src.read_text(encoding='utf-8'))
    if dest.exists() and dest.read_text(encoding='utf-8') != content:
        raise FileExistsError('Refusing to overwrite modified train_puc.py')
    dest.write_text(content, encoding='utf-8', newline='\n')
    print('Generated',dest)
if __name__=='__main__': main()
