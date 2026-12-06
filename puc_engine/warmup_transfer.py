"""Strict transfer of a B10 epoch-boundary checkpoint into B12.
No data regeneration, no evaluation of test, no reset of Student optimizer.
"""
from copy import deepcopy
import math


def extend_optimizer_state(saved, fresh):
    """Append fresh auxiliary parameter group(s), preserving all old SGD state.
    PolyOptimizer must be constructed with ALL groups before loading to preserve
    its private initial-LR list. Only the new groups have fresh optimizer state.
    """
    old, new = saved['param_groups'], fresh['param_groups']
    if len(old) != 4 or len(new) != 5:
        raise ValueError('Expected four Student groups and one auxiliary group')
    for a,b in zip(old,new):
        if a['params'] != b['params']:
            raise ValueError('Optimizer parameter ID/order mismatch')
        for key in ('momentum','weight_decay','dampening','nesterov','maximize'):
            if a.get(key) != b.get(key):
                raise ValueError('Optimizer group recipe mismatch: '+key)
    oldids={p for g in old for p in g['params']}
    extraids=set(new[4]['params'])
    if oldids & extraids or not extraids or not set(saved['state']) <= oldids or fresh['state']:
        raise ValueError('Unexpected optimizer state or ID overlap')
    return {'state':saved['state'], 'param_groups':deepcopy(old)+deepcopy(new[4:])}


def validate_warmup(state, old_contract, recipe, *, dataset_size=16678, warmup=15):
    if state['puc_contract'] != old_contract or state['recipe'] != recipe:
        raise ValueError('B10 checkpoint contract/recipe mismatch')
    if state['epoch'] != warmup or state['dataset_size'] != dataset_size:
        raise ValueError('Expected exact warm-up boundary (epoch 15) and dataset size')
    if state['global_step'] != warmup*(dataset_size//recipe['batch_size']):
        raise ValueError('Warm-up global step mismatch')
    history=state['eval_history']
    if [v['epoch'] for v in history]!=list(range(1,warmup+1)) or any(not math.isfinite(v['val_mean_iou']) for v in history):
        raise ValueError('Warm-up validation history incomplete')
    if state['best_val_miou']!=max(v['val_mean_iou'] for v in history):
        raise ValueError('Warm-up best score mismatch')
    for key in ('model','optimizer','scaler','python_rng','numpy_rng','torch_rng','cuda_rng','loader_rng'):
        if key not in state: raise ValueError('Missing '+key)
    return dict(version=1,warmup_epochs=warmup,decay=.99,last_epoch=warmup-1,num_updates=0,teacher=None)
