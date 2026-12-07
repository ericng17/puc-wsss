import pytest
from puc_engine.early_stopping import decide_early_stop

def hist(scores):
    return [{'epoch': i+1, 'val_mean_iou': s} for i,s in enumerate(scores)]

@pytest.mark.parametrize('n,p', [(10,3),(15,4),(20,6),(25,7),(50,13)])
def test_patience(n,p):
    assert decide_early_stop(hist([.5]),phase_start=1,planned_epochs=n).patience == p

def test_consecutive_not_total_and_reset():
    h=hist([.6,.5,.5,.61,.60,.60,.59])
    assert not decide_early_stop(h[:-1],phase_start=1,planned_epochs=10).stop
    assert decide_early_stop(h,phase_start=1,planned_epochs=10).stop

def test_phase_baseline_and_reset():
    h=hist([.6]*15+[.59,.59,.61,.6,.605,.60])
    d=decide_early_stop(h,phase_start=16,planned_epochs=10)
    assert (d.stop,d.stale_epochs,d.best_epoch)==(True,3,18)

def test_delta_and_checkpoint_separate():
    d=decide_early_stop(hist([.6,.6005,.6006,.6007]),phase_start=1,planned_epochs=10,min_delta=.001)
    assert d.stop and d.best_epoch==4 and d.reference_miou==.6

def test_tie():
    d=decide_early_stop(hist([.6]*4),phase_start=1,planned_epochs=10)
    assert d.stop and d.best_epoch==1

@pytest.mark.parametrize('h', [[],[{'epoch':2,'val_mean_iou':.6}],hist([float('nan')]),hist([60])])
def test_invalid(h):
    with pytest.raises(ValueError): decide_early_stop(h,phase_start=1,planned_epochs=10)


def test_phase_first_epoch_below_warmup_is_not_stale():
    h=hist([.7]*15+[.5])
    d=decide_early_stop(h,phase_start=16,planned_epochs=10)
    assert (d.best_epoch,d.best_miou)==(1,.7)
    assert (d.phase_best_epoch,d.phase_best_miou)==(16,.5)
    assert d.stale_epochs==0 and not d.stop and d.last_improvement_epoch==16


def test_phase_improvements_below_global_best_reset_patience():
    h=hist([.6]*12+[.65,.6,.6]+[.61,.62,.61,.61,.615])
    d=decide_early_stop(h[:-1],phase_start=16,planned_epochs=10)
    assert not d.stop and d.stale_epochs==2
    d=decide_early_stop(h,phase_start=16,planned_epochs=10)
    assert d.stop and d.stale_epochs==3
    assert (d.best_epoch,d.best_miou)==(13,.65)
    assert (d.phase_best_epoch,d.phase_best_miou)==(17,.62)


def test_resume_reconstructs_phase_and_global_best():
    h=hist([.65]*15+[.61,.60,.62,.61,.60,.63,.62])
    d=decide_early_stop(h[:20],phase_start=16,planned_epochs=10)
    assert d.stale_epochs==2 and not d.stop
    d=decide_early_stop(h,phase_start=16,planned_epochs=10)
    assert d.stale_epochs==1 and d.phase_best_epoch==21 and d.best_epoch==1


def test_delta_preserves_true_phase_max_separately():
    d=decide_early_stop(hist([.7]*15+[.6,.6005,.6006,.6007]),phase_start=16,planned_epochs=10,min_delta=.001)
    assert d.stop and d.reference_miou==.6 and d.phase_best_epoch==19 and d.best_epoch==1
