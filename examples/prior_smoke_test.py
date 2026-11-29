"""Synthetic simulation; truth is used only for post-hoc evaluation."""
import numpy as np
from priors import estimate_priors


def synthetic(seed=11, n=6000):
    rng = np.random.default_rng(seed)
    prevalence = np.array([.7,.6,.3,.15])
    y = (rng.random((n,4)) < prevalence).astype(int)
    x = (2*y-1)*3 + rng.normal(size=(n,4))
    s = y * (rng.random(y.shape) >= .4)
    return x, s, y


def main():
    x,s,y = synthetic()
    result = estimate_priors(x,s,class_names=['TE','NEC','LYM','TAS'],pca_dim=0)
    # These simulated features intentionally align with each class axis. The other
    # axes are nuisance mixtures; use the output to diagnose model misspecification.
    print('Class     q      estimated_pi  true_pi   estimated_r  true_r')
    for i,row in enumerate(result['classes']):
        truth = y[:,i].mean()
        print(f"{row['class_name']:4s}  {row['observed_rate']:.4f}    {row['prior']:.4f}       {truth:.4f}     {row['missing_rate']:.4f}       {1-row['observed_rate']/truth:.4f}")
    print('Synthetic only. No LUAD images or UNI weights used.')

if __name__ == '__main__': main()
