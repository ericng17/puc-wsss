"""Estimate independent class priors using observed labels and cached features."""
import numpy as np
from sklearn.decomposition import PCA
from priors.positive_guided_gmm import PositiveGuidedGMM


def estimate_priors(features, observed_labels, *, class_names=None, pca_dim=16,
                    seed=11, min_positives=20, **gmm_kwargs):
    x = np.asarray(features, dtype=np.float64)
    s = np.asarray(observed_labels)
    if x.ndim != 2 or s.ndim != 2 or len(x) != len(s) or not len(x) or not x.shape[1] or not s.shape[1]:
        raise ValueError('Expected aligned nonempty [N,D] features and [N,C] labels')
    if not np.isfinite(x).all() or not np.isin(s, [0, 1]).all():
        raise ValueError('Expected finite features and binary labels')
    if min_positives < 2 or pca_dim < 0:
        raise ValueError('Invalid min_positives or pca_dim')
    names = list(class_names) if class_names is not None else [str(i) for i in range(s.shape[1])]
    if len(names) != s.shape[1] or len(set(names)) != len(names):
        raise ValueError('Invalid class names')
    # Fit PCA on training features only. Standardize reduced dimensions for common variance floor.
    if pca_dim:
        k = min(pca_dim, x.shape[1], len(x)-1)
        if k < 1:
            raise ValueError('Insufficient samples for PCA')
        pca = PCA(n_components=k, random_state=seed, svd_solver='randomized')
        x = pca.fit_transform(x)
    scale = x.std(axis=0)
    keep = scale > 1e-10
    if not keep.any():
        raise ValueError('No varying features; prior cannot be inferred')
    x = (x[:, keep]-x[:, keep].mean(axis=0))/scale[keep]
    rows = []
    for c, name in enumerate(names):
        mask = s[:, c] == 1
        n_p, n_u = int(mask.sum()), int((~mask).sum())
        q = n_p/len(x)
        if n_p == 0:
            raise ValueError(f'{name}: no observed positive; B01 cannot use q=0')
        if n_u == 0:
            rows.append(dict(class_name=name, n_positive=n_p, n_unlabeled=0, observed_rate=1.,
                             alpha=None, prior=1., missing_rate=0., correction_ratio=1.,
                             warnings=['All labels observed positive; no mixture to fit']))
            continue
        if n_p < min_positives or n_u < 2:
            raise ValueError(f'{name}: insufficient samples for PU-GMM ({n_p} P, {n_u} U)')
        gmm = PositiveGuidedGMM(**gmm_kwargs).fit(x[mask], x[~mask])
        alpha = float(gmm.predict_positive_proba(x[~mask]).mean())
        pi = q+(1-q)*alpha
        warnings = []
        if not gmm.converged_: warnings.append('EM did not converge')
        if gmm.separation_ < 1: warnings.append('Weak mean separation; prior may be unreliable')
        if np.ptp(gmm.near_optimal_alpha_range_) > .1: warnings.append('Near-optimal starts disagree on mixture proportion')
        if alpha < .01 or alpha > .99: warnings.append('Mixture proportion near boundary')
        if n_p < 5*x.shape[1]: warnings.append('Few positives relative to feature dimension')
        rows.append(dict(class_name=name, n_positive=n_p, n_unlabeled=n_u, observed_rate=q,
                         alpha=alpha, prior=pi, missing_rate=1-q/pi, correction_ratio=pi/q,
                         converged=gmm.converged_, iterations=gmm.n_iter_, separation=gmm.separation_,
                         mean_log_likelihood=gmm.mean_log_likelihood_,
                         near_optimal_alpha_range=gmm.near_optimal_alpha_range_, warnings=warnings))
    return dict(method='fixed_positive_diagonal_gaussian_em', n_samples=len(x),
                feature_dim=x.shape[1], pca_dim_requested=pca_dim, seed=seed,
                class_names=names, prior=[r['prior'] for r in rows],
                observed_rate=[r['observed_rate'] for r in rows], classes=rows)
