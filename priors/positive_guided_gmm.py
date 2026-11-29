"""Fixed positive diagonal Gaussian + learned negative diagonal Gaussian on U.
Under class-wise SCAR the observed positives represent hidden positives.
This is a parametric research prototype, not a general identifiable PU estimator.
"""
import numpy as np
from scipy.special import logsumexp


def _logpdf(x, mean, var):
    return -0.5 * (np.log(2 * np.pi * var).sum() + ((x - mean)**2 / var).sum(axis=1))


class PositiveGuidedGMM:
    def __init__(self, *, reg=1e-3, max_iter=300, tol=1e-7,
                 starts=(.05, .25, .5, .75, .95)):
        if not np.isfinite([reg, tol]).all() or reg <= 0 or tol <= 0 or max_iter < 1:
            raise ValueError('Invalid EM configuration')
        if not starts or not all(0 < a < 1 for a in starts):
            raise ValueError('starts must lie strictly between zero and one')
        self.reg, self.max_iter, self.tol, self.starts = reg, max_iter, tol, tuple(starts)

    def fit(self, positive, unlabeled):
        p, u = np.asarray(positive, dtype=np.float64), np.asarray(unlabeled, dtype=np.float64)
        if p.ndim != 2 or u.ndim != 2 or p.shape[1] != u.shape[1] or not p.shape[1]:
            raise ValueError('Expected matching two-dimensional feature arrays')
        if len(p) < 2 or len(u) < 2 or not np.isfinite(p).all() or not np.isfinite(u).all():
            raise ValueError('Need at least two finite examples per pool')
        self.positive_mean_ = p.mean(axis=0)
        self.positive_var_ = np.maximum(p.var(axis=0), self.reg)
        lp = _logpdf(u, self.positive_mean_, self.positive_var_)
        # Initialize negative distribution from least positive-like unlabeled examples.
        # This is initialization only, not hard pseudo-label assignment.
        order = np.argsort(lp, kind='stable')
        results = []
        for start in self.starts:
            subset = u[order[:max(2, int(np.ceil((1-start)*len(u))))]]
            mu = subset.mean(axis=0)
            var = np.maximum(subset.var(axis=0), self.reg)
            a = start
            prev = -np.inf
            converged = False
            for step in range(1, self.max_iter+1):
                logj = np.stack((np.log(a)+lp, np.log1p(-a)+_logpdf(u, mu, var)), axis=1)
                norm = logsumexp(logj, axis=1)
                ll = float(norm.mean())
                gamma = np.exp(logj[:, 0] - norm)
                if np.isfinite(prev) and abs(ll-prev) <= self.tol:
                    converged = True
                    break
                if step == self.max_iter:
                    break
                prev = ll
                a = float(np.clip(gamma.mean(), 1e-8, 1-1e-8))
                w = 1-gamma
                mass = w.sum()
                if mass > 1e-10:
                    mu = (w[:, None]*u).sum(axis=0)/mass
                    var = np.maximum((w[:, None]*(u-mu)**2).sum(axis=0)/mass, self.reg)
            results.append((ll, a, mu, var, converged, step))
        ll, a, mu, var, converged, steps = max(results, key=lambda r:r[0])
        self.alpha_ = a
        self.negative_mean_, self.negative_var_ = mu, var
        self.converged_, self.n_iter_, self.mean_log_likelihood_ = converged, steps, ll
        near = [r[1] for r in results if ll-r[0] <= 1e-3]
        self.near_optimal_alpha_range_ = [float(min(near)), float(max(near))]
        self.separation_ = float(np.sqrt(np.sum((self.positive_mean_-mu)**2 / ((self.positive_var_+var)/2))))
        return self

    def predict_positive_proba(self, unlabeled):
        if not hasattr(self, 'alpha_'):
            raise RuntimeError('Fit the estimator first')
        u = np.asarray(unlabeled, dtype=np.float64)
        if u.ndim != 2 or u.shape[1] != len(self.positive_mean_) or not np.isfinite(u).all():
            raise ValueError('Invalid feature array')
        lp = np.log(self.alpha_) + _logpdf(u, self.positive_mean_, self.positive_var_)
        ln = np.log1p(-self.alpha_) + _logpdf(u, self.negative_mean_, self.negative_var_)
        return np.exp(lp - np.logaddexp(lp, ln))
