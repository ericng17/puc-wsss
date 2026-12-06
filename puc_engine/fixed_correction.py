"""B16 controlled experiment: fixed correction coefficient, dynamic consistency.
No changes to recovery, observed labels, priors or EMA. No pathology prior.
"""
from puc_engine.ablation2 import AuxiliaryWeighting


def correction_contract():
    return dict(version=1, mode='fixed', coefficient=1.0, uncertainty_regularizer=False)


class FixedCorrectionWeighting(AuxiliaryWeighting):
    """Keep optimizer parameter layout; freeze the unused correction scalar."""
    def __init__(self, config):
        if config.weighting != 'uncertainty' or config.lambda_corr != 1.0:
            raise ValueError('B16 requires dynamic consistency and lambda_corr=1')
        super().__init__(config)
        self.raw_corr.requires_grad_(False)

    def coefficient(self, name):
        if name == 'corr':
            return 1.0
        return super().coefficient(name)

    def forward(self, pu, cons, corr, *, cons_active, corr_active):
        total = super().forward(pu, cons, corr, cons_active=cons_active, corr_active=False)
        if corr_active:
            total = total + corr.float()
        return total
