import numpy as np


def value_at_risk(losses, alpha: float, xp=np):
    """
    VaR_alpha over the last axis: the smallest loss with at least a share 1 - alpha of the samples at or below it.
    """
    m     = losses.shape[-1]
    index = max(int(np.ceil(m * (1.0 - alpha))) - 1, 0)
    return xp.sort(losses, axis=-1)[..., index]


def cvar(losses, alpha: float, xp=np):
    """
    CVaR_alpha over the last axis, of the samples as an empirical distribution (Rockafellar-Uryasev):
    VaR + E[(L - VaR)+] / alpha. alpha = 1 gives the mean, small alpha the mean of the worst alpha share.
    Returns (VaR, CVaR).
    """
    var = value_at_risk(losses, alpha, xp)
    return var, var + (losses - var[..., None]).clip(0.0, None).mean(axis=-1) / alpha
