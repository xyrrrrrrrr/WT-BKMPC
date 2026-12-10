"""The static additive approximation at the shared cruise operating point."""

import numpy as np

from common.offline import Model


def operating_linear_model(system, bilinear):
    """Use the same fit, freezing its input-state term at the cruise origin."""
    B=np.zeros((system.m,system.h,system.h+1))
    B[:,:,0]=bilinear.B[:,:,0]
    return Model(bilinear.A.copy(),B)
