import numpy as np
import torch

def features(h, h_prev=None):
    return torch.cat([h, torch.zeros_like(h) if h_prev is None else h - h_prev], -1)


def freezing_target(c, eps=1e-3):
    return -np.log(np.abs(np.asarray(c, dtype=np.float64)) + eps)
