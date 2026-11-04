"""
Reproducible random seeding.

A research project must be repeatable, so we seed every source of randomness:
Python's `random`, NumPy, and PyTorch (CPU + CUDA). Setting cuDNN to
deterministic mode removes the small run-to-run variation that comes from
cuDNN auto-tuning, at a minor speed cost.
"""

import os
import random

import numpy as np
import torch


def set_seed(seed=42, deterministic=True):
    """
    Seed all RNGs used in the project.

    Args:
        seed          : the integer seed.
        deterministic : if True, force cuDNN into deterministic mode. Slightly
                        slower but gives repeatable results — the right default
                        for research. Set False later if you need max speed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    return seed
