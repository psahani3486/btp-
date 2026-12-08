"""
MixStyle (Zhou et al., ICLR 2021) for Domain-Generalizable Re-ID.

Probabilistically mixes per-instance channel mean and standard deviation across
samples in early CNN stages during training, synthesizing novel camera/lighting
feature styles with zero extra learnable parameters. Inactive at eval time.
"""

import random
import torch
import torch.nn as nn


class MixStyle(nn.Module):
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.beta = torch.distributions.Beta(self.alpha, self.alpha)

    def forward(self, x):
        if (not self.training) or random.random() > self.p or x.size(0) < 2:
            return x

        B = x.size(0)
        x_f = x.float()
        mu = x_f.mean(dim=[2, 3], keepdim=True)
        var = x_f.var(dim=[2, 3], keepdim=True, unbiased=False)
        sig = (var + self.eps).sqrt()
        x_normed = (x_f - mu) / sig

        lmda = self.beta.sample((B, 1, 1, 1)).to(device=x.device, dtype=torch.float32)
        perm = torch.randperm(B, device=x.device)

        mu2, sig2 = mu[perm], sig[perm]
        mu_mix = mu * lmda + mu2 * (1.0 - lmda)
        sig_mix = sig * lmda + sig2 * (1.0 - lmda)

        out = x_normed * sig_mix + mu_mix
        return out.to(dtype=x.dtype)
