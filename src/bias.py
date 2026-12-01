"""Stochastic bias-force policies.

Both methods map the (Kabsch-aligned) configuration to a random bias force:

* FS-TPS  (``--method fs``):  the network outputs mean and log-std of a Gaussian over
  the bias; a force is drawn as ``mean + eps * std``. Regularised with an entropy bonus.
* LaS-TPS (``--method las``): variational information bottleneck. An encoder outputs
  ``q(z|x) = N(mu, diag(exp(logvar)))``, ``z`` is sampled and decoded to the bias.
  Regularised with ``beta * KL(q(z|x) || N(0, I))``.

``forward`` returns ``(force, info)``; ``regularization(info, temperature, num_paths)``
returns the term added to the trajectory-balance loss.
"""

import math

import torch
from torch import nn
from torch.nn.functional import softplus

from utils.utils import kabsch

# Network output is in kJ/(mol*nm); multiply by this to get (Da*nm)/fs**2
FORCE_UNIT = 1e-6


def mlp(dims, final_activation=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or final_activation:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def build_policy(args, mds):
    if args.method == "fs":
        return FSBiasForce(args, mds)
    if args.method == "las":
        return LaSBiasForce(args, mds)
    raise ValueError(f"Unknown method: {args.method}")


class BiasForce(nn.Module):
    def __init__(self, args, mds):
        super().__init__()
        self.bias = args.bias
        self.molecule = args.molecule
        self.heavy_atoms = mds.heavy_atoms
        self.num_particles = mds.num_particles
        self.input_dim = mds.num_particles * (3 + 1)
        if self.bias == "force":
            self.output_dim = mds.num_particles * 3
        elif self.bias == "scale":
            self.output_dim = mds.num_particles
        else:
            raise ValueError(f"Unknown bias type: {self.bias}")
        self.log_z = nn.Parameter(torch.tensor(0.0))

    def featurize(self, pos, target):
        R, t = kabsch(pos[:, self.heavy_atoms], target[:, self.heavy_atoms])
        x = torch.matmul(pos, R.transpose(-2, -1)) + t
        dist = torch.norm(x - target, dim=-1, keepdim=True)
        x = torch.cat([x, dist], dim=-1).reshape(-1, self.input_dim)
        return x, R, t

    def to_force(self, out, pos, target, R, t):
        if self.bias == "force":
            return torch.matmul(out.view(*pos.shape), R)
        if self.bias == "scale":
            target_aligned = torch.matmul(target - t, R)
            scale = softplus(out.view(*pos.shape[:-2], self.num_particles, 1))
            return scale * (target_aligned - pos)


class FSBiasForce(BiasForce):
    LOG_STD_MIN, LOG_STD_MAX = -10.0, 2.0

    def __init__(self, args, mds):
        super().__init__(args, mds)
        self.entropy_coef = args.entropy_coef
        # The FS-TPS aldp results were trained with this (larger) network.
        self.mlp = mlp([self.input_dim, 512, 1024, 2048, 1024, 512, 2 * self.output_dim])
        self.to(args.device)

    def forward(self, pos, target):
        x, R, t = self.featurize(pos, target)
        mean, log_std = self.mlp(x).chunk(2, dim=-1)
        log_std = log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp()
        sampled = mean + torch.randn_like(mean) * std
        return self.to_force(sampled, pos, target, R, t), {"log_std": log_std}

    def regularization(self, info, temperature, num_paths):
        # Differential entropy of N(mean, (FORCE_UNIT * std)^2), summed over all
        # dimensions of a path and averaged over paths. log det is invariant to the
        # Kabsch rotation, so it can be computed in the aligned frame.
        log_std = info["log_std"]
        per_dim = 0.5 * math.log(2 * math.pi * math.e) + math.log(FORCE_UNIT) + log_std
        entropy = per_dim.sum() / num_paths
        coef = self.entropy_coef * float(temperature) / 300.0
        return -coef * entropy, {"entropy": entropy.item()}


class LaSBiasForce(BiasForce):
    def __init__(self, args, mds):
        super().__init__(args, mds)
        self.latent_dim = args.latent_dim
        self.beta = args.beta
        if args.molecule == "aldp":
            enc, dec = [64, 128, 64], [64, 128, 64]
        else:
            enc, dec = [1024, 512, 256], [256, 512, 1024]
        self.encoder = mlp([self.input_dim] + enc, final_activation=True)
        self.fc_mu = nn.Linear(enc[-1], self.latent_dim)
        self.fc_logvar = nn.Linear(enc[-1], self.latent_dim)
        self.decoder_bias = mlp([self.latent_dim] + dec + [self.output_dim])
        self.to(args.device)

    def forward(self, pos, target):
        x, R, t = self.featurize(pos, target)
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        # Reparameterisation
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        out = self.decoder_bias(z)
        return self.to_force(out, pos, target, R, t), {"mu": mu, "logvar": logvar}

    def regularization(self, info, temperature, num_paths):
        mu, logvar = info["mu"], info["logvar"]
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        return self.beta * kl, {"kl": kl.item()}
