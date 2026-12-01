import math

import torch
import numpy as np
from tqdm import tqdm

from utils.utils import kabsch
from bias import build_policy, FORCE_UNIT


class PathSampler:
    def __init__(self, args, mds):
        self.policy = build_policy(args, mds)
        self.target_measure = TargetPathMeasure(args, mds)
        if args.training:
            self.replay = ReplayBuffer(args, mds)

    def sample(self, args, mds, temperature):
        positions = torch.zeros(
            (args.num_samples, args.num_steps + 1, mds.num_particles, 3),
            device=args.device,
        )
        forces = torch.zeros(
            (args.num_samples, args.num_steps + 1, mds.num_particles, 3),
            device=args.device,
        )
        position, force = mds.report()
        positions[:, 0] = position
        forces[:, 0] = force
        mds.reset()
        mds.set_temperature(temperature)

        for s in tqdm(range(1, args.num_steps + 1), desc="Sampling"):
            bias, _ = self.policy(position.detach(), mds.target_position)
            bias = bias.squeeze().detach()
            mds.step(bias)
            position, force = mds.report()
            positions[:, s] = position
            forces[:, s] = force - FORCE_UNIT * bias  # kJ/(mol*nm) -> (da*nm)/fs**2
        mds.reset()

        log_tpm, final_idx = self.target_measure(positions, forces)
        if args.training:
            self.replay.add((positions, forces, log_tpm, final_idx))
        for i in range(args.num_samples):
            np.save(
                f"{args.save_dir}/positions/{i}.npy",
                positions[i][: final_idx[i] + 1].cpu().numpy(),
            )

    def train(self, args, mds, temperature):
        optimizer = torch.optim.Adam(
            [
                {"params": [self.policy.log_z], "lr": args.log_z_lr},
                {
                    "params": [p for n, p in self.policy.named_parameters() if n != "log_z"],
                    "lr": args.policy_lr,
                },
            ]
        )
        sums = {}
        for _ in tqdm(range(args.trains_per_rollout), desc="Training"):
            positions, forces, log_tpm = self.replay.sample()
            velocities = (positions[:, 1:] - positions[:, :-1]) / args.timestep
            biases, info = self.policy(
                positions.view(-1, positions.size(-2), positions.size(-1)),
                mds.target_position,
            )
            biases = FORCE_UNIT * biases.view(*positions.shape)
            means = (
                1 - args.friction * args.timestep
            ) * velocities + args.timestep / mds.m * (forces[:, :-1] + biases[:, :-1])
            log_bpm = mds.log_prob(velocities[:, 1:] - means[:, :-1]).mean((1, 2, 3))
            if args.control_variate == "global":
                log_z = self.policy.log_z
            elif args.control_variate == "local":
                log_z = (log_tpm - log_bpm).mean().detach()
            elif args.control_variate == "zero":
                log_z = 0
            tb_loss = (log_z + log_bpm - log_tpm).square().mean()
            reg_loss, reg_stats = self.policy.regularization(
                info, temperature, positions.size(0)
            )
            loss = tb_loss + reg_loss

            loss.backward()
            for group in optimizer.param_groups:
                torch.nn.utils.clip_grad_norm_(group["params"], args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()

            step = {"loss": loss.item(), "tb_loss": tb_loss.item(), "reg_loss": reg_loss.item()}
            step.update(reg_stats)
            for k, v in step.items():
                sums[k] = sums.get(k, 0.0) + v
        return {k: v / args.trains_per_rollout for k, v in sums.items()}


class ReplayBuffer:
    def __init__(self, args, mds):
        self.positions = torch.zeros(
            (args.buffer_size, args.num_steps + 1, mds.num_particles, 3),
            device=args.device,
        )
        self.forces = torch.zeros(
            (args.buffer_size, args.num_steps + 1, mds.num_particles, 3),
            device=args.device,
        )
        self.log_tpm = torch.zeros(args.buffer_size, device=args.device)
        # RMSD to the target at the frame closest to it, used for biased sampling
        self.rmsd = torch.full((args.buffer_size,), float("inf"), device=args.device)

        self.idx = 0
        self.device = args.device
        self.batch_size = args.batch_size
        self.num_samples = args.num_samples
        self.buffer_size = args.buffer_size

        # Each batch draws `biased_samples` paths from the lowest `low_pool_pct`
        # fraction of the buffer by RMSD and the rest uniformly.
        self.low_pool_pct = args.low_pool_pct
        self.biased_samples = min(args.biased_samples, args.batch_size)

        self.heavy_atoms = mds.heavy_atoms
        self.target_position = mds.target_position

    def add(self, data):
        positions, forces, log_tpm, final_idx = data
        indices = torch.arange(self.idx, self.idx + self.num_samples) % self.buffer_size
        self.idx += self.num_samples
        self.positions[indices] = positions
        self.forces[indices] = forces
        self.log_tpm[indices] = log_tpm
        self.rmsd[indices] = self._trajectory_rmsd(positions, final_idx)

    def _trajectory_rmsd(self, positions, final_idx):
        final_position = positions[torch.arange(positions.size(0)), final_idx]
        final_position = final_position[:, self.heavy_atoms]
        target = self.target_position[:, self.heavy_atoms]
        R, t = kabsch(final_position, target)
        aligned = torch.matmul(final_position, R.transpose(-2, -1)) + t
        return (aligned - target).square().sum(-1).mean(-1).sqrt()

    def sample(self):
        n_valid = min(self.idx, self.buffer_size)
        n_uniform = self.batch_size - self.biased_samples
        indices = torch.randint(0, n_valid, (n_uniform,), device=self.device)
        if self.biased_samples > 0:
            k = max(1, math.ceil(self.low_pool_pct * n_valid))
            pool = torch.topk(self.rmsd[:n_valid], k, largest=False).indices
            biased = pool[torch.randint(0, k, (self.biased_samples,), device=self.device)]
            indices = torch.cat([indices, biased])
        return (
            self.positions[indices],
            self.forces[indices],
            self.log_tpm[indices],
        )


class TargetPathMeasure:
    def __init__(self, args, mds):
        self.sigma = args.sigma
        self.timestep = args.timestep
        self.friction = args.friction
        self.heavy_atoms = mds.heavy_atoms
        self.target_position = mds.target_position
        self.m = mds.m
        self.log_prob = mds.log_prob

    def __call__(self, positions, forces):
        log_upm = self.unbiased_path_measure(positions, forces)
        log_ri, final_idx = self.relaxed_indicator(positions, self.target_position)
        log_tpm = log_upm + log_ri
        return log_tpm, final_idx

    def unbiased_path_measure(self, positions, forces):
        velocities = (positions[:, 1:] - positions[:, :-1]) / self.timestep
        means = (
            1 - self.friction * self.timestep
        ) * velocities + self.timestep / self.m * forces[:, :-1]
        log_upm = self.log_prob(velocities[:, 1:] - means[:, :-1]).mean((1, 2, 3))
        return log_upm

    def relaxed_indicator(self, positions, target_position):
        positions = positions[:, :, self.heavy_atoms]
        target_position = target_position[:, self.heavy_atoms]
        log_ri = torch.zeros(positions.size(0), device=positions.device)
        final_idx = torch.zeros(
            positions.size(0), device=positions.device, dtype=torch.long
        )
        for i in range(positions.size(0)):
            log_ri[i], final_idx[i] = self.rbf(
                positions[i],
                target_position,
            ).max(0)
        return log_ri, final_idx

    def rbf(self, positions, target_position):
        R, t = kabsch(positions, target_position)
        positions = torch.matmul(positions, R.transpose(-2, -1)) + t
        log_ri = (
            -0.5 / self.sigma**2 * (positions - target_position).square().mean((-2, -1))
        )
        return log_ri
