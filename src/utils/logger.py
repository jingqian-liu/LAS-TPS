import logging
import sys

import torch
import wandb

from .metrics import Metric

# Criteria for choosing which policy is written to policy.pt (lower is better).
SAVE_CRITERIA = ["rmsd", "ets", "weighted_ets"]
# weighted_ets = (THP / 100) * ETS rewards a low hit rate whenever ETS > 0, as on aldp.
FORBIDDEN_CRITERIA = {"aldp": ["weighted_ets"]}


def criterion_score(criterion, metrics):
    if criterion == "rmsd":
        return metrics["rmsd"]
    if metrics["ets"] is None:  # no path hit the target
        return None
    if criterion == "ets":
        return metrics["ets"]
    if criterion == "weighted_ets":
        return metrics["thp"] / 100 * metrics["ets"]
    raise ValueError(criterion)


class Logger:
    def __init__(self, args, mds):
        self.save_dir = args.save_dir
        self.wandb = args.wandb
        self.save_policy = args.save_policy
        self.save_every = args.save_every
        self.metric = Metric(args, mds)
        self.best = float("inf")

        self.logger = logging.getLogger(f"las-tps-{args.molecule}")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        for handler in [
            logging.FileHandler(f"{self.save_dir}/training.log", mode="a"),
            logging.StreamHandler(sys.stdout),
        ]:
            handler.setLevel(logging.INFO)
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.info(f"Training {args.method} on {args.molecule}; saving to {self.save_dir}")
        self.logger.info(f"policy.pt = best {self.save_policy}")
        self.logger.info(f"Args: {vars(args)}")

    def __call__(self, losses, rollout, policy):
        metrics = self.metric()

        if self.save_every > 0 and rollout % self.save_every == 0:
            torch.save(policy.state_dict(), f"{self.save_dir}/policies/policy_rollout_{rollout}.pt")

        score = criterion_score(self.save_policy, metrics)
        if score is not None and score < self.best:
            self.best = score
            torch.save(policy.state_dict(), f"{self.save_dir}/policy.pt")

        msg = ", ".join(f"{k} = {v:.6f}" for k, v in losses.items())
        msg = f"Rollout {rollout}: {msg}, RMSD = {metrics['rmsd']:.6f}, THP = {metrics['thp']:.6f}"
        if metrics["ets"] is not None:
            msg += f", ETS = {metrics['ets']:.6f}"
        msg += f", Best {self.save_policy} = {self.best:.6f}"
        self.logger.info(msg)

        if self.wandb:
            log = dict(losses)
            log.update({k: metrics[k] for k in ["rmsd", "thp", "ets"] if metrics[k] is not None})
            wandb.log(log)
