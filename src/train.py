import os
import argparse

import torch
import wandb

from dynamics.mds import MDs
from utils.args import add_common_args
from utils.logger import Logger, SAVE_CRITERIA, FORBIDDEN_CRITERIA
from sampler import PathSampler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, required=True, help="Run name; output goes to results/<date>")
    parser.add_argument("--seed", default=2, type=int)
    parser.add_argument("--wandb", action="store_true", default=False)
    add_common_args(parser, num_samples=16)
    # Training Config
    parser.add_argument("--start_temperature", default=600, type=float)
    parser.add_argument("--end_temperature", default=300, type=float)
    parser.add_argument("--num_rollouts", default=1000, type=int)
    parser.add_argument("--trains_per_rollout", default=1000, type=int)
    parser.add_argument("--log_z_lr", default=1e-3, type=float)
    parser.add_argument("--policy_lr", default=1e-4, type=float)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--buffer_size", default=1000, type=int)
    parser.add_argument("--max_grad_norm", default=1, type=int)
    parser.add_argument("--control_variate", default="global", choices=["global", "local", "zero"])
    # Replay buffer: RMSD-biased sampling
    parser.add_argument(
        "--biased_samples",
        default=0,
        type=int,
        help="Paths per batch drawn from the lowest-RMSD pool (0 = uniform replay).",
    )
    parser.add_argument("--low_pool_pct", default=0.3, type=float, help="Size of the low-RMSD pool.")
    # Checkpointing
    parser.add_argument("--save_policy", default="rmsd", choices=SAVE_CRITERIA,
                        help="Criterion for policy.pt: lowest RMSD, lowest ETS, or lowest (THP/100)*ETS.")
    parser.add_argument("--save_every", default=100, type=int,
                        help="Also save policies/policy_rollout_<n>.pt every n rollouts (0 disables).")
    args = parser.parse_args()

    if args.save_policy in FORBIDDEN_CRITERIA.get(args.molecule, []):
        parser.error(f"--save_policy {args.save_policy} is not allowed for --molecule {args.molecule}")

    args.training = True
    args.save_dir = f"results/{args.date}"
    for name in ["policies", "positions"]:
        os.makedirs(f"{args.save_dir}/{name}", exist_ok=True)
    if args.wandb:
        wandb.init(project="las-tps", config=args)
    torch.manual_seed(args.seed)
    mds = MDs(args)
    logger = Logger(args, mds)
    agent = PathSampler(args, mds)
    temperatures = torch.linspace(
        args.start_temperature, args.end_temperature, args.num_rollouts
    )
    for rollout in range(args.num_rollouts):
        agent.sample(args, mds, temperatures[rollout])
        losses = agent.train(args, mds, temperatures[rollout])
        logger(losses, rollout, agent.policy)


if __name__ == "__main__":
    main()
