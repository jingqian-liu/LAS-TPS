import os
import argparse

import torch

from dynamics.mds import MDs
from utils.args import add_common_args
from sampler import PathSampler


parser = argparse.ArgumentParser()
parser.add_argument("--model_path", type=str, required=True)
parser.add_argument("--save_dir", default="paths", type=str)
add_common_args(parser, num_samples=64)
args = parser.parse_args()


if __name__ == "__main__":
    args.training = False
    args.save_dir = f"{args.save_dir}/{args.molecule}/{args.bias}"
    os.makedirs(f"{args.save_dir}/positions", exist_ok=True)
    mds = MDs(args)
    agent = PathSampler(args, mds)
    agent.policy.load_state_dict(torch.load(args.model_path, map_location=args.device))
    agent.sample(args, mds, args.temperature)

