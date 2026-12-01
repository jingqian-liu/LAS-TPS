import argparse
import torch

from utils.plot import Plot
from utils.metrics import Metric
from dynamics import dynamics


parser = argparse.ArgumentParser()

# System Config
parser.add_argument("--device", default="cuda", type=str)
parser.add_argument("--molecule", default="aldp", choices=["aldp"])
parser.add_argument("--save_dir", default="paths/aldp/force", type=str,
                    help="Directory containing positions/ written by sample.py")

# Sampling Config
parser.add_argument("--start_state", default="c5", type=str)
parser.add_argument("--end_state", default="c7ax", type=str)
parser.add_argument("--temperature", default=300, type=float)
parser.add_argument("--friction", default=0.001, type=float)
parser.add_argument("--num_samples", default=64, type=int)
parser.add_argument("--timestep", default=1, type=float)

# Plot Config
parser.add_argument("--top_k", default=None, type=int, help="Only plot the k lowest-RMSD paths.")
parser.add_argument("--plot_each_path", action="store_true", help="Also save one figure per path.")

args = parser.parse_args()


class Eval:
    def __init__(self, args):
        self.get_md_info(args)
        self.plot = Plot(args, self)
        self.metric = Metric(args, self)

    def get_md_info(self, args):
        md = getattr(dynamics, args.molecule.title())(args, args.end_state)
        self.target_position = torch.tensor(
            md.position, dtype=torch.float, device=args.device
        ).unsqueeze(0)
        md = getattr(dynamics, args.molecule.title())(args, args.start_state)
        self.start_position = torch.tensor(
            md.position, dtype=torch.float, device=args.device
        ).unsqueeze(0)
        self.heavy_atoms = md.heavy_atoms
        self.energy_function = md.energy_function

    def __call__(self):
        log = self.metric()
        ets = "n/a (no hits)" if log["ets"] is None else f"{log['ets']:.2f} ± {log['ets_std']:.2f}"
        print(f"RMSD: {log['rmsd']:.2f} ± {log['rmsd_std']:.2f}  THP: {log['thp']:.2f}  ETS: {ets}")
        self.plot()


if __name__ == "__main__":
    Eval(args)()
