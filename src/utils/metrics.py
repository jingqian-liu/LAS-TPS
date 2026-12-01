import torch
import numpy as np

from .utils import kabsch, aldp_diff


class Metric:
    def __init__(self, args, mds):
        if args.molecule != "aldp":
            raise NotImplementedError(f"Metrics are only implemented for aldp, got {args.molecule}")
        self.device = args.device
        self.save_dir = args.save_dir
        self.num_samples = args.num_samples
        self.heavy_atoms = mds.heavy_atoms
        self.energy_function = mds.energy_function
        self.target_position = mds.target_position

    def __call__(self):
        positions, potentials = [], []
        for i in range(self.num_samples):
            position = np.load(f"{self.save_dir}/positions/{i}.npy").astype(np.float32)
            _, potential = self.energy_function(position)
            positions.append(torch.from_numpy(position).to(self.device))
            potentials.append(torch.from_numpy(potential).to(self.device))
        final_position = torch.stack([position[-1] for position in positions])
        rmsd, rmsd_std = self.rmsd(
            final_position[:, self.heavy_atoms],
            self.target_position[:, self.heavy_atoms],
        )
        thp, hit = self.thp(final_position, self.target_position)
        ets, ets_std = self.ets(hit, potentials)
        return {
            "rmsd": 10 * rmsd,
            "thp": 100 * thp,
            "ets": ets,
            "rmsd_std": 10 * rmsd_std,
            "ets_std": ets_std,
        }

    def rmsd(self, position, target_position):
        R, t = kabsch(position, target_position)
        position = torch.matmul(position, R.transpose(-2, -1)) + t
        rmsd = (position - target_position).square().sum(-1).mean(-1).sqrt()
        return rmsd.mean().item(), rmsd.std().item()

    def thp(self, position, target_position):
        psi_diff, phi_diff = aldp_diff(position, target_position)
        hit = (psi_diff.square() + phi_diff.square() < 0.75 ** 2).squeeze()
        thp = hit.sum().float() / len(hit)
        return thp.item(), hit

    def ets(self, hit, potentials):
        etss = [potentials[i].max(0)[0] for i, h in enumerate(hit) if h]
        if len(etss) == 0:
            return None, None
        etss = torch.tensor(etss)
        return etss.mean().item(), etss.std().item()
