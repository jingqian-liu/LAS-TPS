import os

import torch
import numpy as np
import matplotlib.pyplot as plt

from .utils import compute_dihedral, kabsch

ANGLE_PSI = [6, 8, 14, 16]
ANGLE_PHI = [1, 6, 8, 14]


class Plot:
    """Ramachandran plot of sampled aldp paths on the free-energy landscape."""

    def __init__(self, args, mds):
        if args.molecule != "aldp":
            raise NotImplementedError(f"Plotting is only implemented for aldp, got {args.molecule}")
        self.device = args.device
        self.save_dir = args.save_dir
        self.num_samples = args.num_samples
        self.top_k = getattr(args, "top_k", None)
        self.plot_each_path = getattr(args, "plot_each_path", False)
        self.start_position = mds.start_position
        self.target_position = mds.target_position
        self.heavy_atoms = mds.heavy_atoms

    def __call__(self):
        positions = [
            torch.from_numpy(np.load(f"{self.save_dir}/positions/{i}.npy").astype(np.float32)).to(self.device)
            for i in range(self.num_samples)
        ]
        indices = list(range(self.num_samples))
        if self.top_k is not None:
            positions, indices = self.top_paths(positions, indices, self.top_k)
        self.paths(positions, indices)

    def top_paths(self, positions, indices, k):
        """Keep the k paths whose final frame is closest (heavy-atom RMSD) to the target."""
        final = torch.stack([p[-1] for p in positions])[:, self.heavy_atoms]
        target = self.target_position[:, self.heavy_atoms]
        R, t = kabsch(final, target)
        aligned = torch.matmul(final, R.transpose(-2, -1)) + t
        rmsd = (aligned - target).square().sum(-1).mean(-1).sqrt()
        top = torch.sort(torch.argsort(rmsd)[: min(k, len(positions))]).values.tolist()
        return [positions[i] for i in top], [indices[i] for i in top]

    def paths(self, positions, indices):
        self._prepare_background()
        cm = plt.get_cmap("gist_rainbow")
        colors = [cm(1.0 * i / len(positions)) for i in range(len(positions))]

        if self.plot_each_path:
            os.makedirs(f"{self.save_dir}/paths", exist_ok=True)
            for position, idx, color in zip(positions, indices, colors):
                fig, ax = self._new_scene()
                self._plot_path(ax, position, color)
                self._finish_scene(ax)
                ax.set_title(f"{idx}.npy", fontsize=20)
                plt.savefig(f"{self.save_dir}/paths/path_{idx}.png", dpi=300, bbox_inches="tight")
                plt.close()

        fig, ax = self._new_scene()
        for position, color in zip(positions, colors):
            self._plot_path(ax, position, color)
        self._finish_scene(ax)
        plt.savefig(f"{self.save_dir}/paths.png", dpi=300, bbox_inches="tight")
        plt.close()
        return fig

    def _prepare_background(self):
        with open("./data/aldp/landscape.dat") as f:
            lines = f.readlines()
        dims = [90, 90]
        locations = torch.zeros((dims[0], dims[1], 2))
        data = torch.zeros((dims[0], dims[1]))
        for i, line in enumerate(lines[1:]):
            vals = [y for y in line[0:-1].split(" ") if y != ""]
            locations[i // 90, i % 90, :] = torch.tensor([float(vals[0]), float(vals[1])])
            data[i // 90, i % 90] = float(vals[-1])
        self.bg_xs = np.arange(-np.pi, np.pi + 0.1, 0.1)
        self.bg_ys = np.arange(-np.pi, np.pi + 0.1, 0.1)
        x, y = np.meshgrid(self.bg_xs, self.bg_ys)
        inp = torch.tensor(np.array([x, y])).view(2, -1).T
        loc = locations.view(-1, 2)
        index = torch.cdist(inp, loc.double(), p=2).argmin(dim=1)
        a = torch.div(index, locations.shape[0], rounding_mode="trunc")
        b = index % locations.shape[0]
        self.bg_z = data[a, b].view(y.shape[0], y.shape[1])

        def dihedral(pos, angle):
            return compute_dihedral(pos[:, angle, :]).detach().cpu().numpy()

        self.start_psi = dihedral(self.start_position, ANGLE_PSI)
        self.start_phi = dihedral(self.start_position, ANGLE_PHI)
        self.target_psi = dihedral(self.target_position, ANGLE_PSI)
        self.target_phi = dihedral(self.target_position, ANGLE_PHI)

    def _new_scene(self):
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111)
        plt.xlim([-np.pi, np.pi])
        plt.ylim([-np.pi, np.pi])
        plt.contourf(self.bg_xs, self.bg_ys, self.bg_z, levels=100, zorder=0)
        return fig, ax

    def _plot_path(self, ax, position, color):
        psi = compute_dihedral(position[:, ANGLE_PSI, :]).detach().cpu().numpy()
        phi = compute_dihedral(position[:, ANGLE_PHI, :]).detach().cpu().numpy()
        ax.plot(phi, psi, marker="o", linestyle="None", markersize=2, alpha=1.0, color=color)

    def _finish_scene(self, ax):
        zorder, circle_size, saddle_size = 32, 1200, 2400
        ax.scatter([-0.035, -0.017], [1.605, -0.535], edgecolors="black", c="w",
                   zorder=zorder, s=saddle_size, marker="*")
        ax.scatter(self.start_phi, self.start_psi, edgecolors="black", c="w",
                   zorder=zorder, s=circle_size)
        ax.scatter(self.target_phi, self.target_psi, edgecolors="w", c="w",
                   zorder=zorder, s=circle_size)
        plt.xlabel("Φ", fontsize=35, fontweight="medium")
        plt.ylabel("Ψ", fontsize=35, fontweight="medium")
        plt.tick_params(left=False, right=False, labelleft=False, labelbottom=False, bottom=False)
        plt.tight_layout()
