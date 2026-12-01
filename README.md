# Stochastic Control Policies for Robust Molecular Transition Path Sampling

Official code for the paper [Stochastic Control Policies for Robust Molecular Transition Path Sampling](https://arxiv.org/abs/2608.13800).

We learn **stochastic control policies** for transition path sampling: instead of a
deterministic bias force, the policy defines a distribution over forces, which improves
exploration and makes training more robust to random initialisation.
The two policies in the paper are both included; choose between them with `--method`:

| `--method` | Name | Policy | Regulariser |
|---|---|---|---|
| `fs` | **FS-TPS** (force-distribution TPS) | Network outputs mean and log-std of a Gaussian over the bias force; force = mean + eps·std | Entropy bonus, `-entropy_coef · (T/300) · H` |
| `las` | **LaS-TPS** (latent-space TPS) | Variational information bottleneck: encoder → `q(z|x)`, sample `z`, decoder → bias force | `beta · KL(q(z|x) ‖ N(0, I))` |

Both are trained with a trajectory-balance objective (as in
[Seong et al., ICLR 2025](https://arxiv.org/abs/2405.19961)) plus the regulariser.

## Installation
```
conda env create -f environment.yml
conda activate stochastic-tps
```

## Usage
Run everything from the repository root.

**Training** (outputs go to `results/<date>/`)
```
bash scripts/train/fs_tps.sh  [SEED] [SAVE_POLICY]
bash scripts/train/las_tps.sh [SEED] [SAVE_POLICY]
bash scripts/train/seeds.sh {fs|las} [SAVE_POLICY]   # all seeds, sequentially
```

**Sampling** (64 paths into `sample/<method>_tps_<seed>/aldp/force/positions/`)
```
bash scripts/sample/fs_tps.sh  [SEED]
bash scripts/sample/las_tps.sh [SEED]
```

**Evaluation** (RMSD, THP, ETS and `paths.png`)
```
bash scripts/eval/aldp.sh sample/las_tps_72831
```

## Main options

| Option | Default | Applies to | Meaning |
|---|---|---|---|
| `--method` | (required) | all | `fs` = FS-TPS, `las` = LaS-TPS |
| `--save_policy` | `rmsd` | train | Which policy is written to `policy.pt`: lowest `rmsd`, lowest `ets`, or lowest `weighted_ets` = (THP/100)·ETS. `weighted_ets` is **not allowed for aldp** (ETS > 0 there, so it rewards a low hit rate). |
| `--save_every` | 100 | train | Also save `policies/policy_rollout_<n>.pt` every n rollouts (0 disables) |
| `--biased_samples` | 0 | train | Paths per batch drawn from the lowest-RMSD part of the replay buffer (0 = uniform replay) |
| `--low_pool_pct` | 0.3 | train | Fraction of the buffer that forms the low-RMSD pool |
| `--entropy_coef` | 1e-8 | fs | Entropy-bonus weight at 300 K |
| `--latent_dim` | 10 | las | Latent dimension |
| `--beta` | 1e-4 | las | KL weight |

Checkpoints from the original FS-TPS and LaS-TPS repositories load directly
(the parameter names and network sizes are unchanged).

```

## Citation
If you use this code, please cite our paper:
```bibtex
@article{liu2026stochastic,
  title={Stochastic Control Policies for Robust Molecular Transition Path Sampling},
  author={Liu, Jingqian and Wang, Yu-Hsiang and Qu, Yanru and Liu, Ge},
  journal={arXiv preprint arXiv:2608.13800},
  year={2026}
}
```

We also build on the trajectory-balance training of:
```bibtex
@article{seong2024transition,
  title={Transition Path Sampling with Improved Off-Policy Training of Diffusion Path Samplers},
  author={Seong, Kiyoung and Park, Seonghyun and Kim, Seonghwan and Kim, Woo Youn and Ahn, Sungsoo},
  journal={arXiv preprint arXiv:2405.19961},
  year={2024}
}
```
