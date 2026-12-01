"""Command-line options shared by train.py and sample.py."""

METHODS = {
    "fs": "FS-TPS: Gaussian distribution over the bias force + entropy bonus",
    "las": "LaS-TPS: variational information bottleneck (latent z -> bias force) + KL penalty",
}
MOLECULES = ["aldp"]


def add_common_args(parser, num_samples):
    # System
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--molecule", default="aldp", choices=MOLECULES)

    # Method / policy
    parser.add_argument(
        "--method",
        required=True,
        choices=list(METHODS),
        help="; ".join(f"{k} = {v}" for k, v in METHODS.items()),
    )
    parser.add_argument("--bias", default="force", choices=["force", "scale"])
    # FS-TPS
    parser.add_argument(
        "--entropy_coef",
        default=1e-8,
        type=float,
        help="[fs] Entropy bonus weight at 300 K (scaled linearly with the rollout temperature).",
    )
    # LaS-TPS
    parser.add_argument("--latent_dim", default=10, type=int, help="[las] Latent dimension.")
    parser.add_argument("--beta", default=1e-4, type=float, help="[las] KL weight.")

    # Simulation
    parser.add_argument("--start_state", default="c5", type=str)
    parser.add_argument("--end_state", default="c7ax", type=str)
    parser.add_argument("--num_steps", default=1000, type=int)
    parser.add_argument("--timestep", default=1, type=float)
    parser.add_argument("--sigma", default=0.1, type=float)
    parser.add_argument("--num_samples", default=num_samples, type=int)
    parser.add_argument("--temperature", default=300, type=float)
    parser.add_argument("--friction", default=0.001, type=float)
    return parser
