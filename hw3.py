"""
CSE 8803 IUQ -- Homework 3, Problem 2
Score-based diffusion vs. conditional flow matching on a 2D toy dataset.

Both models share the same MLP backbone with sinusoidal time embeddings
and are trained with the same batch size / number of optimizer steps so
that the comparison is fair.

Outputs (in ./figs):
    data.png                     - training samples
    samples_score.png            - generated samples (score model)
    samples_flow.png             - generated samples (flow model)
    trajectories_score.png       - a handful of reverse-time SDE trajectories
    trajectories_flow.png        - a handful of ODE trajectories
    loss.png                     - training losses vs step
    summary.txt                  - timing / NFE summary table
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import make_moons


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def sample_two_moons(n: int, noise: float = 0.05, seed: int | None = None) -> torch.Tensor:
    rng = np.random.RandomState(seed) if seed is not None else None
    x, _ = make_moons(n_samples=n, noise=noise, random_state=rng)
    x = x.astype(np.float32)
    # Center and rescale roughly to unit std for stability.
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    return torch.from_numpy(x)


# ---------------------------------------------------------------------------
# Shared backbone: MLP with sinusoidal time embedding
# ---------------------------------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]; return (B, dim)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        angles = t[:, None] * freqs[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class MLP(nn.Module):
    """Small MLP used for both the score and the velocity network."""

    def __init__(self, data_dim: int = 2, hidden: int = 128, t_dim: int = 64, depth: int = 4):
        super().__init__()
        self.t_embed = SinusoidalTimeEmbedding(t_dim)
        layers: list[nn.Module] = [nn.Linear(data_dim + t_dim, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, data_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.expand(x.shape[0])
        h = torch.cat([x, self.t_embed(t)], dim=-1)
        return self.net(h)


# ---------------------------------------------------------------------------
# Score-based diffusion (VP-SDE, continuous time)
# ---------------------------------------------------------------------------
@dataclass
class VPSDE:
    beta_min: float = 0.1
    beta_max: float = 20.0

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        # int_0^t beta(s) ds = beta_min * t + 0.5 (beta_max - beta_min) t^2
        integ = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t * t
        return torch.exp(-integ)

    def marginal(self, x0: torch.Tensor, t: torch.Tensor):
        a = self.alpha_bar(t)
        mean = torch.sqrt(a)[:, None] * x0
        std = torch.sqrt(1.0 - a)
        return mean, std


def dsm_loss(model: nn.Module, sde: VPSDE, x0: torch.Tensor) -> torch.Tensor:
    """Denoising score matching loss using the VP-SDE marginal."""
    B = x0.shape[0]
    eps_t = 1e-3
    t = torch.rand(B, device=x0.device) * (1.0 - eps_t) + eps_t
    mean, std = sde.marginal(x0, t)
    noise = torch.randn_like(x0)
    xt = mean + std[:, None] * noise
    # target score = -noise / std
    score_pred = model(xt, t)
    # weighted so loss magnitude does not blow up near t=0
    loss = ((score_pred * std[:, None] + noise) ** 2).sum(dim=-1).mean()
    return loss


@torch.no_grad()
def reverse_sde_sample(
    model: nn.Module,
    sde: VPSDE,
    n_samples: int,
    n_steps: int = 500,
    device: str = "cpu",
    return_trajectory: bool = False,
):
    """Euler-Maruyama integration of the reverse-time VP-SDE."""
    x = torch.randn(n_samples, 2, device=device)
    t_grid = torch.linspace(1.0, 1e-3, n_steps + 1, device=device)
    traj = [x.clone().cpu()] if return_trajectory else None
    for i in range(n_steps):
        t = t_grid[i]
        t_next = t_grid[i + 1]
        dt = t_next - t  # negative
        beta_t = sde.beta(t.unsqueeze(0))
        score = model(x, t.expand(n_samples))
        drift = -0.5 * beta_t * x - beta_t * score
        diffusion = torch.sqrt(beta_t)
        noise = torch.randn_like(x) if i < n_steps - 1 else torch.zeros_like(x)
        x = x + drift * dt + diffusion * torch.sqrt(-dt) * noise
        if return_trajectory:
            traj.append(x.clone().cpu())
    if return_trajectory:
        return x, torch.stack(traj, dim=0)
    return x


# ---------------------------------------------------------------------------
# Conditional flow matching with OT path (base at t=0, data at t=1)
# ---------------------------------------------------------------------------
@dataclass
class OTPath:
    sigma_min: float = 1e-4

    def sample(self, x1: torch.Tensor, t: torch.Tensor):
        c = 1.0 - self.sigma_min
        mu = t[:, None] * x1
        sigma = (1.0 - c * t)[:, None]
        eps = torch.randn_like(x1)
        x = mu + sigma * eps
        # u_t(x|x1) = (x1 - (1-sigma_min) x) / (1 - (1-sigma_min) t)
        u = (x1 - c * x) / (1.0 - c * t)[:, None]
        return x, u


def cfm_loss(model: nn.Module, path: OTPath, x1: torch.Tensor) -> torch.Tensor:
    B = x1.shape[0]
    t = torch.rand(B, device=x1.device) * (1.0 - 2e-3) + 1e-3
    x, u = path.sample(x1, t)
    v = model(x, t)
    return ((v - u) ** 2).sum(dim=-1).mean()


@torch.no_grad()
def flow_sample(
    model: nn.Module,
    n_samples: int,
    n_steps: int = 100,
    device: str = "cpu",
    return_trajectory: bool = False,
):
    """Fixed-step RK4 integration of dx/dt = v_theta(x, t) from t=0 to t=1."""
    x = torch.randn(n_samples, 2, device=device)
    ts = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    traj = [x.clone().cpu()] if return_trajectory else None
    for i in range(n_steps):
        t0 = ts[i]
        t1 = ts[i + 1]
        dt = (t1 - t0).item()
        k1 = model(x, t0.expand(n_samples))
        k2 = model(x + 0.5 * dt * k1, (t0 + 0.5 * dt).expand(n_samples))
        k3 = model(x + 0.5 * dt * k2, (t0 + 0.5 * dt).expand(n_samples))
        k4 = model(x + dt * k3, t1.expand(n_samples))
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if return_trajectory:
            traj.append(x.clone().cpu())
    if return_trajectory:
        return x, torch.stack(traj, dim=0)
    return x


# ---------------------------------------------------------------------------
# Training loop shared by both methods
# ---------------------------------------------------------------------------
def train(
    model: nn.Module,
    loss_fn,
    data: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    device: str,
) -> tuple[list[float], float]:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []
    n = data.shape[0]
    data = data.to(device)
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=device)
        x = data[idx]
        loss = loss_fn(model, x)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(loss.item())
        if (step + 1) % max(1, steps // 10) == 0:
            print(f"  step {step+1:5d}/{steps}  loss={loss.item():.4f}")
    return losses, time.time() - t0


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def scatter(ax, x, title, lim=3.0):
    ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title)


def plot_trajectories(ax, traj: torch.Tensor, title: str, n_traj: int = 30, lim: float = 3.0):
    # traj: (T, N, 2)
    traj = traj.numpy()
    T, N, _ = traj.shape
    idx = np.linspace(0, N - 1, n_traj).astype(int)
    for i in idx:
        ax.plot(traj[:, i, 0], traj[:, i, 1], "-", lw=0.6, alpha=0.6)
    ax.scatter(traj[0, idx, 0], traj[0, idx, 1], s=8, c="tab:blue", label="start")
    ax.scatter(traj[-1, idx, 0], traj[-1, idx, 1], s=10, c="tab:red", label="end")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-data", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--sde-steps", type=int, default=500)
    parser.add_argument("--ode-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=str, default="figs")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.outdir, exist_ok=True)

    # --- data ---
    data = sample_two_moons(args.n_data, noise=0.05, seed=args.seed)
    fig, ax = plt.subplots(figsize=(4, 4))
    scatter(ax, data.numpy(), "Two moons (train)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "data.png"), dpi=150)
    plt.close(fig)

    # --- build matched-size networks ---
    score_net = MLP(hidden=args.hidden, depth=args.depth).to(device)
    flow_net = MLP(hidden=args.hidden, depth=args.depth).to(device)
    n_params = sum(p.numel() for p in score_net.parameters())
    print(f"Each network has {n_params} parameters")

    sde = VPSDE()
    path = OTPath(sigma_min=1e-4)

    # --- train both with matched budget ---
    print("\n[Training score-based diffusion]")
    score_losses, score_train_time = train(
        score_net,
        lambda m, x: dsm_loss(m, sde, x),
        data,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    print(f"  trained in {score_train_time:.1f}s")

    print("\n[Training conditional flow matching]")
    flow_losses, flow_train_time = train(
        flow_net,
        lambda m, x: cfm_loss(m, path, x),
        data,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
    )
    print(f"  trained in {flow_train_time:.1f}s")

    # --- loss curves ---
    fig, ax = plt.subplots(figsize=(5, 3.5))
    window = max(1, args.steps // 200)

    def smooth(v):
        v = np.asarray(v)
        k = np.ones(window) / window
        return np.convolve(v, k, mode="valid")

    ax.plot(smooth(score_losses), label="score (DSM)")
    ax.plot(smooth(flow_losses), label="flow matching (CFM)")
    ax.set_xlabel("step (smoothed)")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "loss.png"), dpi=150)
    plt.close(fig)

    # --- generate samples & trajectories ---
    n_gen = 4000
    score_net.eval()
    flow_net.eval()

    t0 = time.time()
    x_score, traj_score = reverse_sde_sample(
        score_net, sde, n_gen, n_steps=args.sde_steps, device=device, return_trajectory=True
    )
    score_gen_time = time.time() - t0
    score_nfe = args.sde_steps  # 1 function eval per step

    t0 = time.time()
    x_flow, traj_flow = flow_sample(
        flow_net, n_gen, n_steps=args.ode_steps, device=device, return_trajectory=True
    )
    flow_gen_time = time.time() - t0
    flow_nfe = 4 * args.ode_steps  # RK4

    # --- sample plots ---
    fig, ax = plt.subplots(figsize=(4, 4))
    scatter(ax, x_score.cpu().numpy(), "Score diffusion samples")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "samples_score.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 4))
    scatter(ax, x_flow.cpu().numpy(), "Flow matching samples")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "samples_flow.png"), dpi=150)
    plt.close(fig)

    # --- trajectories ---
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    plot_trajectories(ax, traj_score, "Score: reverse-SDE trajectories")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "trajectories_score.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    plot_trajectories(ax, traj_flow, "Flow: ODE trajectories")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "trajectories_flow.png"), dpi=150)
    plt.close(fig)

    # --- side-by-side summary ---
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    scatter(axes[0], data.numpy(), "data")
    scatter(axes[1], x_score.cpu().numpy(), "score samples")
    scatter(axes[2], x_flow.cpu().numpy(), "flow samples")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "compare.png"), dpi=150)
    plt.close(fig)

    # --- summary table ---
    lines = [
        "Summary (2D two-moons, same MLP backbone, same training budget)",
        "-" * 70,
        f"{'method':30s} {'params':>10s} {'train s':>10s} {'gen s':>10s} {'NFE':>6s}",
        f"{'score-based (VP-SDE + DSM)':30s} {n_params:>10d} {score_train_time:>10.2f} {score_gen_time:>10.3f} {score_nfe:>6d}",
        f"{'flow matching (OT + RK4)':30s} {n_params:>10d} {flow_train_time:>10.2f} {flow_gen_time:>10.3f} {flow_nfe:>6d}",
        "",
        f"SDE integration steps: {args.sde_steps}",
        f"ODE integration steps: {args.ode_steps} (RK4 => 4 NFE/step)",
        f"Training steps: {args.steps}, batch size: {args.batch_size}",
    ]
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(args.outdir, "summary.txt"), "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
