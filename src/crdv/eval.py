"""Rollouts and figures (empirical sanity checks only; certified numbers come from verify.py).

    python -m crdv.eval --rho-lqr R1 --rho-neural R2 --checkpoint checkpoints/neural.pt
"""
from __future__ import annotations

import argparse
import json

import torch

from .lqr import LinearPolicy
from .models import load_controller
from .setup import build, load
from .train import sample_set


def adversarial_w(prob, x):
    """Bang-bang disturbance pushing outward in the corridor and toward the port."""
    k = prob.cfg["corridor"]["lookahead"]
    wx = prob.plant.w_max * torch.sign(x[:, 0] + k * x[:, 2] + 1e-12)
    wy = -prob.plant.w_max * torch.ones_like(wx)
    return torch.stack([wx, wy], 1)


def random_vertex_w(prob, x, gen):
    s = torch.randint(0, 2, x.shape[:1] + (2,), generator=gen).to(x.dtype) * 2 - 1
    return prob.plant.w_max * s


def rollout_metrics(prob, pol, x0, steps, mode, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = x0.clone()
    n = x.shape[0]
    left_corr = torch.zeros(n, dtype=torch.bool)
    left_box = torch.zeros(n, dtype=torch.bool)
    t_E = torch.full((n,), float("nan"), dtype=torch.float64)
    dv = torch.zeros(n, dtype=torch.float64)
    traj = [x]
    with torch.no_grad():
        for t in range(steps):
            u = prob.plant.saturate(pol(x))
            w = adversarial_w(prob, x) if mode == "adversarial" else random_vertex_w(prob, x, gen)
            x = prob.plant.step(x, u, w)
            dv += u.abs().sum(1) * prob.plant.dt
            left_corr |= ~prob.corridor.contains(x)
            left_box |= ((x < prob.lo) | (x > prob.hi)).any(1)
            inE = (x.abs() <= prob.delta).all(1)
            t_E = torch.where(torch.isnan(t_E) & inE, torch.full_like(t_E, (t + 1) * prob.plant.dt), t_E)
            traj.append(x)
    reached = ~torch.isnan(t_E)
    return {
        "n": n,
        "corridor_violations": float(left_corr.double().mean()),
        "box_exits": float(left_box.double().mean()),
        "reached_E": float(reached.double().mean()),
        "time_to_E_median_s": float(t_E[reached].median()) if reached.any() else None,
        "delta_v_mean_mps": float(dv.mean()),
    }, torch.stack(traj)


def plot(prob, sets, trajs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 7))
    px = np.linspace(float(prob.lo[0]), float(prob.hi[0]), 400)
    py = np.linspace(float(prob.lo[1]), float(prob.hi[1]), 600)
    X, Y = np.meshgrid(px, py)
    pts = torch.tensor(np.stack([X.ravel(), Y.ravel(), 0 * X.ravel(), 0 * X.ravel()], 1))
    inC = prob.corridor.contains(pts).numpy().reshape(X.shape)
    ax.contourf(X, Y, inC, levels=[0.5, 1.5], colors=["0.92"])
    ax.contour(X, Y, inC, levels=[0.5], colors=["0.5"], linewidths=1)
    v = prob.V(pts).numpy().reshape(X.shape)
    for k, (name, rho) in enumerate(sets):
        m = ((v <= rho) & inC).astype(float)
        ax.contour(X, Y, m, levels=[0.5], colors=[f"C{k}"], linewidths=2)
        ax.plot([], [], color=f"C{k}", lw=2, label=f"{name}: certified set (rho={rho:.3g})")
    for k, (name, tr) in enumerate(trajs):
        for i in range(min(tr.shape[1], 12)):
            ax.plot(tr[:, i, 0], tr[:, i, 1], color=f"C{k}", lw=0.6, alpha=0.6)
    ax.plot([], [], color="0.5", lw=1, label="corridor (v = 0 slice)")
    ax.set_xlabel("px, radial [m]")
    ax.set_ylabel("py, along-track [m]")
    ax.set_title("Certified robust docking sets, v = 0 slice")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/docking.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/neural.pt")
    ap.add_argument("--rho-lqr", type=float, required=True)
    ap.add_argument("--rho-neural", type=float, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    torch.manual_seed(0)
    prob = build(load(args.config))
    pols = {"LQR": LinearPolicy(prob.K).double(), "neural": load_controller(args.checkpoint).double()}
    rhos = {"LQR": args.rho_lqr, "neural": args.rho_neural}
    gen = torch.Generator().manual_seed(0)
    starts = {name: sample_set(prob, args.n, rho, gen).double() for name, rho in rhos.items()}
    lo, hi = prob.lo, prob.hi
    xb = lo + (hi - lo) * torch.rand(20 * args.n, 4, generator=gen, dtype=torch.float64)
    starts["B ∩ C"] = xb[prob.corridor.contains(xb)][: args.n]
    table, trajs = {}, []
    for pname, pol in pols.items():
        for sname, x0 in starts.items():
            for mode in ["adversarial", "random"]:
                m, tr = rollout_metrics(prob, pol, x0, args.steps, mode)
                table[f"{pname} | start: {sname} set | w: {mode}"] = m
                if sname == pname and mode == "adversarial":
                    trajs.append((pname, tr.numpy()))
    json.dump(table, open("results/rollouts.json", "w"), indent=2)
    plot(prob, [("LQR", args.rho_lqr), ("LQR + neural", args.rho_neural)], trajs,
         "results/docking_sets.png")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
