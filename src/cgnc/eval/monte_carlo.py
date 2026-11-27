"""Evaluation (SPEC.md 4.6): rollouts and comparison metrics.

Certified ROA volumes come from verify/; this module only measures closed-loop behaviour:
settling time and integral of |u| from random initial conditions, and draws 2-D slices of the
certified sets.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def rollout_metrics(plant, policy, x0: torch.Tensor, steps: int = 2000, tol: float = 0.01):
    """x0: (N, 6). Returns dict with settle time (s, inf if not settled), effort, final norm."""
    x = x0.clone()
    n = x.shape[0]
    settled_at = torch.full((n,), float("inf"), dtype=x.dtype)
    effort = torch.zeros(n, dtype=x.dtype)
    for t in range(steps):
        u = plant.saturate(policy(x))
        effort += u.abs().sum(-1) * plant.dt
        x = plant.step(x, u)
        ok = (x.abs().max(-1).values < tol) & torch.isinf(settled_at)
        settled_at[ok] = (t + 1) * plant.dt
    return {"settle_time": settled_at, "effort": effort, "final_norm": x.norm(dim=-1)}


def summarize(m):
    st = m["settle_time"]
    fin = torch.isfinite(st)
    return {
        "settled_fraction": float(fin.double().mean()),
        "settle_time_median_s": float(st[fin].median()) if fin.any() else float("inf"),
        "effort_mean": float(m["effort"].mean()),
    }


def slice_grid(lo, hi, i, j, n=200):
    """Grid over coordinates (i, j) with the other coordinates at 0."""
    a = torch.linspace(float(lo[i]), float(hi[i]), n, dtype=torch.float64)
    b = torch.linspace(float(lo[j]), float(hi[j]), n, dtype=torch.float64)
    A, B = torch.meshgrid(a, b, indexing="ij")
    X = torch.zeros(n * n, lo.numel(), dtype=torch.float64)
    X[:, i] = A.reshape(-1)
    X[:, j] = B.reshape(-1)
    return A, B, X


def plot_slices(sets, lo, hi, path, pairs=((0, 3), (1, 4), (0, 1))):
    """sets: list of (label, V, rho). Draws the boundary of {V <= rho} on 2-D slices."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["sigma1", "sigma2", "sigma3", "omega1", "omega2", "omega3"]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.5))
    for ax, (i, j) in zip(axes, pairs):
        A, B, X = slice_grid(lo, hi, i, j)
        for label, V, rho in sets:
            with torch.no_grad():
                Z = V(X).reshape(A.shape)
            cs = ax.contour(A.numpy(), B.numpy(), Z.numpy(), levels=[rho])
            cs.collections[0].set_label(label) if hasattr(cs, "collections") else None
        ax.set_xlabel(names[i])
        ax.set_ylabel(names[j])
        ax.set_title(f"certified sets, slice ({names[i]}, {names[j]})")
    handles = [plt.Line2D([], [], color=f"C{k}", label=s[0]) for k, s in enumerate(sets)]
    axes[0].legend(handles=handles)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
