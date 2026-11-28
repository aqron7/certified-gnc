"""Train a corridor-aware neural docking controller against the fixed LQR certificate.

    python -m crdv.train --config configs/docking.yaml --out checkpoints/neural.pt

The certificate shape (V = x^T P x from the LQR closed loop, corridor, box, E, W) is identical to
the one the LQR baseline is certified with. Only the policy is learned. Loss: hinge violations of
every certificate condition at every disturbance vertex, on samples of S_rho (uniform plus PGD),
with rho grown geometrically whenever the sampled violation rate is below a threshold.
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import torch

from .models import NeuralController, save_controller
from .setup import build, load


def violation_terms(prob, pi, x, rho, margins):
    """Per-sample hinge violations (N,), normalised. x must be float32 tensors on CPU."""
    plant = prob.plant
    f = lambda t: t.to(x.dtype)
    Ad, Bd, A, P, G, h = f(plant.Ad), f(plant.Bd), f(prob.A), f(prob.P), f(prob.corridor.G), f(prob.corridor.h)
    lo, hi, delta, qd = f(prob.lo), f(prob.hi), f(prob.delta), f(prob.Q.diagonal())
    scale = (hi - lo) / 2
    u = pi(x)
    a = plant.saturate(u)
    base = x @ Ad.T + a @ Bd.T
    ax = x @ A.T
    v = ((x @ P) * x).sum(-1)
    xqx = (x * x * qd).sum(-1)
    inE = (x.abs() <= delta).all(1)
    tot = torch.zeros(x.shape[0], dtype=x.dtype)
    for w in plant.w_vertices().to(x.dtype):
        xn = base + w @ Bd.T
        n = xn - ax
        pn = n @ P
        D = 2 * (ax * pn).sum(-1) + (n * pn).sum(-1) + prob.kappa * v
        dec = torch.relu(D - xqx + margins["dec"] * xqx) / (xqx + 1e-6)
        vn = ((xn @ P) * xn).sum(-1)
        term = torch.relu(vn - rho * (1 - margins["term"])) / rho
        corr = torch.relu(xn @ G.T - h + margins["corr"]).sum(-1) / h[0]
        box = (torch.relu(xn - hi + margins["box"] * scale)
               + torch.relu(lo - xn + margins["box"] * scale)).div(scale).sum(-1)
        tot = tot + torch.where(inE, term, dec) + corr + box
    return tot


def sample_set(prob, n, rho, gen):
    """Uniform samples of S_rho = B ∩ C ∩ {V <= rho} by rejection from the ellipsoid bbox."""
    lo, hi = prob.lo, prob.hi
    hw = torch.sqrt(rho * torch.linalg.inv(prob.P).diagonal())
    s_lo, s_hi = torch.maximum(lo, -hw), torch.minimum(hi, hw)
    out, got = [], 0
    while got < n:
        x = s_lo + (s_hi - s_lo) * torch.rand(4 * n, lo.numel(), generator=gen, dtype=torch.float64)
        x = x[(prob.V(x) <= rho) & prob.corridor.contains(x)]
        out.append(x)
        got += x.shape[0]
    return torch.cat(out)[:n].float()


def project(prob, x, rho):
    """Keep PGD points in S_rho: clamp to B, scale toward 0 into the ellipsoid; drop corridor exits."""
    lo, hi = prob.lo.float(), prob.hi.float()
    x = torch.max(torch.min(x, hi), lo)
    v = ((x @ prob.P.float()) * x).sum(-1)
    s = torch.sqrt(torch.clamp(rho / (v + 1e-12), max=1.0))
    x = x * s.unsqueeze(1)
    keep = (x @ prob.corridor.G.float().T - prob.corridor.h.float() <= 0).all(1)
    return x, keep


def pgd(prob, pi, x, rho, margins, steps, lr):
    scale = ((prob.hi - prob.lo) / 2).float()
    x = x.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        loss = violation_terms(prob, pi, x, rho, margins).sum()
        (g,) = torch.autograd.grad(loss, x)
        with torch.no_grad():
            x = x + lr * scale * g.sign()
            x, keep = project(prob, x, rho)
            x = x[keep]
    return x.detach()


def train(cfg, out, log_path, init=None):
    torch.manual_seed(cfg["train"]["seed"])
    gen = torch.Generator().manual_seed(cfg["train"]["seed"])
    tc = cfg["train"]
    prob = build(cfg)
    scale = (prob.hi - prob.lo) / 2
    pi = NeuralController(prob.K, scale, cfg["u_max"], tc["hidden"])
    if init is not None:
        ck = torch.load(init, weights_only=False)
        pi.load_state_dict(ck["state"])
    opt = torch.optim.Adam(pi.parameters(), lr=tc["lr"])
    rho = tc["rho_start"]
    margins = tc["margins"]
    replay = torch.zeros(0, 4)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["step", "rho", "loss", "frac_violating"])
        for step in range(tc["steps"]):
            xu = sample_set(prob, tc["batch"], rho, gen)
            if step % tc["pgd_every"] == 0:
                xa = pgd(prob, pi, xu[: tc["pgd_points"]], rho, margins, tc["pgd_steps"], tc["pgd_lr"])
                replay = torch.cat([replay, xa])[-tc["replay"]:]
            x = torch.cat([xu, replay])
            viol = violation_terms(prob, pi, x, rho, margins)
            loss = viol.mean() + tc["w_reg"] * sum((p ** 2).sum() for p in pi.net.parameters())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % tc["check_every"] == 0:
                with torch.no_grad():
                    xc = sample_set(prob, tc["check_points"], rho, gen)
                    m0 = {k: 0.0 for k in margins}
                    frac = float((violation_terms(prob, pi, xc, rho, m0) > 0).float().mean())
                wr.writerow([step, rho, loss.item(), frac])
                fh.flush()
                print(f"step {step} rho {rho:.4g} loss {loss.item():.3e} viol {frac:.2e}", flush=True)
                if frac <= tc["grow_tol"] and rho < tc["rho_max"]:
                    rho = min(rho * tc["grow"], tc["rho_max"])
                    replay = replay[:0]
            if step % 1000 == 0:
                save_controller(out, pi, {"rho_train": rho, "cfg": cfg, "step": step})
    save_controller(out, pi, {"rho_train": rho, "cfg": cfg, "step": tc["steps"]})
    return pi, rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/docking.yaml")
    ap.add_argument("--out", default="checkpoints/neural.pt")
    ap.add_argument("--log", default="runs/train.csv")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--init", default=None, help="start from this checkpoint")
    ap.add_argument("--rho-start", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    args = ap.parse_args()
    cfg = load(args.config)
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    for k in ["rho_start", "lr"]:
        if getattr(args, k) is not None:
            cfg["train"][k] = getattr(args, k)
    torch.set_default_dtype(torch.float32)
    train(cfg, args.out, args.log, init=args.init)


if __name__ == "__main__":
    main()
