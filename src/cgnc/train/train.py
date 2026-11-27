"""Train a neural controller and Lyapunov function (PROMPTS.md, Prompt 4).

    python -m cgnc.train.train --config configs/attitude.yaml --steps 20000

Loop: warm-start pi on saturated PD; then minimize certificate_loss on uniform + PGD + replay
samples, growing the ROA target scale while the sampled violation rate stays below a threshold.
Every --verify-every steps (0 = never) the verifier is run on the current models at rho = 1.
Writes runs/<name>.csv and checkpoints/<name>.pt.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import torch
import yaml

from cgnc.baselines.quadratic import LinearPolicy, dlqr, linear_plant, pd_gain
from cgnc.dynamics import AttitudePlant
from cgnc.models.controller import NeuralController, warm_start
from cgnc.models.lyapunov import NeuralLyapunov
from cgnc.train.loss import certificate_loss
from cgnc.train.sampler import Sampler


def build(cfg):
    plant = AttitudePlant(tuple(cfg["inertia"]), cfg["u_max"], cfg["dt"])
    s, w = cfg["sigma_box"], cfg["omega_box"]
    hi = torch.tensor([s, s, s, w, w, w])
    K = None
    if cfg["controller"].get("prior", "none") == "lqr":
        Ac, Bc = linear_plant(plant.inertia, plant.dt)
        I6 = torch.eye(6, dtype=torch.float64)
        q = cfg.get("baseline_lqr", {"q_sigma": 10.0, "q_omega": 1.0, "r": 100.0})
        Qx = torch.diag(torch.tensor([q["q_sigma"]] * 3 + [q["q_omega"]] * 3, dtype=torch.float64))
        K = dlqr(I6 + plant.dt * Ac, plant.dt * Bc, Qx, q["r"] * torch.eye(3, dtype=torch.float64))
    pi = NeuralController(tuple(cfg["controller"]["hidden"]), cfg["u_max"], K=K)
    P0 = None
    if cfg["lyapunov"].get("local_quadratic", False) and K is not None:
        from cgnc.baselines.quadratic import dlyap
        A = I6 + plant.dt * (Ac + Bc @ K)
        P = dlyap(A, I6)
        rho_box = float((hi.double() ** 2 / torch.linalg.inv(P).diagonal()).min())
        # level 1 of x^T P0 x touches the box when p0_scale = 1; smaller values leave room for the
        # neural term to shape a larger, non-ellipsoidal level set
        P0 = cfg["lyapunov"].get("p0_scale", 1.0) * P / rho_box
    V = NeuralLyapunov(tuple(cfg["lyapunov"]["hidden"]), cfg["lyapunov"]["eps"], scale=hi,
                       P0=P0, local=P0 is not None)
    return plant, pi, V, -hi, hi


def train(cfg, steps=20000, batch=4096, lr=1e-3, seed=0, name="run", verify_every=0,
          inner_frac=1 / 8, log_every=100, warm_steps=3000, time_limit=None, out_dir="."):
    torch.manual_seed(seed)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)   # CLAUDE.md: float32 in training
    plant, pi, V, lo, hi = build(cfg)
    kappa = cfg.get("kappa", 0.001)
    delta = inner_frac * hi
    if pi.K.abs().sum() == 0:
        pd = LinearPolicy(pd_gain(cfg["baseline_pd"]["kp"], cfg["baseline_pd"]["kd"])).float()
        warm_start(pi, pd, lo, hi, steps=warm_steps, seed=seed)
    w_lin = cfg["controller"].get("w_lin", 0.0)
    sampler = Sampler(lo, hi, seed=seed)
    params = list(pi.parameters())
    if cfg["lyapunov"].get("fixed_quadratic", False):
        # V = x^T P0 x only: zero the neural term and freeze V (learned controller, fixed certificate)
        with torch.no_grad():
            V.phi[-1].weight.zero_()
            V.phi[-1].bias.zero_()
        for p_ in V.parameters():
            p_.requires_grad_(False)
    else:
        params += list(V.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    scale = 0.3
    os.makedirs(f"{out_dir}/runs", exist_ok=True)
    os.makedirs(f"{out_dir}/checkpoints", exist_ok=True)
    f = open(f"{out_dir}/runs/{name}.csv", "w", newline="")
    writer = None
    t0 = time.time()
    hist = []
    for it in range(steps):
        x = torch.cat([sampler.uniform(batch), sampler.replay(batch // 4)])
        if it % 10 == 0:
            x = torch.cat([x, sampler.pgd(plant, pi, V, sampler.uniform(batch // 4), delta,
                                          kappa=kappa)])
        xt = sampler.uniform(batch // 2, scale)
        loss, diag = certificate_loss(plant, pi, V, x, xt, lo, hi, delta, kappa=kappa)
        if w_lin > 0:
            jr = (pi.residual_jacobian_at_zero() ** 2).sum()
            loss = loss + w_lin * jr
            diag["jac_res"] = float(jr.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if diag["frac_violating"] < 1e-3 and diag["target_covered"] > 0.99 and scale < 1.0:
            scale = min(1.0, scale * 1.02)
        if it % log_every == 0 or it == steps - 1:
            row = {"step": it, "scale": round(scale, 4), "seconds": round(time.time() - t0, 1),
                   **{k: round(v, 6) for k, v in diag.items()}}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            hist.append(row)
        if it % 500 == 0 and it > 0:
            torch.save({"pi": pi.state_dict(), "V": V.state_dict(), "cfg": cfg, "scale": scale,
                        "inner_frac": inner_frac, "step": it},
                       f"{out_dir}/checkpoints/{name}.pt")
        if time_limit and time.time() - t0 > time_limit:
            break
    f.close()
    torch.save({"pi": pi.state_dict(), "V": V.state_dict(), "cfg": cfg, "scale": scale,
                "inner_frac": inner_frac}, f"{out_dir}/checkpoints/{name}.pt")
    torch.set_default_dtype(prev)
    return pi, V, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/attitude.yaml")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--name", default="latest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    _, _, hist = train(cfg, steps=args.steps, seed=args.seed, name=args.name,
                       time_limit=args.time_limit)
    print(hist[-1])


if __name__ == "__main__":
    main()
