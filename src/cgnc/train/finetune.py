"""Counterexample-guided fine-tuning (verifier in the loop).

Each round: falsify the current (pi, V) at level rho by dense sampling plus PGD; if violations
exist, add them to the replay buffer with high weight and train; stop when a round finds none.
The formal certificate is then produced by cgnc.verify.run_neural (this script never claims one).

    python -m cgnc.train.finetune --checkpoint checkpoints/lqrprior.pt --rho 0.5 --rounds 20
"""
from __future__ import annotations

import argparse

import torch

from cgnc.train.loss import certificate_loss, violation
from cgnc.train.sampler import Sampler
from cgnc.train.train import build


def falsify(plant, pi, V, sampler, delta, rho, kappa, n=500_000, pgd_starts=20_000):
    with torch.no_grad():
        x = sampler.uniform(n)
        bad = x[violation(plant, pi, V, x, sampler.lo, sampler.hi, delta, rho=rho, kappa=kappa) > 0]
    xp = sampler.pgd(plant, pi, V, sampler.uniform(pgd_starts), delta, steps=20, rho=rho,
                     kappa=kappa)
    with torch.no_grad():
        badp = xp[violation(plant, pi, V, xp, sampler.lo, sampler.hi, delta, rho=rho,
                            kappa=kappa) > 0]
    return torch.cat([bad, badp])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/lqrprior.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    torch.manual_seed(0)
    ck = torch.load(args.checkpoint, weights_only=False)
    cfg = ck["cfg"]
    plant, pi, V, lo, hi = build(cfg)
    pi.load_state_dict(ck["pi"])
    V.load_state_dict(ck["V"])
    kappa = cfg.get("kappa", 0.001)
    delta = ck["inner_frac"] * hi
    sampler = Sampler(lo, hi, buffer_size=200_000)
    params = list(pi.parameters())
    if cfg["lyapunov"].get("fixed_quadratic", False):
        for p_ in V.parameters():
            p_.requires_grad_(False)
    else:
        params += list(V.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    w_lin = cfg["controller"].get("w_lin", 0.0)
    for r in range(args.rounds):
        bad = falsify(plant, pi, V, sampler, delta, args.rho, kappa)
        print(f"round {r}: {bad.shape[0]} violating points at rho={args.rho}", flush=True)
        if bad.shape[0] == 0:
            break
        sampler.add(bad)
        for _ in range(args.steps):
            x = torch.cat([sampler.uniform(2048), sampler.replay(2048)])
            xt = sampler.uniform(1024, ck["scale"])
            loss, _ = certificate_loss(plant, pi, V, x, xt, lo, hi, delta, rho=args.rho,
                                       kappa=kappa, margin=2e-3, w_roa=0.1)
            if w_lin > 0:
                loss = loss + w_lin * (pi.residual_jacobian_at_zero() ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save({**ck, "pi": pi.state_dict(), "V": V.state_dict(), "rho_train": args.rho},
                   args.out or args.checkpoint.replace(".pt", "_ft.pt"))
    torch.save({**ck, "pi": pi.state_dict(), "V": V.state_dict(), "rho_train": args.rho},
               args.out or args.checkpoint.replace(".pt", "_ft.pt"))


if __name__ == "__main__":
    main()
