"""Certify a controller on the docking problem and print one JSON line.

    python -m crdv.run_cert --config configs/docking.yaml --controller lqr
    python -m crdv.run_cert --config configs/docking.yaml --controller neural --checkpoint checkpoints/neural.pt
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from .lqr import LinearPolicy, dlqr
from .setup import build, load
from .verify import bisect, verify_level
from .volume import certified_fraction


def policy_for(args, prob):
    if args.controller == "lqr":
        K = prob.K
        if args.r is not None:
            q = prob.cfg["lqr"]
            Qx = torch.diag(torch.tensor([q["q_pos"]] * 2 + [q["q_vel"]] * 2, dtype=torch.float64))
            K = dlqr(prob.plant.Ad, prob.plant.Bd, Qx, args.r * torch.eye(2, dtype=torch.float64))
        return LinearPolicy(K).double(), {"r": args.r or prob.cfg["lqr"]["r"]}
    from .models import load_controller
    return load_controller(args.checkpoint).double(), {"checkpoint": args.checkpoint}


def rho_box(prob) -> float:
    """Largest level whose ellipsoid bounding box fits in B (symmetric part)."""
    hw = torch.minimum(-prob.lo, prob.hi)
    return float((hw ** 2 / torch.linalg.inv(prob.P).diagonal()).min())


def max_V(prob, n: int = 1_000_000) -> float:
    g = torch.Generator().manual_seed(0)
    x = prob.lo + (prob.hi - prob.lo) * torch.rand(n, 4, generator=g, dtype=torch.float64)
    x = x[prob.corridor.contains(x)]
    return float(prob.V(x).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/docking.yaml")
    ap.add_argument("--controller", choices=["lqr", "neural"], default="lqr")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--r", type=float, default=None, help="LQR control weight override")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--max-boxes", type=int, default=5_000_000)
    ap.add_argument("--rho-hi", type=float, default=None,
                    help="default: max of V over B ∩ C (sampled; only the search start)")
    ap.add_argument("--rho-lo", type=float, default=0.0, help="resume: known verified level")
    args = ap.parse_args()
    torch.manual_seed(0)
    prob = build(load(args.config))
    pol, meta = policy_for(args, prob)
    rb = rho_box(prob)
    hi = args.rho_hi if args.rho_hi is not None else max_V(prob)
    t0 = time.time()
    fn = lambda rho: verify_level(prob.plant, pol, prob.V, prob.A, prob.P, prob.Q, prob.corridor,
                                  prob.lo, prob.hi, prob.delta, rho, prob.kappa,
                                  max_boxes=args.max_boxes, timeout=args.timeout)
    best, hist = bisect(fn, hi, args.iters, rho_lo=args.rho_lo, try_top=args.rho_lo == 0,
                        log=lambda s: print(s, flush=True))
    frac, ci = certified_fraction(prob, best) if best > 0 else (0.0, (0.0, 0.0))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    print(json.dumps({"controller": args.controller, **meta, "rho": best, "rho_box": rb,
                      "volume_fraction": frac, "ci95": ci, "config": args.config,
                      "commit": commit, "seconds": round(time.time() - t0, 1),
                      "attempts": [(h.rho, h.status, h.boxes, round(h.seconds, 1)) for h in hist]}))


if __name__ == "__main__":
    main()
