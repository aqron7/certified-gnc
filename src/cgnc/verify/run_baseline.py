"""Certify a classical baseline: linear-feedback policy + quadratic Lyapunov function from the
linearized closed loop, certified on the full nonlinear saturated discrete system.

    python -m cgnc.verify.run_baseline --controller pd --config configs/attitude.yaml

Why not the textbook PD Lyapunov function V = 1/2 w^T J w + 2 kp ln(1 + |sigma|^2)? Its time
derivative is -kd |w|^2, which vanishes on {w = 0}; stability follows from LaSalle, not from
strict decrease, and in discrete time V even increases for one step there. It cannot carry a
strict decrease certificate (the verifier finds counterexamples at every level).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch
import yaml

from cgnc.baselines.quadratic import LinearPolicy, QuadraticV, dlqr, dlyap, linear_plant, pd_gain
from cgnc.dynamics import AttitudePlant
from cgnc.verify.crown import ClosedLoop, bounding_halfwidth_quadratic, verify_level


def box(cfg):
    s, w = cfg["sigma_box"], cfg["omega_box"]
    hi = torch.tensor([s, s, s, w, w, w], dtype=torch.float64)
    return -hi, hi


def certified_volume_fraction(V, rho, lo, hi, n=1_000_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    xs = lo + (hi - lo) * torch.rand(n, lo.numel(), generator=g, dtype=torch.float64)
    with torch.no_grad():
        frac = (V(xs) <= rho).double().mean().item()
    se = (frac * (1 - frac) / n) ** 0.5
    return frac, 1.96 * se


def ellipsoid_volume_fraction(P, rho, lo, hi):
    """Exact volume of {x^T P x <= rho} over the box volume (valid when it lies inside the box)."""
    import math
    vol = math.pi ** 3 / 6 * rho ** 3 / math.sqrt(float(torch.linalg.det(P)))
    return vol / float(torch.prod(hi - lo))


def setup(name, cfg):
    plant = AttitudePlant(tuple(cfg["inertia"]), cfg["u_max"], cfg["dt"])
    Ac, Bc = linear_plant(plant.inertia, plant.dt)
    I6 = torch.eye(6, dtype=torch.float64)
    if name == "pd":
        K = pd_gain(cfg["baseline_pd"]["kp"], cfg["baseline_pd"]["kd"])
    elif name == "lqr":
        Ad, Bd = I6 + plant.dt * Ac, plant.dt * Bc
        q = cfg.get("baseline_lqr", {"q_sigma": 10.0, "q_omega": 1.0, "r": 100.0})
        Qx = torch.diag(torch.tensor([q["q_sigma"]] * 3 + [q["q_omega"]] * 3, dtype=torch.float64))
        K = dlqr(Ad, Bd, Qx, q["r"] * torch.eye(3, dtype=torch.float64))
    else:
        raise ValueError(name)
    A = I6 + plant.dt * (Ac + Bc @ K)
    P = dlyap(A, I6)
    return plant, K, A, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/attitude.yaml")
    ap.add_argument("--controller", default="pd", choices=["pd", "lqr"])
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--max-boxes", type=int, default=20_000_000)
    ap.add_argument("--rho-lo", type=float, default=0.0, help="already-verified level (resume)")
    ap.add_argument("--rho-hi", type=float, default=None, help="already-failed level (resume)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    kappa = cfg.get("kappa", 0.001)
    plant, K, A, P = setup(args.controller, cfg)
    step = ClosedLoop(plant, LinearPolicy(K)).double()
    V = QuadraticV(P)
    lo, hi = box(cfg)
    rho_box = float((hi ** 2 / torch.linalg.inv(P).diagonal()).min())
    t0 = time.time()
    lo_r = args.rho_lo
    hi_r = args.rho_hi if args.rho_hi is not None else rho_box
    best, attempts = lo_r, []
    rho = hi_r if lo_r == 0.0 else (lo_r + hi_r) / 2
    for _ in range(args.iters):
        r = verify_level(step, V, lo, hi, rho, kappa=kappa, timeout=args.timeout,
                         max_boxes=args.max_boxes,
                         search_halfwidth=bounding_halfwidth_quadratic(P, rho),
                         quadratic=(A, P, 1.0))
        attempts.append((rho, r.status, r.boxes, round(r.seconds, 1)))
        print(f"rho={rho:.5g} ({rho / rho_box:.3f} rho_box): {r.status} {r.boxes} boxes "
              f"{r.seconds:.1f}s", flush=True)
        if r.ok:
            best, lo_r = rho, rho
        else:
            hi_r = rho
        rho = (lo_r + hi_r) / 2
    frac, ci = certified_volume_fraction(V, best, lo, hi)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    print(json.dumps({"controller": args.controller, "rho": best, "rho_box": rho_box,
                      "volume_fraction": frac, "volume_ci95": ci,
                      "volume_fraction_exact": ellipsoid_volume_fraction(P, best, lo, hi),
                      "kappa": kappa,
                      "inner_box_halfwidth_fraction": 1 / 32,
                      "K": K.tolist(), "commit": commit,
                      "seconds": round(time.time() - t0, 1), "attempts": attempts}))


if __name__ == "__main__":
    main()
