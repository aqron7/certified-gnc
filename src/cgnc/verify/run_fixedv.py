"""Certify a learned controller with the fixed LQR quadratic V (same certificate shape as the LQR
baseline), using the exact structured-decrease form with the LQR closed loop A and P.

    python -m cgnc.verify.run_fixedv --checkpoint checkpoints/fixedv_ft.pt
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from cgnc.baselines.quadratic import QuadraticV, dlqr, dlyap, linear_plant
from cgnc.models.controller import NeuralController
from cgnc.verify.crown import ClosedLoop, bounding_halfwidth_quadratic, verify_level
from cgnc.verify.run_baseline import box, certified_volume_fraction, ellipsoid_volume_fraction
from cgnc.dynamics import AttitudePlant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/fixedv_ft.pt")
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--max-boxes", type=int, default=30_000_000)
    ap.add_argument("--rho-lo", type=float, default=0.0)
    ap.add_argument("--rho-hi", type=float, default=None,
                    help="resume: known failing level (default rho_box, tried first)")
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, weights_only=False)
    cfg = ck["cfg"]
    plant = AttitudePlant(tuple(cfg["inertia"]), cfg["u_max"], cfg["dt"])
    lo, hi = box(cfg)
    pi = NeuralController(tuple(cfg["controller"]["hidden"]), cfg["u_max"], K=ck["pi"]["K"])
    pi.load_state_dict(ck["pi"])
    pi = pi.double()
    Ac, Bc = linear_plant(plant.inertia, plant.dt)
    I6 = torch.eye(6, dtype=torch.float64)
    q = cfg["baseline_lqr"]
    Qx = torch.diag(torch.tensor([q["q_sigma"]] * 3 + [q["q_omega"]] * 3, dtype=torch.float64))
    K = dlqr(I6 + plant.dt * Ac, plant.dt * Bc, Qx, q["r"] * I6[:3, :3])
    A = I6 + plant.dt * (Ac + Bc @ K)
    P = dlyap(A, I6)
    V = QuadraticV(P)
    step = ClosedLoop(plant, pi).double()
    rho_box = float((hi ** 2 / torch.linalg.inv(P).diagonal()).min())
    kappa = cfg.get("kappa", 0.001)
    t0 = time.time()
    resume = args.rho_hi is not None
    lo_r, hi_r, best, attempts = args.rho_lo, (args.rho_hi if resume else rho_box), args.rho_lo, []
    rho = (lo_r + hi_r) / 2 if resume else hi_r
    for k in range(args.iters):
        r = verify_level(step, V, lo, hi, rho, kappa=kappa, timeout=args.timeout,
                         max_boxes=args.max_boxes,
                         search_halfwidth=bounding_halfwidth_quadratic(P, rho),
                         quadratic=(A, P, 1.0))
        attempts.append((rho, r.status, r.boxes, round(r.seconds, 1)))
        print(f"rho={rho:.5g} ({rho / rho_box:.3f} rho_box): {r.status} {r.boxes} boxes "
              f"{r.seconds:.1f}s", flush=True)
        if r.ok:
            best, lo_r = rho, rho
            if k == 0 and not resume:
                break
        else:
            hi_r = rho
        rho = (lo_r + hi_r) / 2
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    print(json.dumps({"controller": "neural (LQR prior + residual), fixed LQR quadratic V",
                      "rho": best, "rho_box": rho_box,
                      "volume_fraction_exact": ellipsoid_volume_fraction(P, best, lo, hi),
                      "kappa": kappa, "checkpoint": args.checkpoint, "commit": commit,
                      "seconds": round(time.time() - t0, 1), "attempts": attempts}))


if __name__ == "__main__":
    main()
