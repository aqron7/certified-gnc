"""Certify a trained (pi, V) end to end (PROMPTS.md, Prompt 6).

Two certificates are combined:
  inner : V_P(x) = x^T P x from the linearization of the learned closed loop at 0, certified on
          the true nonlinear system with the structured decrease form: S_in = {V_P <= rho_in}
          is invariant and trajectories reach a tiny box E_in.
  outer : the neural V on S_rho = {x in B : V(x) <= rho}, certified outside a box E with
          E inside S_in (checked with the bound x^T P x <= sum_ij |P_ij| d_i d_j).
Together: from S_rho, trajectories stay in S_rho and enter E (outer), hence S_in, where they stay
and converge to E_in (inner).

    python -m cgnc.verify.run_neural --checkpoint checkpoints/main.pt
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import torch

from cgnc.baselines.quadratic import QuadraticV, dlyap, linear_plant
from cgnc.dynamics import AttitudePlant
from cgnc.models.controller import NeuralController
from cgnc.models.lyapunov import NeuralLyapunov
from cgnc.verify.crown import ClosedLoop, bounding_halfwidth_quadratic, verify_level
from cgnc.verify.run_baseline import box, certified_volume_fraction


def load(path):
    ck = torch.load(path, weights_only=False)
    cfg = ck["cfg"]
    plant = AttitudePlant(tuple(cfg["inertia"]), cfg["u_max"], cfg["dt"])
    lo, hi = box(cfg)
    pi = NeuralController(tuple(cfg["controller"]["hidden"]), cfg["u_max"], K=ck["pi"]["K"])
    local = bool(cfg["lyapunov"].get("local_quadratic", False))
    V = NeuralLyapunov(tuple(cfg["lyapunov"]["hidden"]), cfg["lyapunov"]["eps"], scale=hi.float(),
                       P0=ck["V"]["P0"] if local else None, local=local)
    pi.load_state_dict(ck["pi"])
    V.load_state_dict(ck["V"])
    if local:
        V.freeze()
    return cfg, plant, pi.double(), V.double(), lo, hi


def linear_gain(pi):
    x0 = torch.zeros(1, 6, dtype=torch.float64)
    return torch.autograd.functional.jacobian(lambda x: pi(x).squeeze(0), x0).squeeze(1)


def bisect(fn, lo, hi, iters, log):
    best = 0.0
    rho = hi
    for k in range(iters):
        ok, info = fn(rho)
        log(f"  rho={rho:.5g}: {info}")
        if ok:
            best, lo = rho, rho
            if k == 0:
                break          # the upper end itself verified
        else:
            hi = rho
        rho = (lo + hi) / 2
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/main.pt")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--max-boxes", type=int, default=20_000_000)
    args = ap.parse_args()
    cfg, plant, pi, V, lo, hi = load(args.checkpoint)
    kappa = cfg.get("kappa", 0.001)
    step = ClosedLoop(plant, pi).double()
    t0 = time.time()

    # inner quadratic certificate
    K = linear_gain(pi)
    Ac, Bc = linear_plant(plant.inertia, plant.dt)
    I6 = torch.eye(6, dtype=torch.float64)
    A = I6 + plant.dt * (Ac + Bc @ K)
    srad = float(torch.linalg.eigvals(A).abs().max())
    P = dlyap(A, I6)
    VP = QuadraticV(P)
    rho_box_P = float((hi ** 2 / torch.linalg.inv(P).diagonal()).min())
    print(f"linearization spectral radius {srad:.5f}; rho_box(P) = {rho_box_P:.4g}", flush=True)

    def inner_ok(r):
        res = verify_level(step, VP, lo, hi, r, kappa=kappa, timeout=args.timeout,
                           max_boxes=args.max_boxes,
                           search_halfwidth=bounding_halfwidth_quadratic(P, r),
                           quadratic=(A, P, 1.0))
        return res.ok, f"{res.status} {res.boxes} boxes {res.seconds:.0f}s"

    print("inner certificate:", flush=True)
    rho_in = bisect(inner_ok, 0.0, 0.2 * rho_box_P, args.iters, lambda s: print(s, flush=True))
    if rho_in == 0.0:
        print(json.dumps({"ok": False, "reason": "inner certificate failed"}))
        return
    # largest E = c * hi with sum |P| d d <= rho_in
    Pabs = P.abs()
    c = (rho_in / float(hi @ Pabs @ hi)) ** 0.5
    delta = c * hi
    print(f"E half-width = {c:.4f} * box", flush=True)

    # outer neural certificate
    eps = cfg["lyapunov"]["eps"]

    def outer_ok(r):
        h = hi * (r / eps) ** 0.5   # V >= eps |x / hi|^2  =>  |x_i| <= hi_i sqrt(r / eps)
        res = verify_level(step, V, lo, hi, r, kappa=kappa, timeout=args.timeout,
                           max_boxes=args.max_boxes, search_halfwidth=h, inner_delta=delta)
        return res.ok, f"{res.status} {res.boxes} boxes {res.seconds:.0f}s"

    print("outer certificate:", flush=True)
    rho = bisect(outer_ok, 0.0, 1.0, args.iters, lambda s: print(s, flush=True))
    frac, ci = certified_volume_fraction(V, rho, lo, hi) if rho > 0 else (0.0, 0.0)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    print(json.dumps({"controller": "neural", "rho": rho, "rho_inner": rho_in,
                      "E_halfwidth_fraction": c, "volume_fraction": frac, "volume_ci95": ci,
                      "kappa": kappa, "spectral_radius_lin": srad, "commit": commit,
                      "checkpoint": args.checkpoint, "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
