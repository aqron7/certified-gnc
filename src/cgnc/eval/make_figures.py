"""Figures and rollout table for results/main.md (Prompt 7).

    python -m cgnc.eval.make_figures --rho-pd 0.6439 --rho-lqr 6.1444 --rho-neural R

Certified levels are inputs (they come from the verifier logs); this script only draws them and
measures empirical closed-loop behaviour from random initial conditions (clearly labelled empirical).
"""
from __future__ import annotations

import argparse
import json

import torch
import yaml

from cgnc.baselines.quadratic import LinearPolicy, QuadraticV
from cgnc.eval.monte_carlo import plot_slices, rollout_metrics, summarize
from cgnc.models.controller import NeuralController
from cgnc.verify.run_baseline import box, setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/attitude.yaml")
    ap.add_argument("--checkpoint", default="checkpoints/fixedv_ft.pt")
    ap.add_argument("--rho-pd", type=float, required=True)
    ap.add_argument("--rho-lqr", type=float, required=True)
    ap.add_argument("--rho-neural", type=float, required=True)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = yaml.safe_load(open(args.config))
    lo, hi = box(cfg)
    plant, Kpd, _, Ppd = setup("pd", cfg)
    _, Klqr, _, Plqr = setup("lqr", cfg)
    ck = torch.load(args.checkpoint, weights_only=False)
    nn_pi = NeuralController(tuple(ck["cfg"]["controller"]["hidden"]), cfg["u_max"], K=ck["pi"]["K"])
    nn_pi.load_state_dict(ck["pi"])
    nn_pi = nn_pi.double()
    pols = {"PD": LinearPolicy(Kpd), "LQR": LinearPolicy(Klqr), "LQR + neural": nn_pi}
    plot_slices([("PD", QuadraticV(Ppd), args.rho_pd), ("LQR", QuadraticV(Plqr), args.rho_lqr),
                 ("LQR + neural", QuadraticV(Plqr), args.rho_neural)], lo, hi,
                "results/roa_slices.png")
    x0 = lo + (hi - lo) * torch.rand(args.n, 6, dtype=torch.float64)
    table = {}
    with torch.no_grad():
        for name, pol in pols.items():
            table[name] = summarize(rollout_metrics(plant, pol, x0, steps=4000))
    print(json.dumps(table, indent=2))
    json.dump(table, open("results/rollouts.json", "w"), indent=2)


if __name__ == "__main__":
    main()
