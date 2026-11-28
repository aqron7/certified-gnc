#!/usr/bin/env bash
# Sequential, uncontended certification with identical budgets. Run nothing else heavy meanwhile.
# r = 1e5 was run first with 10 levels and stopped after 6 (see results/cert_lqr_r100000.log).
set -u
B="--iters 6 --timeout 900 --max-boxes 20000000"
python3 -u -m crdv.run_cert --controller neural --checkpoint checkpoints/neural.pt $B --rho-hi 30 > results/cert_neural.log 2>&1
for r in 1000000 10000000; do
  python3 -u -m crdv.run_cert --controller lqr --r $r $B > results/cert_lqr_r$r.log 2>&1
done
