#!/usr/bin/env bash
# Sequential, uncontended certification with identical budgets. Run nothing else heavy meanwhile.
set -u
B="--iters 10 --timeout 900 --max-boxes 20000000"
for r in 100000 1000000 10000000; do
  python3 -u -m crdv.run_cert --controller lqr --r $r $B > results/cert_lqr_r$r.log 2>&1
done
python3 -u -m crdv.run_cert --controller neural --checkpoint checkpoints/neural.pt $B --rho-hi 30 > results/cert_neural.log 2>&1
