#!/usr/bin/env bash
# Re-certification with the discrete-barrier corridor check (verify.corridor_lambdas), resuming
# each controller from its level verified by the direct check. Same budget, sequential.
set -u
B="--timeout 900 --max-boxes 20000000"
python3 -u -m crdv.run_cert --controller neural --checkpoint checkpoints/neural.pt $B --iters 4 --rho-lo 0.40006 --rho-hi 30 > results/cert2_neural.log 2>&1
python3 -u -m crdv.run_cert --controller lqr --r 1000000 $B --iters 3 --rho-lo 0.18356 --rho-hi 0.67031 > results/cert2_lqr_r1000000.log 2>&1
python3 -u -m crdv.run_cert --controller lqr --r 100000 $B --iters 3 --rho-lo 0.15494 --rho-hi 0.23859 > results/cert2_lqr_r100000.log 2>&1
