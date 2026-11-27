#!/bin/bash
# Sequential (uncontended) certification runs with identical budgets.
cd /home/user/certified-gnc
while pgrep -f "cgnc.train" >/dev/null; do sleep 30; done
python3 -u -m cgnc.verify.run_baseline --controller lqr --iters 7 --timeout 1800 --max-boxes 30000000 > results/lqr_cert_full.log 2>&1
python3 -u -m cgnc.verify.run_baseline --controller pd --iters 7 --timeout 1800 --max-boxes 30000000 > results/pd_cert_full.log 2>&1
python3 -u -m cgnc.verify.run_fixedv --checkpoint checkpoints/fixedv_ft.pt --iters 7 --timeout 1800 --max-boxes 30000000 > results/fixedv_cert.log 2>&1
