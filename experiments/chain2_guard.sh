#!/bin/bash
# chain2_guard.sh —— 等 chain1（pilot/e2e/torchao）全部完成后跑约束层对照
source /home/user/dev/miniforge3/etc/profile.d/conda.sh
conda activate safespec
cd /home/user/code/safespec-cert
LOG=experiments/results_lookup/chain2.log
echo "$(date '+%F %T') chain2 started, waiting for CHAIN_ALL_DONE" >> "$LOG"
while ! grep -q CHAIN_ALL_DONE experiments/results_lookup/chain.log 2>/dev/null; do
  sleep 600
done
echo "$(date '+%F %T') chain1 done -> constrained bench" >> "$LOG"
python experiments/constrained_bench.py   --out constrained_bench_run.jsonl > constrained_bench_run.log 2>&1
echo "$(date '+%F %T') constrained bench done rc=$? -> CHAIN2_DONE" >> "$LOG"
