#!/bin/bash
# gpu_queue2.sh —— 等 GPU 空闲后跑：lookup 主实验 → torchao 重试 → 约束层对照
source /home/user/dev/miniforge3/etc/profile.d/conda.sh
conda activate safespec
cd /home/user/code/safespec-cert
LOG=experiments/results_lookup/queue2.log
echo "$(date '+%F %T') queue2 started" >> "$LOG"
idle=0
while [ $idle -lt 2 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  if [ "$used" -lt 12000 ] && [ "$util" -lt 5 ]; then idle=$((idle+1)); else idle=0; fi
  echo "$(date '+%F %T') used=${used}MiB util=${util}% idle_streak=$idle" >> "$LOG"
  [ $idle -lt 2 ] && sleep 300
done
echo "$(date '+%F %T') GPU IDLE -> main campaign" >> "$LOG"

# ---- ① lookup 主实验（论文级：4 剖面 × 8 校准 + 20 评估 × 3 复测）----
python experiments/run_lookup_campaign.py \
  --target /home/user/models/LLM/Qwen2.5-7B-Instruct \
  --data-dir /home/user/code/safespec-cert/data/longbench/data \
  --stage main --hf-anchor \
  --out-dir experiments/results_lookup/main --execute \
  >> experiments/results_lookup/main_run.log 2>&1
echo "$(date '+%F %T') [1] main campaign done rc=$?" >> "$LOG"

# ---- ② torchao 重试（mslk 装不上则试旧版 torchao；失败不阻塞）----
python int4_torchao_test.py > torchao_run2.log 2>&1
echo "$(date '+%F %T') [2] torchao retry rc=$?" >> "$LOG"

# ---- ③ 约束层对照（论文第三层核心）----
python experiments/constrained_bench.py \
  --out constrained_bench_run.jsonl > constrained_bench_run.log 2>&1
echo "$(date '+%F %T') [3] constrained bench rc=$? -> QUEUE2_DONE" >> "$LOG"
