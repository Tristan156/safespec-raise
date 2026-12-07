#!/bin/bash
# gpu_chain_guard.sh —— 卡空闲后按序执行全部排队 GPU 实验
# 空闲判定：显存 < 2GB 且利用率 < 5%，连续 3 次（间隔 10 分钟）
source /home/user/dev/miniforge3/etc/profile.d/conda.sh
conda activate safespec
cd /home/user/code/safespec-cert
mkdir -p experiments/results_lookup
LOG=experiments/results_lookup/chain.log
echo "$(date '+%F %T') chain guard started" >> "$LOG"

idle=0
while [ $idle -lt 3 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  if [ "$used" -lt 2000 ] && [ "$util" -lt 5 ]; then idle=$((idle+1)); else idle=0; fi
  echo "$(date '+%F %T') used=${used}MiB util=${util}% idle_streak=$idle" >> "$LOG"
  [ $idle -lt 3 ] && sleep 600
done
echo "$(date '+%F %T') GPU IDLE -> start chain" >> "$LOG"

# ---- ① lookup pilot（GPT 包 Day-1）----
python experiments/lookup_bench.py \
  --target /home/user/models/LLM/Qwen2.5-7B-Instruct \
  --data-dir /home/user/code/safespec-cert/data/longbench/data \
  --profiles lcc,repobench-p --quick --hf-anchor \
  --out experiments/results_lookup/pilot.jsonl \
  >> experiments/results_lookup/pilot_run.log 2>&1
echo "$(date '+%F %T') [1] pilot done rc=$?" >> "$LOG"
python experiments/lookup_analyze.py experiments/results_lookup/pilot.jsonl \
  --scope decode --baseline ar --out experiments/results_lookup/pilot_decode.json \
  >> experiments/results_lookup/pilot_run.log 2>&1
python experiments/lookup_analyze.py experiments/results_lookup/pilot.jsonl \
  --scope total --baseline hf_ar --out experiments/results_lookup/pilot_hf_total.json \
  >> experiments/results_lookup/pilot_run.log 2>&1
echo "$(date '+%F %T') [1] analyze done" >> "$LOG"

# ---- ② e2e multifieldqa（Llama 对第二个可行剖面）----
python unified_e2e.py --profile multifieldqa \
  --target /home/user/models/LLM/Llama-3.1-8B-Instruct \
  --draft /home/user/models/LLM/Llama-3.2-1B-Instruct \
  --out unified_e2e_llama_mfqa.json > unified_e2e_mfqa_run.log 2>&1
echo "$(date '+%F %T') [2] e2e multifieldqa done rc=$?" >> "$LOG"

# ---- ③ torchao γ 重测（杠杆表 G2，环境自检守护）----
python int4_torchao_test.py > torchao_run.log 2>&1
echo "$(date '+%F %T') [3] torchao done rc=$?" >> "$LOG"

echo "$(date '+%F %T') CHAIN_ALL_DONE" >> "$LOG"
