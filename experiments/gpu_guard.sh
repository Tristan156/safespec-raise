#!/bin/bash
# GPU 空闲守卫：连续 3 次（每 10 分钟一次）检测到空闲才开跑，避免与人抢卡
source /home/user/dev/miniforge3/etc/profile.d/conda.sh
conda activate safespec
cd /home/user/code/safespec-cert
mkdir -p multi_calib

idle=0
while [ "$idle" -lt 3 ]; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  if [ "$used" -lt 2000 ] && [ "$util" -lt 5 ]; then
    idle=$((idle + 1))
  else
    idle=0
  fi
  echo "$(date '+%F %T') used=${used}MiB util=${util}% idle_streak=${idle}" >> multi_calib/guard.log
  if [ "$idle" -lt 3 ]; then sleep 600; fi
done

echo "$(date '+%F %T') GPU IDLE -> start calibration" >> multi_calib/guard.log

# 1) Qwen 复测（干净卡上的基准）
if [ ! -f multi_calib/qwen_pairA.json ]; then
  python calib_multi.py \
    --target /home/user/models/LLM/Qwen2.5-7B-Instruct \
    --draft  /home/user/models/LLM/Qwen2.5-0.5B-Instruct \
    --out multi_calib/qwen_pairA.json --tag qwenA --repeats 15 \
    >> multi_calib/qwen_run.log 2>&1
  echo "$(date '+%F %T') qwen done" >> multi_calib/guard.log
fi

# 2) Llama 第二对（等模型下完）
while [ ! -f /home/user/models/LLM/Llama-3.2-1B-Instruct/config.json ]; do
  sleep 300
done
if [ ! -f multi_calib/llama_pairB.json ]; then
  python calib_multi.py \
    --target /home/user/models/LLM/Llama-3.1-8B-Instruct \
    --draft  /home/user/models/LLM/Llama-3.2-1B-Instruct \
    --out multi_calib/llama_pairB.json --tag llamaB --repeats 15 \
    >> multi_calib/llama_run.log 2>&1
  echo "$(date '+%F %T') llama done" >> multi_calib/guard.log
fi

echo "$(date '+%F %T') ALL DONE" >> multi_calib/guard.log
