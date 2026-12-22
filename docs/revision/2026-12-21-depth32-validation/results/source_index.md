# 原始文件索引（2026-12-21 depth-32 验证轮）

## 代码
- 仓库：Tristan156/safespec-raise，main 提交 `518bb46f282ee8dd56c77450d2ce572595ca0729`
- 服务器独立检出：`/home/user/code/safespec-raise-d32`（旧 `safespec-cert`、`safespec-raise-repair` 未动）
- 协议：`experiments/depth32_validation/protocol.json`（schema safespec.depth32_protocol.v1）
- 入口：`experiments/depth32_validation/run.py`（--smoke / formal / --stage summarize）、`score_existing.py`
- 源文件哈希：见 run 目录 `manifest.json` 的 `source_sha256`

## 环境
- GPU：NVIDIA A100-SXM4-80GB（GPU-92ccadfa-12e3-104c-0216-341bb6489dbd），单卡
- Python 3.10.20 / torch 2.13.0+cu130 / transformers 5.15.0 / CUDA 13.0 / fp16 / SDPA
- 模型：Llama-3.1-8B-Instruct（config sha256 `29e4c210…`）；Qwen2.5-7B-Instruct（config sha256 `7463bb0e…`）
- 数据：LongBench v1（`/home/user/code/safespec-cert/data/longbench/data`，lcc / repobench-p 等四任务）
- 质量评分 metrics：THUDM/LongBench v1 `LongBench/metrics.py`，commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e`，sha256 `e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323`
  - 依赖 vendor 装于仓库内 `experiments/depth32_validation/vendor`：jieba 0.42.1、fuzzywuzzy 0.18.0、rouge 1.0.1（未改共享环境）

## 归档与散列
- `experiments/results/main_clean.jsonl.gz` sha256 `356e80376dacc3676b9d9477c95d9d099f501961c740e7beaf0f4270d874e11d`
- `experiments/results/deep_sweep.jsonl.gz` sha256 `d6c941c0ced7aa27c02a08a030ba5044e299c4626383d0f15963a69597c2fca0`
- `experiments/results/llama_layer3.jsonl.gz` sha256 `9a6c68e15c339decf8a8c53b7fbf4ec5efeb7abd2db4725fef55a4fe850700b4`
- 本轮 evaluation.jsonl 及 complete.json 里的 evaluation_sha256：见 run 目录 `complete.json`

## 运行目录（服务器本地，原始记录不推送）
- 正式：`/home/user/code/safespec-raise-d32/experiments/depth32_validation/runs/llama32_formal_01`
  （calibration.json、selection_frozen.json、evaluation.jsonl 600 行、summary.json、summary_recomputed.json、report.md、manifest.json、complete.json、device_before/after_evaluation.json）
- 冒烟：`…/runs/llama32_formal_01_smoke`（仅排错，不计入 600）
- 质量评分：`…/runs/quality_main_01`、`quality_deep_01`、`quality_llama_01`、`quality_depth32_01`（含逐请求 predictions_scored.jsonl）
- 旧回退消融原始目录：`/home/user/code/safespec-raise-repair/experiments/repair_ablation/runs/20261218T022239.002033Z`

## 异常与缺项
- **GPU 共享**：评估进行中（09:57:03 起）同机另一容器任务 `Time-CMA/trAISformer`（PID 331919）共享 GPU（6.3GB，训练态）；repeat 1–2 出现系统级变慢（AR 中位 2.45s→5.09s）。用户决定采信现批（同批对照内各方法同受影响，不重跑、不改协议；保留三遍中位口径）。
- **metrics.py 本地缺失**：实验室服务器原有 LongBench 目录没有 metrics.py → 从官方 THUDM/LongBench v1 取（commit/哈希见上），未改共享环境。
- **“评估前锁定 16”历史记录**：仓库 docs/ 与旧归档均未检索到（见 diagnosis.md §3），未回填。
- **旧两批 AR 记录无设备状态快照**：main_clean 与 repair_ablation 的 manifest 只有 device_name，无 nvidia-smi 快照（见 diagnosis.md §1）。
- 本轮 smoke：rc=0，evaluation 10 条（2 任务×1 请求×5 方法×1 遍）；正式批：rc=0，600/600（40 请求×5 方法×3 遍），全部 token 长度 128，`--stage summarize` 复算与 summary 一致。
