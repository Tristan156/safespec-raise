# 旧数据诊断（CPU 分析，无 GPU 重跑）

论文题目保持不变：《长上下文推测解码的收益判据与增量回退调度》。
本轮仅做 CPU 分析：核对旧 AR 两批次耗时记录、主实验 10 条输出差异、旧输出质量评分；未重跑旧实验，未改变任何旧表。

## 1 两批次 AR 解码耗时记录对照（193.69 s vs 300.00 s）

| 记录项 | 主实验 main_clean（2026-12-10） | 回退消融 repair_ablation（2026-12-18） |
|---|---|---|
| 设备 | NVIDIA A100-SXM4-80GB | NVIDIA A100-SXM4-80GB |
| Python | 3.10.20 | 3.10.20（conda-forge） |
| torch | 2.13.0（importlib.metadata；同一环境 torch.__version__ 记为 2.13.0+cu130） | 2.13.0+cu130（torch.__version__） |
| transformers | 5.15.0 | 5.15.0 |
| CUDA | 同环境（main 未单列） | 13.0 |
| dtype / 注意力实现 | float16 / sdpa | torch.float16 / sdpa |
| 输入 | 同一归档 main_clean.jsonl.gz（sha256 356e8037…），80 请求（每任务 20） | 同一归档同一 80 请求，input_ids_sha256 逐条一致，archive sha256 同 |
| AR 生成 token | 10089 / 遍（三遍相同） | 10089 / 遍（三遍相同） |
| 预热 | 成本测量 warmup=2；评估前对两路（k=0 与 max_k）各 warm 16 token；再用 8 条/剖面标定请求解码 | 正式评估前在留出标定 prompt 上对 AR/merged/split 三路逐一 warm |
| 同步 | `_sync`：setup 前、prefill 后、结束处；逐轮 `.argmax().tolist()` 强制同步 | 同一实现（同位置 `_sync`） |
| 计时定义 | decode 不含 prefill/index setup；total 含两者；不含分词/加载/离线标定 | 同 |
| AR decode（80 请求，逐请求三遍中位后求和） | **193.6947 s** | **299.9991 s** |
| AR total（含 prefill） | 233.3635 s | 360.6699 s |

- decode 比 300.00 / 193.69 = **1.548**；total 比 360.67 / 233.36 = **1.545** —— 整体同比例变慢，不是解码循环内部额外开销。
- 记录中两批次无代码、版本、输入、预热、同步、计时范围差异；两份 manifest 均未保存 nvidia-smi 设备状态快照（只有 device_name）→ 差异属运行时设备状态不同，记录无法进一步归因。
- 处置：**不做跨批比较**，所有加速比只在各自同批对照内计算（主实验对同批 AR；回退消融对同批 AR）。

## 2 主实验 10 条输出差异（cost_aware vs 同批 AR）

方法：main_clean 归档中 cost_aware 与同请求同遍 AR 的 tokens 比对；三遍重复稳定性核验。

- 10/80 请求输出不同（identical_requests=70/80）；80/80 请求 token 数相同，均为满 128 token。
- 首差位置（0 起）：multi_news:20@32、multi_news:24@28、multi_news:26@48、multi_news:27@119、multi_news:31@127、multi_news:33@110、qasper:26@96、qasper:35@105、qasper:39@125、repobench-p:34@86。
- 全部 10 条的首差位置都紧随（或落在）一次 chosen_k>0 的块验证轮：8/10 首差位置即该推测轮的 output_position 或在其 committed 段内；其余 2 条在上一推测轮之后 1–2 步。
- 三遍稳定：cost_aware 与 AR 各自在三遍中 tokens 完全一致（确定性，无随机）。
- 序列中无 EOS（151645/151643）；均满 128 token 预算 —— 非 EOS 截断/预算差异。
- 模板/提示一致（prompt_sha256 逐请求一致）；执行配置同一（fp16/SDPA/贪心/单请求/同 manifest）。
- 结论：差异只在经历块验证（一次前向 1+k token，KV 以块写入并裁剪）之后出现，与模板/EOS/预算/缓存对齐逻辑及执行配置无关，属块验证与逐 token 前向的数值路径差。未保存 logits，无法直接量化 top1–top2 间隔；以上是模式层面证据（不是仅凭“FP16 标签”归因）。

## 3 “评估前锁定 16”历史记录

- 仓库 docs/ 与旧归档中未检索到任何“评估前锁定 16 / calibrated_cap / selection_frozen”的历史记录。
- deep_sweep 归档只有事后算出的 fixed16 数值（1.554×），与“评估前锁定 16”分开陈述；**未找到历史锁定记录，不回填日期**。

## 4 旧归档质量评分（LongBench v1 官方 metrics，score_existing.py）

- metrics 文件：官方 THUDM/LongBench v1 `LongBench/metrics.py`（commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e，sha256 e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323）；三个小依赖安装至仓库内 vendor 目录（jieba 0.42.1 / fuzzywuzzy 0.18.0 / rouge 1.0.1，不改共享环境）。
- 评分口径：0–100；每请求三遍取中位、任务内均值；配对分差 = 方法 − 同批 AR。

### main_clean（Qwen2.5-7B-Instruct，80 请求，8 方法）

| 任务 | AR | cost_aware | 差(CA−AR) | fixed2 | fixed4 | fixed8 | heuristic | no_cost | pooled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lcc | 76.400 | 76.400 | 0.000 | 76.400 | 76.400 | 76.400 | 76.400 | 76.400 | 76.400 |
| multi_news | 25.314 | 24.664 | −0.651 | 25.119 | 25.294 | 24.664 | 25.013 | 24.664 | 24.664 |
| qasper | 13.095 | 13.103 | +0.008 | 13.095 | 13.095 | 13.095 | 13.095 | 13.095 | 13.095 |
| repobench-p | 28.050 | 28.050 | 0.000 | 28.050 | 28.050 | 28.050 | 28.050 | 28.050 | 28.050 |

### deep_sweep（Qwen2.5-7B，40 请求，5 方法）
lcc 76.400、repobench-p 28.050，五方法（ar/fixed8/fixed16/fixed32/cost_aware）全部相同，差 0。

### llama_layer3（Llama-3.1-8B，40 请求，4 方法）
lcc 74.650、repobench-p 34.250，四方法（ar/fixed4/fixed8/cost_aware）全部相同，差 0。

注：平均分接近/相同不能写成“无损”或“统计等效”；仅报告分数与配对分差。
