# 本轮最小补充实验：Llama长候选与已有输出评分

论文题目保持《长上下文推测解码的收益判据与增量回退调度》。本入口为本轮新增任务；旧的异构路由器、训练、多请求调度计划仍暂停。配对回退消融已完成，本轮不重复。

[实验室Agent完整提示词](SERVER_PROMPT.md) · [固定协议](protocol.json)

## 只做这三项

1. **CPU分析：** 对已有主实验、长候选、跨模型归档输出追加LongBench v1任务评分；先检查模型/分词器和参考答案对应。核对两个AR批次耗时差异与10条输出差异。
2. **唯一新增正式GPU批次：** Llama-3.1-8B-Instruct，K=32，LCC和RepoBench-P各20条评估，标定各8条。AR、固定8/16/32、逐轮cost_aware，同批各3次，共600次请求运行。标定、预热和冒烟不计入600次。
3. **条件核验：** 只有旧AR批次/输出问题仍无法解释，才做四任务各5条的AR、固定8、动态合并/分离配对核验；若发现影响旧主表的实现错误，说明影响后再决定复跑范围。本轮不默认再跑完整回退消融。

本代码本机只做CPU正确性与接口检查，**尚未在真实模型GPU上试跑**。实验室先冒烟，通过后正式跑。模型和数据使用服务器现有本地副本，不自动下载或升级环境。

## 1. 拉取后先做CPU检查

```bash
python -B experiments/raise_smoke_test.py
python -B -m unittest discover -s experiments/depth32_validation -p 'test_*.py' -v
python -B experiments/depth32_validation/run.py --help
```

新增入口沿用 `experiments/repair_ablation/gpu_ablation_engine.py` 的检索、缓存、EOS及合并执行，不修改已有执行器。统计/提示模板沿用同目录reference模块；成本计时范围遵循原lookup_bench的实现。保留其MIT来源说明。

## 2. 在实验室GPU上冒烟

保留调度系统分配的GPU可见性，不停止他人任务。将以下路径替换为本地实际目录。

```bash
export TARGET=/actual/path/to/Llama-3.1-8B-Instruct
export DATA=/actual/path/to/LongBench/data
export RUN=experiments/depth32_validation/runs/llama32_formal_01
python -B experiments/depth32_validation/run.py --target "$TARGET" --data-dir "$DATA" --out "${RUN}_smoke" --smoke
```

冒烟只有每任务2条标定、1条评估，每方法1遍；仍测0—32的块宽。其结果不能写为正式实验。失败时保留日志，定位后用新目录再试。

## 3. 正式运行

```bash
python -B experiments/depth32_validation/run.py --target "$TARGET" --data-dir "$DATA" --out "$RUN"
```

程序顺序为：加载现有模型与原提示 → 新测本模型的成本及接受统计 → 写 `calibration.json` → 由标定数据选任务级上限并独占写入 `selection_frozen.json` → 预热 → 全体评估 → 汇总。

也可分两次启动；中途不能改代码、环境或模型。选深结果在评估前落盘，可独立核查。

```bash
python -B experiments/depth32_validation/run.py --stage calibrate --target "$TARGET" --data-dir "$DATA" --out "$RUN"
python -B experiments/depth32_validation/run.py --stage evaluate --target "$TARGET" --data-dir "$DATA" --out "$RUN"
```

- 沿用FP16、SDPA、单请求贪心、输入8192、输出128、匹配长度2—8；标定下标0—7，评估30—49，均按0起算。
- 所有推测策略均先以K=32检索同一个最长可用候选，再由固定上限或动态策略截取。AR不建立检索索引。不同生成轨迹不强制共用候选或输出。
- `calibrated_cap` 是按事前标定选择组合既定固定策略的结果；不额外重复跑同一配置，也不从评估耗时挑选。最终选0/8/16/32都允许，不能把“也选16”设为成功条件。
- 每请求随机基序、三轮循环换位，并打乱请求顺序。五策略三遍不宣称每策略遍历了全部五个位置。
- 解码时间包含检索、选择、前向、缓存与记录；请求时间另含setup/预填充，两者均不含分词、模型加载、离线标定。分别报告，避免以候选数代替实际耗时。
- 速度统计保留全部请求，包括输出不同、减速或没有候选的请求；另外报告一致性。不同模型沿用提示文本，但独立分词和重新标定。

## 4. CPU复算完成结果

```bash
python -B experiments/depth32_validation/run.py --stage summarize --out "$RUN"
```

写入独立的 `summary_recomputed.json`，不覆盖正式汇总。每请求取三遍中位数后求和，置信区间按任务分层、请求配对重采样1000次。输出按全部、LCC、RepoBench-P分组，并保留每种方法。

程序为新目录独占写入；不要通过删行、续接半批或覆盖旧JSONL制造完整结果。如批次失败，在说明原因后使用新目录重跑。

## 5. 只用已有输出做质量评分

使用已有LongBench **v1** 的 `metrics.py`（上游现在位于 `LongBench/metrics.py`，不是v2）。脚本只加载tokenizer，不加载模型。任务指标直接调用官方实现：代码相似度、MultiNews ROUGE-L、Qasper QA F1；按每任务报告，不混合不同指标。

```bash
python -B experiments/depth32_validation/score_existing.py \
  --archive experiments/results/main_clean.jsonl.gz \
  --target /actual/path/to/Qwen2.5-7B-Instruct \
  --data-dir "$DATA" \
  --metrics-file /actual/path/to/LongBench/LongBench/metrics.py \
  --out experiments/depth32_validation/runs/quality_main_01
```

同样处理 `deep_sweep.jsonl.gz`（Qwen；methods用ar,fixed8,fixed16,fixed32,cost_aware）和 `llama_layer3.jsonl.gz`（Llama）。新批可用 `$RUN/evaluation.jsonl` 并包含五方法。只评分预先列出的方法、全部对应评估请求，差异请求另作诊断。未取得匹配tokenizer或参考答案时报告缺项，不重新生成来替代归档输出。

官方来源：[LongBench v1](https://github.com/THUDM/LongBench/tree/main/LongBench)。保存所用metrics文件哈希与实际版本。本轮代码读取已有本地文件，不自动执行网络下载。

## 6. 交回哪些文件

按仓库政策，完整词元、提示、候选轨迹、机器路径、环境manifest保留在服务器，不提交 `runs/`。

可提交到 `docs/revision/2026-12-21-depth32-validation/results/`：聚合 `report.md`、`summary.json`、`quality_summary.json`、选中上限及标定分数、环境/计时差异诊断、代码提交号和经过脱敏的来源索引。提交前检查汇总文件中的路径和标识。

请明确报告：40请求/600方法运行是否完整；选中上限；相对同批AR和各固定策略的时间；候选与位置数；三遍输出一致性；质量变化。保留所有预设方法、失败与较弱结果，不预设正向门槛。
