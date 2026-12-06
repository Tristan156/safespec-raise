# 成本感知的免草稿推测解码：两天实验包

这轮围绕一个可直接验证的问题：免去独立草稿模型后，按候选前缀被接受的机会和当前验证成本选 k，能否比固定 k、接受率启发式获得更好的实际加速？标准推测验证、prompt lookup、动态长度和成本比选择均沿用已有研究。论文增量应以匹配长度条件估计、实测块成本和统一执行器上的对照实验衡量。

当前提供代码与推导；尚无本实验包的真实 GPU 加速结果。旧版本的 1.163× 不算本方法成绩。

## 入口

| 文件 | 用途 |
|---|---|
| [theory.md](theory.md) | 前缀推进、边际扩展、指定动作不可行性、选择误差界和有限请求成本 |
| [lookup_engine.py](../../../safespec/lookup_engine.py) | 增量后缀索引、统一 AR/块验证、正确 bonus 与预算 |
| [cost_aware_policy.py](../../../safespec/cost_aware_policy.py) | 实测成本表、删失反馈估计、成本/推进量选 k |
| [lookup_bench.py](../../../experiments/lookup_bench.py) | 分离 calib/eval、八组对照、原始逐请求记录 |
| [lookup_analyze.py](../../../experiments/lookup_analyze.py) | 配对统计、bootstrap 区间、全部记录和一致输出子集 |
| [run_lookup_campaign.py](../../../experiments/run_lookup_campaign.py) | 按 pilot/main/sweep 串行执行实验矩阵 |

## 安装与本地检查

在已有实验环境运行，不更换服务器的 CUDA/PyTorch。新核心只额外使用仓库已有的 torch/transformers；分析器和策略模块只需 Python 标准库。

```bash
python -m pip install -e .
python -B -m unittest discover -s tests -v
python experiments/raise_smoke_test.py
python experiments/lookup_bench.py --help
python experiments/lookup_analyze.py --help
```

测试中的 MockLM 和随机 tiny Llama 用于验证执行语义，不作为论文速度结果。

## 八组实验各回答什么

| 方法 | 候选/策略 | 要回答的问题 |
|---|---|---|
| ar | 同一执行循环，k=0，无查找索引 | 实际收益的分母 |
| fixed2/4/8 | 相同查找候选，固定最大验证深度 | 是否只是固定 k 就已拿到全部收益 |
| heuristic | 全接受后加深、失配后变浅 | 是否优于接受率反馈的简单规则 |
| cost_aware | 匹配长度条件接受估计 + 实测成本 | 完整方法 |
| no_cost | 相同条件接受估计，将各 k 成本设相同 | 块成本建模的贡献 |
| pooled | 相同校准数据，不按匹配长度分组 | 请求特征条件估计的贡献 |

所有方法使用相同贪心接受条件、候选索引、bonus、EOS 和输出预算。fixed 的数字是最大候选数，候选不足时按实际可用数执行，需检查实际 k 分布。每种方法默认从同一份校准证据开始，eval 期间冻结；`--online-update` 是另一个单独设置，不与默认结果混报。

`--hf-anchor` 另加官方 HF AR 与 prompt lookup。HF 锚点只提供整请求 generate 时间，因此只和自研路径的 total 指标对照。它用于检查收益是否依赖较慢的自研 AR，不能把两种执行器的成本常数混用。

## 第一天：跑通并找到实际收益

先以一个模型、lcc 与 repobench-p 做小规模 pilot。TARGET 与 DATA 请换成现有权重和 LongBench data 目录；无需下载独立草稿权重。

```bash
python experiments/lookup_bench.py \
  --target "$TARGET" --data-dir "$DATA" \
  --profiles lcc,repobench-p --quick --hf-anchor \
  --out experiments/results_lookup/pilot.jsonl
```

检查顺序：逐请求实际 token、是否有足够 lookup 候选、fixed 的实际 k 是否不同、各方法 decode/total 时间，以及完整方法是否选择多个深度。如果所有方法几乎都在 k=0，先检查候选覆盖和校准后的成本表；如果有很多候选但仍慢，先检查 lookup/索引维护和验证块成本，不扩大运行矩阵。

pilot 仅用于定位和决定是否继续，最终性能使用独立 eval 的完整规模结果。四条请求不支持论文结论。

随后跑主实验：

```bash
python experiments/run_lookup_campaign.py \
  --target "$TARGET" --data-dir "$DATA" \
  --stage main --hf-anchor \
  --out-dir experiments/results_lookup/main --execute
```

默认四个剖面 lcc、repobench-p、multi_news、qasper，每剖面最多 8 条 calibration、20 条独立 eval、3 次复测；方法顺序交错随机。先固定一个模型完成这一批，再用第二个模型运行另一个输出目录，避免共享卡并发影响。

## 第二天：补第二模型和单变量扫描

主对照后做输出长度与上下文上限的单变量扫描：

```bash
python experiments/run_lookup_campaign.py \
  --target "$TARGET" --data-dir "$DATA" \
  --stage sweep --profiles lcc,repobench-p \
  --out-dir experiments/results_lookup/sweep --execute
```

sweep 包含 (输入上限,输出预算)=(8192,32)/(8192,128)/(8192,512)/(2048,128)/(16384,128)。这是截断上限扫描，不能把短原文宣称为 16K 长文本；图表应使用落盘的真实 context_length 分桶。显存/时间不足时先做 32/128/512 三个输出预算，再补上下文扫描。使用第二个 target 重复 main 后，才能谈模型间的稳健性。

## 统计与论文图表

分别生成 decode 与 total 报告，并保留原始 JSONL：

```bash
python experiments/lookup_analyze.py experiments/results_lookup/pilot.jsonl \
  --scope decode --baseline ar --out experiments/results_lookup/pilot_decode.json
python experiments/lookup_analyze.py experiments/results_lookup/pilot.jsonl \
  --scope total --baseline hf_ar --out experiments/results_lookup/pilot_hf_total.json
```

第二条仅用于运行时加了 `--hf-anchor` 的记录。第一条是同执行器主比较，第二条显示官方 AR 分母下的整请求结果。包含校准摊销的部署收益，需要另外指定未来请求数；分析器只单列本次共享校准 wall time。

1. 主表：全部请求的配对总时间比及请求 bootstrap 区间，附有效 token 和不一致计数。
2. 一致输出子表：相同 token 的请求，检查速度比较是否受到输出不同影响；同时保留全部请求主表。
3. 消融图：cost_aware / no_cost / pooled / heuristic，相同数据、相同校准信息。
4. 机制图：实测 C(k)、匹配长度下的 S_j、实际选择 k、每轮推进量。
5. 摊销图：输出预算 32/128/512 下 decode 与 total 的不同趋势。

不要仅汇报最快的固定 k；固定 k 可以在 calibration 选择，或全部列出。误差条以独立请求为重采样单位，重复计时先在同请求内汇总。校准耗时另列，稳态收益和含校准摊销的收益分开计算。

## 如何据结果改论文

若相对同执行器 AR 有正收益，同时相对 fixed/heuristic 的增量可以复测，正文可以围绕“候选质量条件差异 + 非线性块成本”展开，理论命题紧接对应实验。若 fixed 已拿走全部收益，就明确贡献落在免草稿执行改造和可用配置刻画，保留简单策略；不通过挑选输出预算来制造控制器优势。

建议先完成结果再定题名，候选题名为《长上下文推测解码的成本感知验证长度选择与实验分析》。旧 M1 放进执行实现说明，收益判据作为新成本模型的特例，SafeSpec-Online 原型保留在历史目录。

## 结果保存

每次输出使用新文件，原始记录包含运行配置、版本、划分、校准成本、逐请求 token 和时间。`experiments/results_*/` 已被 git 忽略；先保存完整原始结果，再提交聚合表到 docs。未经 GPU 实测的单元测试数值不填入性能表。
