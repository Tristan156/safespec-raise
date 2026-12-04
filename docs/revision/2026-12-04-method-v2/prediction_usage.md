# 条件收益预测接口

从仓库根目录执行：

```bash
python research/online_admission/payback_prediction.py --help
python research/online_admission/payback_prediction.py --input /path/to/measured_inputs.json
```

只使用 Python 标准库。程序从配置读取输入、向标准输出打印 JSON，不加载模型、不写实验结果、不提供默认正收益样例。输入中的时间须使用同一计时范围和秒单位。

## 点预测输入

| 字段 | 含义 |
|---|---|
| `remaining_requests` | H，包含未来核验请求的剩余请求数，非负整数 |
| `additional_audits` | r，预定补证次数，非负整数 |
| `baseline_seconds` | AR 单请求时间，正数 |
| `candidate_seconds` | 候选单请求时间，正数 |
| `audit_extra_seconds` | AR＋候选配对核验相对 AR 的额外成本，非负数 |
| `switch_seconds` | 未来切换额外成本，默认 0 |
| `fixed_seconds` | 尚未发生的新增固定成本，默认 0 |
| `past_extra_seconds` | 已发生的相对 AR 额外支出，默认 0 |

可在 Python 中调用 `predict_payback(...)`。返回未来净节省、扣除既往额外支出后的净节省，以及两种严格回本请求数。零收益不算回本。

`remaining_speedup` 和 `remaining_time_reduction_fraction` 只描述未来 H 个请求。没有过去 AR 总时间时，不计算完整生命周期加速比。H≤r 返回 `insufficient_horizon`，补证后服务收益和比值为 `null`。候选没有更快时，预测可以为负，严格回本请求数为 `null`。

## 外部参数界传播

```bash
python research/online_admission/payback_prediction.py --input /path/to/validated_bounds.json --mode lower-bound
```

`conditional_lower_bound(...)` 接受 H、r，以及 `gain_lower_seconds`、`audit_extra_upper_seconds`、`switch_upper_seconds`、`fixed_upper_seconds`、`past_extra_upper_seconds`。后三项默认 0。只有调用方显式设置 `bounds_confirmed=true` 后才输出条件界。

该标志仅记录调用方确认，不验证界的覆盖率、独立性或有效窗口。界的推导、选择及跨动作错误预算由外部评价器负责。

## 与实验记录的连接

参数须能定位到相同配置下的请求级配对测量，记录样本数、后端、EOS、长度和计时范围。前向成本 γ／β、TPOT 百分差的均值或整批墙钟时间都不能单独提供上述全部参数。

本模块没有计算通过准入的概率，也没有执行风险门、收益门或在线推理。输出为“补证全部通过并按计划部署”的条件预测，与实测、无条件期望及部署批准分别使用。
