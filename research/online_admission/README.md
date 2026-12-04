# 在线推测准入研究组件

这些组件对应 SafeSpec-Online 方法工作稿，2026-12-04 更新。仓库已有初步门控检查与 Llama 成本标定，完整主动核验策略的 GPU 净收益仍待验证。

- `audit_priority.py`：核验生存概率、含机会成本的启发式评分、部署身份隔离和独立双门控。
- `certification_economics.py`：固定单元／窗口的零失配统计协议与条件性回本剪枝。
- `payback_prediction.py`：条件收益、既往额外支出和严格回本整数，支持 JSON 命令行输入与外部有效参数界传播。
- `tests/`：52 项 CPU 软件测试，构造输入不属于论文实验结果。

从仓库根目录运行，无需 PyTorch、模型或 GPU：

```bash
python -B -m unittest discover -s research/online_admission/tests -v
python -B -m unittest discover -s experiments/checks -v
```

第二条执行隔离扫描工具的 10 项记录与配对测试。

`empirical_zero` 只表示预定样本中的零失配门控；`population_bound` 必须由外部有效统计评价器提供。正的核验评分不会自动启用推测动作。后续仍需收益区间、事件账本、请求流执行器与服务器验证。

[最新方法稿与预测接口](../../docs/revision/2026-12-04-method-v2/README.md)

[首版框架、图和七天计划](../../docs/revision/2026-12-03-framework/README.md)
