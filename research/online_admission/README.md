# 在线推测准入研究组件

这些组件属于 2026-12-03 的新框架工作稿，尚未完成 GPU 推理集成或多模型效果验证。

- `audit_priority.py`：核验生存概率、含机会成本的启发式评分、部署身份隔离和独立双门控。
- `certification_economics.py`：固定单元／窗口的零失配统计协议与条件性回本剪枝。
- `tests/`：32 项 CPU 软件测试，构造输入不属于论文实验结果。

从仓库根目录运行，无需 PyTorch、模型或 GPU：

```bash
python -B -m unittest discover -s research/online_admission/tests -v
python -B -m unittest discover -s experiments/checks -v
```

第二条执行隔离扫描工具的 10 项记录与配对测试。

`empirical_zero` 只表示预定样本中的零失配门控；`population_bound` 必须由外部有效统计评价器提供。正的核验评分不会自动启用推测动作。后续仍需收益区间、事件账本、请求流执行器与服务器验证。

[框架文稿、图和七天计划](../../docs/revision/2026-12-03-framework/README.md)
