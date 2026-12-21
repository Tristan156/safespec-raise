# 本轮实验室任务入口

论文题目不变：《长上下文推测解码的收益判据与增量回退调度》。

请从以下入口执行，不启动旧的训练和大矩阵计划：

- [任务说明与运行命令](../../../experiments/depth32_validation/README.md)
- [可直接交给实验室Agent的提示词](../../../experiments/depth32_validation/SERVER_PROMPT.md)
- [固定实验协议](../../../experiments/depth32_validation/protocol.json)

当前任务：已有输出CPU质量评分与日志核对；Llama-3.1-8B-Instruct的K=32长候选验证（40请求、5策略、3遍）；旧测量问题无法解释时才追加最小配对核验。完整合并/分离回退GPU消融已经完成，本轮不重复。

新入口本机已做CPU测试与命令行检查，真实GPU运行仍由实验室先冒烟后执行。汇总、选深与任务质量分别交回，原始词元/轨迹和机器路径留在服务器。

本目录的 `results/` 可存经脱敏的聚合报告、summary、quality_summary和问题诊断，不能把未完成任务写成已取得结果。
