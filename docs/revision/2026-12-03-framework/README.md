# SafeSpec-Online 框架工作稿

本页保留首版归档状态。2026-12-04 的方法与预测更新见 [v2 入口](../2026-12-04-method-v2/README.md)。

归档日期为 2026-12-03。本轮将成本感知识别、序贯证据与现有推测执行路径组合为主动核验框架，方法来源在文稿中逐项引用。

## 文件

- [框架结构、方法章节草案与七天计划](framework_method_v1.docx)
- [完整实施包](framework_implementation_v1.zip)：文稿、图、代码、软件测试与入口说明。
- [可编辑 draw.io 图](figures/核验成本感知的在线推测调度框架.drawio)
- [SVG 矢量图](figures/核验成本感知的在线推测调度框架.svg)
- [PDF 矢量图](figures/核验成本感知的在线推测调度框架.pdf)
- [多模型隔离扫描说明](isolated_sweep_instructions.txt)
- [研究组件与 CPU 检查](../../../research/online_admission/README.md)

![框架图](figures/核验成本感知的在线推测调度框架.png)

## 状态

已完成框架设计、主动核验评分、独立双门控、统计协议原型及软件边界检查。新增组件共 42 项 CPU 测试。未运行本轮 GPU 实验，未获得 Llama 结果，不将合成测试数值视作实验结论。

本周实施顺序为框架与小规模可行性、执行器接入、主对照与消融、文稿及图表终检。实际实验范围由 GPU 可用窗口与首轮结果确定。

原扫描工具保持既有生成与计时路径，仅新增运行隔离和事后配对。新草案提出的完整成本账本须另行集成与核验，既有结果及其计时口径没有改写。

绘图源通过同一几何生成 draw.io 与 SVG，再由 Inkscape 导出 PNG/PDF。重绘时将 Inkscape 加入 PATH，或设置 `INKSCAPE_BIN`；需要可用的中文字体。
