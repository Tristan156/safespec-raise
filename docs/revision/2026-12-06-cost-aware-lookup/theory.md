# 成本感知验证长度：模型、推导与可检验结论

本轮将研究重心放在免草稿候选的真实执行收益。候选来自上下文的后缀匹配；目标模型仍执行标准贪心验证。本文采用已有推测解码、prompt lookup 和成本感知长度选择思想，场景改造是：使用匹配长度条件下的前缀接受统计，结合本执行器的块成本，选择验证长度。以下结论用于解释和检验方法，不将标准成本比、Beta 平滑或贪心验证称为首创。

## 1. 把动作和成本统一

每轮开始时，目标 KV 已覆盖已提交前缀，另有一枚由目标模型确定、尚未写入 KV 的 root token。候选生成器在“已提交前缀 + root”后提出 k 枚候选。目标一次前向处理 root 和 k 枚候选，接受最长一致前缀，并保留下轮 root。因此：

- k 是 root 之后的候选数；验证块宽度恰为 k+1。
- 正常完整轮最多提交 k+1 枚 token；失配位置的修正 token 留到下一轮提交。
- k=0 使用同一执行循环，提交一枚 root，构成 AR 基线。
- 最后一枚已知 root 或 root=EOS 时直接提交，不再作无用目标前向。
- 所有实际输出均受首个 EOS 和剩余输出预算约束。

代码不改变目标 argmax 的接受规则。有限精度的实际输出一致性由逐请求记录检验，不以数学论证代替 GPU 观测。

## 2. 前缀推进模型

固定请求剖面，令 A 是可连续接受的候选数。对暂不考虑轮内 EOS 的完整轮，定义匹配长度桶 b 下的 S_j=P(A>=j | b)，S_0=1。实现中的接受统计在同一剖面内跨上下文长度共享，成本则按上下文长度桶 L 单独标定；这两种分组不能混写成已实现的联合条件估计。剩余输出预算为 r，允许深度 k<=r-1，则

\[
Y_k=E[\text{有效推进}]=1+\sum_{j=1}^{k}S_j.
\]

证明：逐样本有 min(A,k)=sum_{j=1}^k 1[A>=j]，取期望并加上 root。若有 EOS，应将事件改为“接受至 j 且未在此前终止”；当前预测器使用无轮内 EOS 近似，执行器及时间账本始终按实际 EOS 截断，不据此给出 EOS 感知最优性保证。

观察到 proposed=p、matched=m 的一轮，只能更新 j<=min(m+1,p) 的条件接受概率：前 m 个为成功，若 m<p，则第 m+1 个为失败；后面的候选没有被有效验证，不能计为失败。代码对条件概率 q_j=P(A>=j | A>=j-1,b) 作 Beta(1,1) 平滑，并用 S_j=prod_{i=1}^j q_i 重建前缀概率。这保证 S_j 单调不增。Beta 平滑属于预测方法，不解释成自适应采样下的置信界。

## 3. 收益和边际扩展条件

令 C_k 是同一执行路径、同一长度桶内一轮的预期总成本，包括查找、控制、块验证和状态维护。成本微基准主要测验证及查找，未计入的残差通过实测端到端误差展示。候选已查找后，选择 k=0 也已经支付查找成本，因此共同开销必须加到所有动作上。

在同一稳态单元内，轮成本和推进量具有平稳遍历的比值极限且均值有限、推进均值为正时，单位 token 长期成本为

\[
R_k=\frac{E[C_k]}{E[Y_k]},
\]

而非 E[C_k/Y_k]；满足更新过程条件时也可用更新报酬定理得到该式。相对纯 AR 单步成本 t_1，翻正条件为 C_k<t_1 Y_k。这是成本模型的直接推论；候选来源、缓存状态、上下文长度或计时范围改变后，必须代入相应成本。

**命题 1：边际扩展判据。** 设增加一枚候选带来的预期成本为 Delta C=C_{k+1}-C_k，则

\[
R_{k+1}<R_k
\iff
\Delta C<R_k S_{k+1}.
\]

证明：将 (C_k+Delta C)/(Y_k+S_{k+1})<C_k/Y_k 交叉相乘即可。因此，接受率相同并不足以决定是否继续扩展；新增候选的前缀存活概率和验证边际成本共同决定收益。没有假定 C 随 k 线性，也没有把 beta 当作跨 k 常数。

**命题 2：指定动作的不可行性。** 在剩余预算 r 下，若 C_k>=t_1 min(k+1,r)，即使每枚候选都被接受，该动作也不能优于纯 AR。这只排除所标定的动作和上下文单元，不推出全部长上下文或全部 k 不可加速。

实现直接枚举已标定深度，最小化预测 R_k，不要求边际曲线单峰。available 和 r-1 都限制可选深度；缺少候选时使用 k=0。

## 4. 估计误差与选择损失

**命题 3：单轮成本选择的误差传播。** 对有限动作集合，若每个动作满足 |C_hat-C|<=delta、|S_hat_j-S_j|<=epsilon_j，且 Y、Y_hat>=1，则

\[
|\hat R_k-R_k|
\le \frac{\delta}{\hat Y_k}
+\frac{C_k\sum_j\epsilon_j}{Y_k\hat Y_k}
\le \delta+C_k\sum_j\epsilon_j.
\]

若所有动作的上式界均不超过 e，则以预测成本比选出的动作 a_hat 相对真实成本比最小动作 a_star 的损失至多为 2e。

证明：在 C_hat/Y_hat-C/Y 中加减 C/Y_hat，使用三角不等式；再利用 R(a_hat)<=R_hat(a_hat)+e<=R_hat(a_star)+e<=R(a_star)+2e。

这个界要求外部给出的误差界确实成立，不把有限校准样本自动当作已满足条件。实验对应检验成本预测误差、推进量预测误差，以及动作排序错误造成的实际时间损失。

## 5. 有限请求成本

代码分别记录 setup、prefill、decode 和总时间。若请求产生 N 枚有效 token，其成本写成

\[
T(N)=T_{\rm setup}+T_{\rm prefill}+\sum_{t=1}^{J(N)}C_{a_t}+T_{\rm terminal}.
\]

这一表达用于记录实际成本；稳态 R_k 不能直接代替短请求总时间。第一轮 GPU 实验同时报告 decode speedup 和 total speedup，并改变输出预算 32/128/512，检验收益能否摊销初始化。当前算法是逐轮选择器，不声称整请求动态规划最优。

## 6. 理论与实验逐项对应

| 推导对象 | 观测量 | 对照/消融 |
|---|---|---|
| S_j 的条件差异 | 匹配长度分组的接受前缀曲线 | pooled 去掉匹配长度分组 |
| Delta C 与 S 的共同作用 | 块宽度成本、选中 k 分布、实际推进 | fixed2/4/8、heuristic、no_cost |
| 预测误差导致的选择损失 | 成本/推进预测与实测、深度选择 | 冻结校准，独立 eval |
| 初始化摊销 | setup/prefill/decode/total 四种时间 | 输出预算与上下文长度扫描 |

## 参考来源

1. Leviathan et al. [Fast Inference from Transformers via Speculative Decoding, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)：标准验证、每轮推进与成本分析。
2. Mamou et al. / Hugging Face. [Faster Assisted Generation with Dynamic Speculation, 2024](https://huggingface.co/blog/dynamic_speculation_lookahead)：动态候选长度基线。
3. [vLLM 官方推测解码文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/)：免草稿 n-gram 路径的独立执行器参照。
4. [Not-a-Bandit / HedgeSpec, ICLR 2026](https://arxiv.org/abs/2510.20064)：接受反馈与多草稿选择的相关工作。
5. [SpecRouter, 2026](https://arxiv.org/abs/2612.00644)：推进量与部署成本分离建模的强相关对照。
