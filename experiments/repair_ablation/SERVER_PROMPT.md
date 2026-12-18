# 服务器端运行提示词

把下方内容直接交给有实验室服务器访问权限的编程助手。

---

请在实验室服务器上实际完成一次 SafeSpec 增量回退调度的配对消融。仓库为 https://github.com/Tristan156/safespec-raise ，读取 main 分支的 experiments/repair_ablation/README.md。目标是测出合并回退相对分离回退实际节省的解码时间，并交代两者相对 AR 的表现。

1. 使用独立干净目录检出 main，记录 git rev-parse HEAD。保留服务器上所有已有修改和结果。先定位原实验的 Python 环境、Qwen2.5-7B-Instruct 本地权重、LongBench 原版四个任务文件，优先沿用原模型快照。检查调度器分配和 nvidia-smi，仅使用已经分配给本任务的空闲 A100，保留 CUDA_VISIBLE_DEVICES。不要停止其他进程、改动共享环境或下载新权重。
2. 从仓库根目录执行下列命令，将两个路径换成查到的实际目录。入口会自动做 CPU 检查、4 条试跑，再做 80 条正式评测。若暂时缺少 GPU、权重或数据，先执行 python -B experiments/repair_ablation/run_main.py --check-only，说明哪个条件尚未满足。不要用其他数据或模拟计时替代。

```bash
export TARGET=/actual/path/to/Qwen2.5-7B-Instruct
export DATA=/actual/path/to/LongBench/data
python -B experiments/repair_ablation/run_main.py
```

3. 只跑 main_clean 主组。每任务 20 条，K=8，FP16、SDPA、贪心生成，原标定冻结，使用 enumerate，种子 42。ar、merged、split 在同一张卡上依次运行，每条请求轮换顺序跑三遍。不得加模型、重新标定、固定输出、变更样本、筛选结果或只挑最快一遍。若运行中断，保存故障与已有记录。排除故障后换新目录完整重跑。
4. 等待正式运行结束。用下列命令复核，参数为入口打印的 Run directory，末尾不加 formal。确认 80 条独立请求、240 组配对、三路齐全。试跑不纳入结果。缺行、错序或核验失败时停止结论撰写，报告错误和进度。

```bash
python -B experiments/repair_ablation/run_main.py --verify-only /actual/path/to/run
```

5. 用中文返回实际提交号、GPU、软件版本、模型快照标识、运行目录、完整 report.md 与 formal/summary.json。先报解码阶段 split/merged、95% 区间、两路耗时与节省百分比，再报含预填充的总时间以及 AR 对照。列出每遍调用数、生成词元数、轨迹不同的请求数、两路输出与轨迹均一致的请求数、各路与 AR 一致的请求数。若区间包含 1，明确说明时间收益尚不确定。若合并更慢，原样报告负值。历史 17.1% 只对应固定轨迹下的调用数减少，不能用作实测加速率。
6. 以两三句话给出可用于论文正文的结论，区分调用数变化、解码耗时变化和含预填充的总耗时变化。若轨迹或输出改变，说明变化范围。保留 manifest.json、paired.jsonl、日志和原始输入在服务器本地，本次不上传数据、不提交代码、不修改论文。
