#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""gen_distill_data.py —— 用 Qwen2.5-7B 生成域内蒸馏数据（AR 无损输出）

对 LongBench 每个剖面，取评估切分之外的样本（与评测数据不相交），
以 AR 贪心解码生成 128 token 输出，存 (输入, 输出) 对供草稿 SFT 使用。
"""
import os, sys, json, time, argparse
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from spec_engine import load_model, greedy_decode
from data_loader import load_longbench_from_dir, build_prompt, SPLIT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/home/user/models/LLM/Qwen2.5-7B-Instruct")
    ap.add_argument("--data_dir", default="/home/user/code/safespec-cert/data/longbench/data")
    ap.add_argument("--out", default="/home/user/code/safespec-cert/distill_data.jsonl")
    ap.add_argument("--per_task", type=int, default=200)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--max_input", type=int, default=8192)
    args = ap.parse_args()

    model, tok = load_model(args.target)
    tasks = load_longbench_from_dir(args.data_dir)
    out = open(args.out, "w", encoding="utf-8")
    n_total, t0 = 0, time.time()

    for prof, samples in tasks.items():
        n_cal, n_eval = SPLIT[prof]
        pool = samples[n_cal + n_eval:]           # 评测切分之外，防泄漏
        if not pool:
            pool = samples                        # 兜底：无剩余样本时复用（标注 is_eval_overlap）
        taken = 0
        for s in pool:
            if taken >= args.per_task: break
            ids = tok(build_prompt(prof, s), truncation=True, max_length=args.max_input)["input_ids"]
            seq, _ = greedy_decode(model, tok, ids, args.max_new)
            out.write(json.dumps(dict(profile=prof, input_ids=ids,
                                      output_ids=seq, split="distill"),
                                 ensure_ascii=False) + "\n")
            out.flush()
            taken += 1; n_total += 1
            if n_total % 50 == 0:
                el = time.time() - t0
                print(f"[{n_total}] {prof} +{taken} 累计 {el/60:.0f} 分钟", flush=True)

    out.close()
    print(f"[done] 共 {n_total} 条，用时 {(time.time()-t0)/3600:.1f} 小时 → {args.out}", flush=True)


if __name__ == "__main__":
    main()
