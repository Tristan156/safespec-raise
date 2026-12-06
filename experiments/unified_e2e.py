#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""unified_e2e.py —— 统一执行协议下的 Llama lcc 端到端测量（审阅第 1+2 项）

用 HF assisted generation（成熟动态草稿执行器）作为统一协议：
  * bonus token、EOS、KV、修正前向全部由 HF 内部处理
  * 固定深度：num_assistant_tokens=4，schedule="constant"
  * 同请求 AR 对照 + 无损一致性校验（token 级全等）
输出：墙钟中位加速比、接受长度、一致性、逐请求明细
"""
import os, sys, json, time, statistics, argparse
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, "/home/user/code/safespec-cert")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data_loader import load_longbench_from_dir, build_prompt, SPLIT

# ---- transformers 5.15 assisted-generation 对齐 bug 修复 ----
# get_candidates 每轮仅 crop(-1)，当本轮接受数 = k-1（无 bonus）时
# 主序列长度 == 草稿缓存长度，下一轮 prefill 0 token → RuntimeError。
# 处理：检测到缓存覆盖全输入时丢弃缓存，下一轮全量重 prefill（构造上保证正确）。
import transformers.generation.candidate_generator as _cgmod
_n_reprefill = [0]
_orig_upm = _cgmod.AssistedCandidateGenerator._update_past_and_masks
def _patched_upm(self, input_ids, remove_from_pkv=0, num_added_tokens=1):
    out = _orig_upm(self, input_ids, remove_from_pkv, num_added_tokens)
    pkv = self.assistant_kwargs.get("past_key_values", None)
    if pkv is not None and pkv.get_seq_length() >= input_ids.shape[1]:
        self.assistant_kwargs["past_key_values"] = None
        _n_reprefill[0] += 1
    return out
_cgmod.AssistedCandidateGenerator._update_past_and_masks = _patched_upm
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/home/user/models/LLM/Llama-3.1-8B-Instruct")
    ap.add_argument("--draft", default="/home/user/models/LLM/Llama-3.2-1B-Instruct")
    ap.add_argument("--profile", default="lcc")
    ap.add_argument("--data_dir", default="/home/user/code/safespec-cert/data/longbench/data")
    ap.add_argument("--out", default="/home/user/code/safespec-cert/unified_e2e_llama_lcc.json")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    target = AutoModelForCausalLM.from_pretrained(
        args.target, dtype=torch.float16, device_map="cuda").eval()
    draft = AutoModelForCausalLM.from_pretrained(
        args.draft, dtype=torch.float16, device_map="cuda").eval()
    tok = AutoTokenizer.from_pretrained(args.target)
    tok.pad_token = tok.eos_token

    tasks = load_longbench_from_dir(args.data_dir)
    n_cal, n_eval = SPLIT[args.profile]
    samples = tasks[args.profile][n_cal:n_cal + n_eval][:args.limit]
    print(f"[protocol] HF assisted generation | k={args.k} constant | "
          f"target={args.target.split('/')[-1]} draft={args.draft.split('/')[-1]}", flush=True)

    rows, t_ar_all, t_sp_all = [], [], []
    n_match = 0
    for i, s in enumerate(samples):
        prompt = build_prompt(args.profile, s)
        inputs = tok(prompt, return_tensors="pt", truncation=True,
                     max_length=8192).to("cuda")
        L = inputs["input_ids"].shape[1]

        torch.cuda.synchronize(); t0 = time.perf_counter()
        out_ar = target.generate(**inputs, max_new_tokens=args.max_new,
                                 do_sample=False)
        torch.cuda.synchronize(); t_ar = time.perf_counter() - t0

        torch.cuda.synchronize(); t0 = time.perf_counter()
        out_sp = target.generate(**inputs, max_new_tokens=args.max_new,
                                 do_sample=False, assistant_model=draft,
                                 num_assistant_tokens=args.k,
                                 num_assistant_tokens_schedule="constant")
        torch.cuda.synchronize(); t_sp = time.perf_counter() - t0

        gen_ar = out_ar[0][inputs["input_ids"].shape[1]:].tolist()
        gen_sp = out_sp[0][inputs["input_ids"].shape[1]:].tolist()
        match = (gen_ar == gen_sp)
        n_match += int(match)
        t_ar_all.append(t_ar); t_sp_all.append(t_sp)
        rows.append(dict(req=i, ctx=L, t_ar=round(t_ar, 3), t_spec=round(t_sp, 3),
                         speedup=round(t_ar / t_sp, 4), tokens=len(gen_ar),
                         lossless=match))
        print(f"[req{i:02d}] ctx={L} AR={t_ar:.2f}s spec={t_sp:.2f}s "
              f"sp={t_ar/t_sp:.3f}x lossless={'✓' if match else '✗'}", flush=True)

    sp_med = statistics.median(t_ar_all) / statistics.median(t_sp_all)
    sp_mean = statistics.mean(t_ar_all) / statistics.mean(t_sp_all)
    summary = dict(tag="unified_e2e", profile=args.profile, k=args.k,
                   executor="HF_assisted_generation_constant",
                   n=len(rows), speedup_median=round(sp_med, 4),
                   speedup_mean=round(sp_mean, 4),
                   t_ar_median=round(statistics.median(t_ar_all), 3),
                   t_spec_median=round(statistics.median(t_sp_all), 3),
                   lossless_frac=n_match / len(rows), n_repre=_n_reprefill[0],
                   rows=rows)
    json.dump(summary, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"\n=== {args.profile}（Llama 对，统一协议 k={args.k}）===")
    print(f"墙钟加速（中位）: {sp_med:.4f}x |（均值）: {sp_mean:.4f}x")
    print(f"无损一致性: {n_match}/{len(rows)}")
    print(f"[done] {args.out}", flush=True)


if __name__ == "__main__":
    main()
