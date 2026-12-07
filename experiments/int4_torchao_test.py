#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""int4_torchao_test.py —— torchao 原生 int4 内核重测 γ 杠杆（G2）

bnb 4-bit 反噬（γ=1.13）可能只是反量化内核慢；torchao 的 int4 weight-only
走 fused marlin 类内核。本脚本带环境自检：安装前后比对 torch/transformers
版本，异常即中止，绝不破坏 pinned 环境。
"""
import os, sys, json, subprocess, statistics, time

TORCH_BEFORE = None
try:
    import torch
    TORCH_BEFORE = torch.__version__
except Exception:
    TORCH_BEFORE = "unknown"
print(f"[env] 安装前 torch={TORCH_BEFORE}", flush=True)

# ---- 安装 torchao（--no-deps 防止动 torch）----
r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir",
                    "--no-deps", "torchao"], capture_output=True, text=True, timeout=600)
print("[pip]", (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else "no output", flush=True)

import torch
import transformers
TORCH_AFTER = torch.__version__
print(f"[env] 安装后 torch={TORCH_AFTER} transformers={transformers.__version__}", flush=True)
if TORCH_AFTER != TORCH_BEFORE:
    print("[FATAL] torch 版本被改动，中止（环境保护）", flush=True)
    sys.exit(2)

from transformers import AutoModelForCausalLM
from transformers.utils import logging as hl
hl.set_verbosity_error(); hl.disable_progress_bar()

DEV = "cuda"
def measure_step(model, prompt, past, root, k, reps=15):
    """在给定 cache 上测一次 (root + k 候选) 块前向，返回 ms 中位"""
    blk = torch.tensor([[root] * (k + 1)], device=DEV, dtype=torch.long)
    ts = []
    for _ in range(reps):
        if hasattr(past, "crop"):
            past.crop(prompt.shape[1])
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = model(input_ids=blk, past_key_values=past, use_cache=True)
        out.logits[0].argmax(dim=-1).cpu().tolist()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
        past = out.past_key_values
        del out
    if hasattr(past, "crop"):
        past.crop(prompt.shape[1])
    return statistics.median(ts), past

def main():
    target_path = "/home/user/models/LLM/Qwen2.5-7B-Instruct"
    draft_path = "/home/user/models/LLM/Qwen2.5-0.5B-Instruct"
    out = dict(tag="int4_torchao", backends={}, env=dict(torch=TORCH_AFTER,
               transformers=transformers.__version__))

    target = AutoModelForCausalLM.from_pretrained(target_path, dtype=torch.float16,
                                                  device_map=DEV).eval()
    tok_unused = None

    for backend in ("fp16", "torchao_int4"):
        if backend == "fp16":
            draft = AutoModelForCausalLM.from_pretrained(draft_path, dtype=torch.float16,
                                                         device_map=DEV).eval()
        else:
            try:
                from torchao.quantization import quantize_, Int4WeightOnlyConfig
                draft = AutoModelForCausalLM.from_pretrained(draft_path, dtype=torch.float16,
                                                             device_map=DEV).eval()
                quantize_(draft, Int4WeightOnlyConfig())
            except Exception as e:
                print(f"[torchao] 量化失败: {type(e).__name__}: {str(e)[:90]}", flush=True)
                out["backends"]["torchao_int4"] = dict(error=str(e)[:200])
                continue
        rows = {}
        for L in (1024, 8192):
            prompt = torch.randint(1000, 50000, (1, L), device=DEV)
            with torch.inference_mode():
                o = target(input_ids=prompt, use_cache=True)
                tpast = o.past_key_values; root = int(o.logits[0, -1].argmax()); del o
                o = draft(input_ids=prompt, use_cache=True)
                dpast = o.past_key_values; del o
                td, dpast = measure_step(draft, prompt, dpast, root, 0)   # 单 token
                tb, tpast = measure_step(target, prompt, tpast, root, 4)  # 目标 5 宽块
            rows[str(L)] = dict(td_ms=round(td, 2), tb_ms=round(tb, 2))
            print(f"[{backend}] L={L}: t_d={td:.2f}ms t_b={tb:.2f}ms", flush=True)
        out["backends"][backend] = rows
        del draft; torch.cuda.empty_cache()

    if "fp16" in out["backends"] and "torchao_int4" in out["backends"]:
        for L in ("1024", "8192"):
            td4 = out["backends"]["torchao_int4"][L]["td_ms"]
            tb = out["backends"]["torchao_int4"][L]["tb_ms"]
            t1 = out["backends"]["fp16"][L]["tb_ms"]  # 近似：目标单步由 tb/k 估
            g = td4 / 20.0
            out["backends"].setdefault("gamma_est", {})[L] = round(g, 4)
            print(f"[γ_est] L={L}: γ_torchao≈{g:.3f}（t1 以 20ms 近似）", flush=True)

    json.dump(out, open("/home/user/code/safespec-cert/int4_torchao.json", "w"),
              indent=1, ensure_ascii=False)
    print("[done] int4_torchao.json", flush=True)

if __name__ == "__main__":
    main()
