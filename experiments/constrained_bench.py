#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""constrained_bench.py —— 第三层对照：无约束 vs 风险约束的块级选择

策略：ar / fixed4 / cost_aware(无约束) / constrained(预算+conformal尾风险+TV质量门)
校准共享（成本表 + survival + TV 账本 + conformal 残差），eval 冻结、逐请求配对。
TV 打标：校准请求上逐提交位置捕获 softmax，exact_tv_topk 精确计算。
"""
import sys, json, time, statistics, argparse
sys.path.insert(0, "/home/user/code/safespec-cert")
from pathlib import Path
ROOT = Path("/home/user/code/safespec-cert")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from experiments.lookup_bench import (load_requests, length_bucket, measure_costs,
                                      _sync, AcceptanceHeuristic)
from safespec.lookup_engine import _crop_cache
from safespec.lookup_engine import SuffixIndex
from safespec.cost_aware_policy import CostTable, SurvivalEstimator, CostAwarePolicy
from safespec.constrained_policy import (ConstrainedPolicy, TVLedger,
                                         conformal_quantile, exact_tv_topk)
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hl
hl.set_verbosity_error(); hl.disable_progress_bar()


@torch.inference_mode()
def tv_label_decode(model, prompt_ids, max_new_tokens, eos_ids, K=8,
                    max_k=8, min_match=2, max_match=8):
    """校准用：与 decode_lookup 同环，但逐提交位置捕获 softmax 并记精确 TV。"""
    device = next(model.parameters()).device
    tv = TVLedger()
    prompt = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)
    index = SuffixIndex(prompt_ids, min_match, max_match)
    output = model(input_ids=prompt, past_key_values=None, use_cache=True)
    past = output.past_key_values
    pending = int(output.logits[0, -1].argmax().item())
    probs = torch.softmax(output.logits[0, -1], dim=-1)
    del output
    tv.record(0, exact_tv_topk(probs.tolist(), K))
    generated, rounds = [], []
    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        if remaining == 1 or pending in eos_ids:
            generated.append(pending); break
        index.append(pending)
        avail_tokens, bucket = index.propose(min(max_k, remaining - 1))
        for pos, t in enumerate(avail_tokens):
            if t in eos_ids:
                avail_tokens = avail_tokens[:pos + 1]; break
        chosen = len(avail_tokens)
        block = torch.tensor([[pending] + avail_tokens[:chosen]], device=device,
                             dtype=torch.long)
        output = model(input_ids=block, past_key_values=past, use_cache=True)
        past = output.past_key_values
        logits = output.logits[0]
        predictions = logits.argmax(dim=-1).tolist()
        matched = 0
        while matched < chosen and avail_tokens[matched] == predictions[matched]:
            matched += 1
        for pos in range(min(matched + 1, chosen)):
            probs = torch.softmax(logits[pos], dim=-1)
            tv.record(bucket, exact_tv_topk(probs.tolist(), K))
        del logits, output
        committed = [pending] + avail_tokens[:matched]
        for pos, t in enumerate(committed):
            if t in eos_ids:
                committed = committed[:pos + 1]; break
        generated.extend(committed)
        past = _crop_cache(past, len(prompt_ids) + len(generated))
        index.extend(committed[1:])
        if committed[-1] in eos_ids or len(generated) >= max_new_tokens:
            break
        pending = predictions[matched]
    return tv, len(generated)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="/home/user/models/LLM/Qwen2.5-7B-Instruct")
    ap.add_argument("--data-dir", default="/home/user/code/safespec-cert/data/longbench/data")
    ap.add_argument("--profiles", default="lcc,repobench-p")
    ap.add_argument("--prompts-jsonl", default=None)
    ap.add_argument("--out", default="/home/user/code/safespec-cert/constrained_bench.jsonl")
    ap.add_argument("--methods", default="ar,fixed4,cost_aware,constrained")
    ap.add_argument("--calib-limit", type=int, default=6)
    ap.add_argument("--eval-limit", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-input", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--context-buckets", default="2048,8192,32768")
    ap.add_argument("--tv-cap", type=float, default=0.5)
    ap.add_argument("--budget-allowance", type=float, default=1.5)
    ap.add_argument("--tau-ratio", type=float, default=1.5)
    ap.add_argument("--conformal-alpha", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.quick = False

    import random
    random.seed(args.seed); torch.manual_seed(args.seed)
    bounds = sorted(set(int(x) for x in args.context_buckets.split(",")))
    methods = args.methods.split(",")
    requests = load_requests(args)

    model = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.float16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(args.target)
    raw_eos = getattr(model.generation_config, "eos_token_id", None)
    eos_ids = () if raw_eos is None else tuple(raw_eos if isinstance(raw_eos, (list, tuple)) else [raw_eos])
    for row in requests:
        row["prompt_ids"] = tok(row["prompt"], truncation=True,
                                max_length=args.max_input)["input_ids"]
        row["context_length"] = len(row["prompt_ids"])
        row["context_bucket"] = length_bucket(row["context_length"], bounds)

    out_f = open(args.out, "x", encoding="utf-8")
    def write(rec):
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n"); out_f.flush()

    # ---------- 校准：成本表 + survival + TV 账本 + conformal 残差 ----------
    cal_started = time.perf_counter()
    cost_tables, estimators, tv_ledgers, resid = {}, {}, {}, []
    cal_rows = [r for r in requests if r["split"] == "calib"]
    for prof in sorted({r["profile"] for r in cal_rows}):
        rows_p = [r for r in cal_rows if r["profile"] == prof][:args.calib_limit]
        costs = {}
        for r in rows_p:
            mc = measure_costs(model, r["prompt_ids"], args.max_k, 1, 3, 2, 8)
            b = r["context_bucket"]
            costs.setdefault(b, []).append(mc)
        merged = {}
        for b, mcs in costs.items():
            med = {k: statistics.median([m["target_ms"][k] for m in mcs])
                   for k in mcs[0]["target_ms"]}
            merged[b] = CostTable(med, lookup_ms=statistics.median(
                [m["lookup_ms"] for m in mcs]))
        cost_tables[prof] = merged

        est = SurvivalEstimator(1.0, 1.0)
        tvl = TVLedger()
        for r in rows_p:
            tv, n_gen = tv_label_decode(model, r["prompt_ids"], args.max_new_tokens,
                                        eos_ids, K=args.max_k)
            for b, vals in tv.tvs.items():
                for v in vals:
                    tvl.record(b, v)
        tv_ledgers[prof] = tvl

        # conformal 残差：预测完成 vs 实际——用部署同款 decode_lookup（无 TV 开销）
        from safespec.lookup_engine import decode_lookup
        for r in rows_p:
            pred_ms = args.max_new_tokens * merged[r["context_bucket"]].cost(0)
            t0 = time.perf_counter()
            decode_lookup(model, r["prompt_ids"], args.max_new_tokens, eos_ids, max_k=0)
            resid.append(pred_ms - (time.perf_counter() - t0) * 1000)
        estimators[prof] = est
    calib_seconds = time.perf_counter() - cal_started
    cq = conformal_quantile(resid, args.conformal_alpha)
    print(f"[calib] {calib_seconds:.0f}s | conformal q̂={cq:.0f}ms (α={args.conformal_alpha})",
          flush=True)

    # ---------- eval：冻结证据，逐请求配对 ----------
    eval_rows = [r for r in requests if r["split"] == "eval"]
    results = {}
    for r in eval_rows:
        prof = r["profile"]
        bucket = r["context_bucket"]
        costs = cost_tables[prof]
        est = SurvivalEstimator(1.0, 1.0)   # 冻结：eval 期间不更新（与 bench 默认一致）
        tvl = tv_ledgers[prof]
        ar_pred = args.max_new_tokens * costs[bucket].cost(0)
        policies = {}
        if "cost_aware" in methods:
            policies["cost_aware"] = CostAwarePolicy(costs[bucket], est)
        if "constrained" in methods:
            policies["constrained"] = ConstrainedPolicy(
                costs[bucket], est, tvl, tv_cap=args.tv_cap,
                ar_prediction_ms=ar_pred, budget_allowance=args.budget_allowance,
                conformal_q_ms=cq, tau_ratio=args.tau_ratio)
        per = {}
        for m in methods:
            ts, tps = [], []
            for rep in range(args.repeats):
                if m == "ar":
                    mk = 0
                elif m.startswith("fixed"):
                    mk = int(m[5:])
                else:
                    mk = args.max_k
                if m in ("cost_aware", "constrained"):
                    policies[m].reset()
                torch.cuda.synchronize(); t0 = time.perf_counter()
                # 复用 decode_lookup：choose_k 闭包接策略；observe 记账
                from safespec.lookup_engine import decode_lookup
                pol = policies.get(m)
                res = decode_lookup(
                    model, r["prompt_ids"], args.max_new_tokens, eos_ids,
                    choose_k=(pol.choose if pol else
                              (lambda a, rm, b: min(mk, a, max(rm - 1, 0)))),
                    max_k=mk,
                    observe=(pol.observe if (pol is not None and m == "constrained") else None),
                    record_rounds=False)
                dt = time.perf_counter() - t0
                ts.append(dt); tps.append(dt / max(len(res["tokens"]), 1) * 1000)
            per[m] = dict(t_med=round(statistics.median(ts), 3),
                          tpot_med=round(statistics.median(tps), 1),
                          n_tokens=len(res["tokens"]))
        results[r["id"]] = per
        write(dict(schema="constrained.v1", id=r["id"], profile=prof,
                   bucket=bucket, per=per))
        line = f"[{prof}/{r['id']}] " + " ".join(
            f"{m}={per[m]['t_med']}s" for m in methods)
        print(line, flush=True)

    # ---------- 汇总 ----------
    print("\n=== 汇总（相对 ar 的墙钟比，<1 为加速）===")
    print(f"{'方法':14s}{'中位总时':>10s}{'中位TPOT':>10s}{'vs ar':>8s}")
    for m in methods:
        ts = [results[k][m]["t_med"] for k in results]
        tp = [results[k][m]["tpot_med"] for k in results]
        ta = [results[k]["ar"]["t_med"] for k in results]
        ratio = statistics.median(ts) / statistics.median(ta) if ta else 0
        print(f"{m:14s}{statistics.median(ts):10.3f}{statistics.median(tp):10.1f}"
              f"{ratio:8.3f}")
    print(f"\n[done] {args.out} | 校准 {calib_seconds:.0f}s | conformal q̂={cq:.0f}ms")


if __name__ == "__main__":
    main()
