#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""train_distill_sft.py —— 用 7B 的 AR 输出蒸馏微调 0.5B 草稿（全参，loss 仅计输出段）"""
import os, sys, json, time, math, argparse
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import torch
from torch.utils.data import Dataset, DataLoader

BASE = "/home/user/code/safespec-cert"
MODEL = "/home/user/models/LLM/Qwen2.5-0.5B-Instruct"
DATA = os.path.join(BASE, "distill_data.jsonl")
OUT = os.path.join(BASE, "draft_distilled")


class PairData(Dataset):
    def __init__(self, path, tok, max_len=8192):
        self.items = []
        skipped = 0
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            inp, outp = r["input_ids"], r["output_ids"]
            if len(inp) + len(outp) > max_len:
                inp = inp[-(max_len - len(outp)):]      # 保留最近上下文
            if len(outp) < 8:
                skipped += 1
                continue
            self.items.append((inp, outp))
        self.tok = tok
        print(f"[data] {len(self.items)} 条（跳过过短 {skipped}）", flush=True)

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


def collate(batch, pad_id):
    """batch=1 使用：拼接 input+output，labels 仅 output 段"""
    inp, outp = batch[0]
    ids = torch.tensor([inp + outp], dtype=torch.long)
    labels = torch.tensor([[-100] * len(inp) + outp], dtype=torch.long)
    attn = torch.ones_like(ids)
    return ids, labels, attn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--log", default=os.path.join(BASE, "sft_train.log"))
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()

    ds = PairData(DATA, tok)
    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id or 0))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = math.ceil(len(loader) / args.accum) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.03), total_steps)

    logf = open(args.log, "a", encoding="utf-8")
    model.train()
    step, acc_loss, t0 = 0, 0.0, time.time()
    for ep in range(args.epochs):
        for ids, labels, attn in loader:
            ids, labels, attn = ids.cuda(), labels.cuda(), attn.cuda()
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
            loss = out.loss / args.accum
            loss.backward()
            acc_loss += out.loss.item()
            step += 1
            if step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                if (step // args.accum) % 20 == 0:
                    msg = f"[ep{ep} step{step//args.accum}/{total_steps//args.accum}] loss={acc_loss/args.accum:.4f} lr={sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s"
                    print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
                acc_loss = 0.0
        ck = os.path.join(OUT, f"ep{ep}")
        model.save_pretrained(ck); tok.save_pretrained(ck)
        print(f"[save] {ck}", flush=True); logf.write(f"[save] {ck}\n"); logf.flush()
    logf.close()
    print("[done] 训练完成", flush=True)


if __name__ == "__main__":
    main()
