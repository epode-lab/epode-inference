#!/usr/bin/env python3
"""profile_decode.py CKPT CONFIG TOKENIZER TEXT_DIR OUT_JSON - per-kernel GPU time of one decode step (torch.profiler / CUPTI).

For each batch size in PROF_BS (default 1,32,256) and prompt length DEC_T: kernel time of generate(129 new) minus generate(1 new),
divided by 128, so prefill drops out. Reports kernels per step, GPU-busy time per step and the wall time per step; wall minus busy
is the time the GPU sits idle between kernels (launch latency)."""
import collections
import glob
import json
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
from load import load_odyssey  # noqa: E402

ckpt, config, tokenizer, text_dir, out = sys.argv[1:6]
model, tok = load_odyssey(ckpt, config, tokenizer)
ids = []
for f in sorted(glob.glob(os.path.join(text_dir, "*.jsonl"))):
    for line in open(f):
        ids += tok(json.loads(line)["text"])["input_ids"] + [tok.eos_token_id]
    if len(ids) > 400_000:
        break
ids = torch.tensor(ids)
T = int(os.environ.get("DEC_T", "512"))


def run(x, n):
    with torch.no_grad():
        model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False, pad_token_id=0, eos_token_id=-1)


def kernels(x, n):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        run(x, n)
        torch.cuda.synchronize()
    agg = collections.defaultdict(lambda: [0, 0.0])
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            agg[e.name][0] += 1
            agg[e.name][1] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
    return agg


def wall(x, n):
    torch.cuda.synchronize(); t = time.time(); run(x, n); torch.cuda.synchronize(); return time.time() - t


res = {}
for b in [int(v) for v in os.environ.get("PROF_BS", "1,32,256").split(",")]:
    x = ids[100000:100000 + b * T].view(b, T).cuda()
    run(x, 8)
    ms = min((wall(x, 129) - wall(x, 1)) / 128 * 1000 for _ in range(2))
    a129, a1 = kernels(x, 129), kernels(x, 1)
    rows = []
    for k, (c, us) in a129.items():
        c1, us1 = a1.get(k, (0, 0.0))
        dc, dus = (c - c1) / 128, (us - us1) / 128
        if dc > 0 or dus > 0.5:
            rows.append((k[:90], round(dc, 2), round(dus, 1)))
    rows.sort(key=lambda r: -r[2])
    busy = sum(r[2] for r in rows) / 1000
    res[f"bs{b}"] = dict(wall_ms=round(ms, 3), busy_ms=round(busy, 3), idle_ms=round(ms - busy, 3),
                         kernels_per_step=round(sum(r[1] for r in rows)), top=rows[:40])
    print(f"bs{b} wall {ms:.3f} ms busy {busy:.3f} ms kernels/step {res[f'bs{b}']['kernels_per_step']}", flush=True)
    for r in rows[:25]:
        print("   ", r, flush=True)
json.dump(res, open(out, "w"), indent=1)
