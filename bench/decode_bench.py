#!/usr/bin/env python3
"""decode_bench.py CKPT CONFIG TOKENIZER TEXT_DIR OUT_JSON - prefill and decode speed of Odyssey with the EPODE_* switches in the environment.

Prompts are real text (every *.jsonl file in TEXT_DIR, field "text"), DEC_T tokens long (default 512).
Decode time per step = (t(generate 129 new tokens) - t(generate 1 new token)) / 128, so prefill is excluded; best of DEC_REPEAT
(default 2) repeats, all repeats kept in "samples_ms". The result file also records the environment (bench/record.py).
Batch sizes: DEC_BS (default 1,8,32,64,128,256); peak GPU memory per batch size, out-of-memory recorded as oom.
Prefill: forward over 8 x 1024 tokens with the last position's logits only (as a server prefill and vLLM's), tokens / s.
"""
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load_odyssey  # noqa: E402
from record import capture_env, summarize  # noqa: E402

ckpt, config, tokenizer, text_dir, out = sys.argv[1:6]
model, tok = load_odyssey(ckpt, config, tokenizer)
ids = []
for f in sorted(glob.glob(os.path.join(text_dir, "*.jsonl"))):
    for line in open(f):
        ids += tok(json.loads(line)["text"])["input_ids"] + [tok.eos_token_id]
    if len(ids) > 2_000_000:
        break
ids = torch.tensor(ids)


def batch(b, t, off=0):
    return ids[off:off + b * t].view(b, t).cuda()


def gen(x, n):
    torch.cuda.synchronize()
    t = time.time()
    with torch.no_grad():
        model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False, pad_token_id=0, eos_token_id=-1)
    torch.cuda.synchronize()
    return time.time() - t


res = dict(env={k: v for k, v in os.environ.items() if k.startswith("EPODE_")}, environment=capture_env(), prefill={}, decode={})
REP = int(os.environ.get("DEC_REPEAT", "2"))
with torch.no_grad():
    x = batch(8, 1024, 1000)
    for _ in range(2):
        model(input_ids=x, logits_to_keep=1)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(3):
        model(input_ids=x, logits_to_keep=1)
    torch.cuda.synchronize()
    res["prefill"]["8x1024_tok_s"] = round(3 * 8 * 1024 / (time.time() - t))
T = int(os.environ.get("DEC_T", "512"))
res["weights_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
for b in [int(v) for v in os.environ.get("DEC_BS", "1,8,32,64,128,256").split(",")]:
    x = batch(b, T, 200000)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        gen(x, 8)
        reps = [(gen(x, 129) - gen(x, 1)) / 128 * 1000 for _ in range(REP)]
        ms = min(reps)
        res["decode"][f"bs{b}"] = dict(ms_per_step=round(ms, 2), gen_tok_s=round(b * 1000 / ms, 1),
                                       peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                       samples_ms=summarize(reps)["samples"])
    except torch.OutOfMemoryError:                     # record and go on with the next batch size
        res["decode"][f"bs{b}"] = dict(oom=True)
    del x
    print("decode", b, res["decode"][f"bs{b}"], flush=True)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
