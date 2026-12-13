#!/usr/bin/env python3
"""profile_prefill.py CKPT CONFIG TOKENIZER TEXT_DIR OUT_JSON - per-kernel GPU time of a prefill forward (B x T tokens, PREFILL_SHAPE
default 8x1024) with the EPODE_* switches in the environment, plus the wall-clock tokens / s."""
import collections, glob, json, os, sys, time
import torch
from torch.profiler import ProfilerActivity, profile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
from load import load_odyssey  # noqa: E402

ckpt, config, tokenizer, text_dir, out = sys.argv[1:6]
B, T = (int(v) for v in os.environ.get("PREFILL_SHAPE", "8x1024").split("x"))
model, tok = load_odyssey(ckpt, config, tokenizer)
ids = []
for f in sorted(glob.glob(os.path.join(text_dir, "*.jsonl"))):
    for line in open(f):
        ids += tok(json.loads(line)["text"])["input_ids"] + [tok.eos_token_id]
    if len(ids) > B * T + 10:
        break
x = torch.tensor(ids[:B * T]).view(B, T).cuda()
with torch.no_grad():
    for _ in range(2):
        model(input_ids=x, logits_to_keep=1)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(3):
        model(input_ids=x, logits_to_keep=1)
    torch.cuda.synchronize(); tok_s = 3 * B * T / (time.time() - t)
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        model(input_ids=x, logits_to_keep=1); torch.cuda.synchronize()
agg = collections.defaultdict(lambda: [0, 0.0])
for e in p.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        agg[e.name][0] += 1; agg[e.name][1] += e.device_time_total
rows = sorted(((k[:90], c, round(us)) for k, (c, us) in agg.items()), key=lambda r: -r[2])
res = dict(shape=f"{B}x{T}", tok_s=round(tok_s), busy_ms=round(sum(r[2] for r in rows) / 1000, 2), top=rows[:30])
print("PREFILL", B, T, "tok/s", res["tok_s"], "busy ms", res["busy_ms"], flush=True)
for r in rows[:22]:
    print("   ", r, flush=True)
json.dump(res, open(out, "w"), indent=1)
