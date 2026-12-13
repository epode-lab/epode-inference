#!/usr/bin/env python3
"""ref_ppl.py CKPT CONFIG TOKENIZER TEXT_DIR OUT_DIR - reference numbers for checking the llama.cpp port against PyTorch (BF16).

Writes OUT_DIR/text.txt (held-out documents joined by blank lines), then scores it exactly as llama-perplexity does: tokens of the
whole file in chunks of N_CTX (default 1024), the second half of each chunk scored (positions N_CTX/2 .. N_CTX-2 predict the next
token). Also greedy continuations (32 tokens) of a few prompts. Results in OUT_DIR/ref.json."""
import glob
import json
import math
import os
import sys

import torch

for k in ("EPODE_FP8", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_FAST_GEN", "EPODE_DEPLOY"):
    os.environ[k] = "0"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
from load import load_odyssey  # noqa: E402

ckpt, config, tokenizer, text_dir, out = sys.argv[1:6]
N_CTX, N_CHUNK = int(os.environ.get("N_CTX", "1024")), int(os.environ.get("N_CHUNK", "64"))
os.makedirs(out, exist_ok=True)
model, tok = load_odyssey(ckpt, config, tokenizer)
docs = []
for f in sorted(glob.glob(os.path.join(text_dir, "*.jsonl"))):
    for line in open(f):
        docs.append(json.loads(line)["text"])
    if sum(len(d) for d in docs) > 6 * N_CTX * N_CHUNK:
        break
text = "\n\n".join(docs)
open(os.path.join(out, "text.txt"), "w").write(text)
ids = tok(text)["input_ids"]
res = dict(n_tokens=len(ids), first_tokens=ids[:64])
nll, cnt, first = 0.0, 0, N_CTX // 2
with torch.no_grad():
    for j in range(min(N_CHUNK, len(ids) // N_CTX)):
        x = torch.tensor(ids[j * N_CTX:(j + 1) * N_CTX], device="cuda")[None]
        lp = torch.log_softmax(model(input_ids=x).logits[0].float(), -1)
        tgt = x[0, first + 1:]
        nll -= lp[first:N_CTX - 1].gather(-1, tgt[:, None]).sum().item(); cnt += tgt.numel()
res.update(ppl=math.exp(nll / cnt), scored=cnt, chunks=j + 1, n_ctx=N_CTX)
prompts = ["The capital of Kenya is", "def fibonacci(n):", "In 1905, Albert Einstein", "水的化学式是"]
res["greedy"] = {}
for p in prompts:
    x = tok(p, return_tensors="pt")["input_ids"].cuda()
    with torch.no_grad():
        for _ in range(32):                                 # plain forward loop: no cache or fast-path differences
            nxt = model(input_ids=x).logits[0, -1].float().argmax()
            x = torch.cat([x, nxt.view(1, 1)], 1)
    res["greedy"][p] = tok.decode(x[0].tolist())
json.dump(res, open(os.path.join(out, "ref.json"), "w"), ensure_ascii=False, indent=1)
print("REF", json.dumps({k: res[k] for k in ("ppl", "scored", "n_tokens")}))
