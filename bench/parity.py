#!/usr/bin/env python3
"""parity.py CKPT CONFIG TOKENIZER TEXT_DIR OUT_JSON - greedy tokens of the fast decode path (64 new tokens, batch 1 for four
prompts, and batches PAR_BS, default 8), to compare two versions of the code token by token."""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
from load import load_odyssey  # noqa: E402

ckpt, config, tokenizer, text_dir, out = sys.argv[1:6]
model, tok = load_odyssey(ckpt, config, tokenizer)
ids = []
for f in sorted(glob.glob(os.path.join(text_dir, "*.jsonl"))):
    for line in open(f):
        ids += tok(json.loads(line)["text"])["input_ids"] + [tok.eos_token_id]
    if len(ids) > 200_000:
        break
ids = torch.tensor(ids)
res = {}
with torch.no_grad():
    for i in range(4):
        x = ids[5000 * i:5000 * i + 300].view(1, -1).cuda()
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=64, do_sample=False, pad_token_id=0, eos_token_id=-1)
        res[f"bs1_{i}"] = y[0, 300:].tolist()
    for nb in [int(v) for v in os.environ.get("PAR_BS", "8").split(",")]:
        x = ids[40000:40000 + nb * 300].view(nb, 300).cuda()
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=64, do_sample=False, pad_token_id=0, eos_token_id=-1)
        res[f"bs{nb}"] = y[:, 300:].tolist()
json.dump(res, open(out, "w"))
print("PARITY_SAVED", out)
