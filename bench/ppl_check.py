#!/usr/bin/env python3
"""ppl_check.py CKPT CONFIG TOKENIZER TEXT_FILE - perplexity of the model with the EPODE_* switches in the environment, scored like
llama-perplexity (chunks of N_CTX = 1024 tokens, second half of each chunk), so configurations can be compared on the same tokens.
Also prints the mean per-token NLL difference against a saved run (PPL_REF=path to an earlier run's .npy of per-token NLLs)."""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
from load import load_odyssey  # noqa: E402

ckpt, config, tokenizer, text = sys.argv[1:5]
N_CTX, N_CHUNK = int(os.environ.get("N_CTX", "1024")), int(os.environ.get("N_CHUNK", "64"))
model, tok = load_odyssey(ckpt, config, tokenizer)
ids = tok(open(text).read())["input_ids"]
first, nlls = N_CTX // 2, []
with torch.no_grad():
    for j in range(min(N_CHUNK, len(ids) // N_CTX)):
        x = torch.tensor(ids[j * N_CTX:(j + 1) * N_CTX], device="cuda")[None]
        lp = torch.log_softmax(model(input_ids=x).logits[0].float(), -1)
        nlls.append((-lp[first:N_CTX - 1].gather(-1, x[0, first + 1:, None])[:, 0]).double().cpu().numpy())
nll = np.concatenate(nlls)
out = os.environ.get("PPL_OUT")
if out:
    np.save(out, nll)
msg = f"PPL {math.exp(nll.mean()):.4f} tokens {nll.size}"
ref = os.environ.get("PPL_REF")
if ref and os.path.exists(ref):
    r = np.load(ref); d = nll - r
    msg += f" | vs ref: mean dNLL {d.mean():+.5f} +/- {d.std() / math.sqrt(d.size):.5f} (ppl ratio {math.exp(d.mean()):.5f})"
print(msg, flush=True)
