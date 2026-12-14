#!/usr/bin/env python3
"""ref_ppl_hf.py MODEL_DIR TEXT_FILE OUT.json - PyTorch reference for checking a converted Epode GGUF (any family model, Hugging Face
folder, trust_remote_code), scored exactly as llama-perplexity does: the file is tokenized without special tokens, cut into chunks
of N_CTX (default 1024); when the tokenizer prepends a document token (Note / Verse / Canto), llama-perplexity overwrites the first
token of every chunk with it, and so does this script; positions N_CTX/2 .. N_CTX-2 predict the next token. CPU, BF16 weights, fp32
logits. Also writes the token ids of the file (to compare with llama-tokenize) and 32-token greedy continuations of a few prompts."""
import json, math, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
for k in ("EPODE_FP8", "EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_FAST_GEN", "EPODE_DEPLOY", "EPODE_FUSED_ATTN"):
    os.environ[k] = "0"
md, text_file, out = sys.argv[1:4]
N_CTX, N_CHUNK = int(os.environ.get("N_CTX", "1024")), int(os.environ.get("N_CHUNK", "16"))
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
tok = AutoTokenizer.from_pretrained(md, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(md, trust_remote_code=True, torch_dtype=torch.bfloat16).eval()
text = open(text_file).read()
ids = tok(text, add_special_tokens=False)["input_ids"]
lead = tok("x")["input_ids"]; lead = lead[0] if len(lead) > len(tok("x", add_special_tokens=False)["input_ids"]) else None
res = dict(n_tokens=len(ids), lead_token=lead, ids_head=ids[:256])
nll, cnt, first = 0.0, 0, N_CTX // 2
with torch.no_grad():
    for j in range(min(N_CHUNK, len(ids) // N_CTX)):
        x = torch.tensor(ids[j * N_CTX:(j + 1) * N_CTX])[None]
        if lead is not None:
            x[0, 0] = lead
        lp = torch.log_softmax(model(input_ids=x).logits[0].float(), -1)
        tgt = x[0, first + 1:]
        nll -= lp[first:N_CTX - 1].gather(-1, tgt[:, None]).sum().item(); cnt += tgt.numel()
        print("chunk", j, round(math.exp(nll / cnt), 4), flush=True)
res.update(ppl=math.exp(nll / cnt), scored=cnt, chunks=j + 1, n_ctx=N_CTX)
res["greedy"] = {}
for p in ["The capital of Kenya is", "def fibonacci(n):", "水的化学式是"]:
    x = tok(p, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        for _ in range(24):
            x = torch.cat([x, model(input_ids=x).logits[0, -1].float().argmax().view(1, 1)], 1)
    res["greedy"][p] = tok.decode(x[0].tolist(), skip_special_tokens=False)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
print("REF", json.dumps({k: res[k] for k in ("ppl", "scored", "n_tokens", "lead_token")}), flush=True)
