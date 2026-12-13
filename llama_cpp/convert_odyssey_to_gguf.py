#!/usr/bin/env python3
"""convert_odyssey_to_gguf.py CKPT CONFIG TOKENIZER OUT.gguf [--gguf-py DIR] - Odyssey 15B checkpoint -> BF16 GGUF for llama.cpp
(architecture "epode"; needs the epode model in llama.cpp, see README.md).

CKPT is the released checkpoint (a dict with "model" = state dict), CONFIG the model config (config_odyssey15b.json), TOKENIZER
the Hugging Face tokenizer.json. Quantize the result with llama-quantize (e.g. Q8_0, Q4_K_M).

Tensor mapping:
  attn.wqg (2 x n_head x head_dim rows: queries, then gates) -> attn_q, attn_gate
  attn.wkv (keys, then values)                               -> attn_k, attn_v
  MLP / expert w13 (gate rows, then up rows)                 -> ffn_gate(_exps|_shexp), ffn_up(...)
  ffn.router, ffn.bias                                       -> ffn_gate_inp, exp_probs_b (sigmoid router, bias for selection)
  attn.lam (per layer, layers > 0)                           -> epode.attention.value_residual_lambda
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("config"); ap.add_argument("tokenizer"); ap.add_argument("out")
ap.add_argument("--gguf-py", default=None, help="gguf-py directory of the llama.cpp checkout (default: installed gguf package)")
ap.add_argument("--name", default="Odyssey 15B")
a = ap.parse_args()
if a.gguf_py:
    sys.path.insert(0, a.gguf_py)
import gguf  # noqa: E402

c = json.load(open(a.config))
d, L, H, HK, HD = c["d"], c["n_layer"], c["n_head"], c["n_kv"], c["head_dim"]
E, K, FE, FS, FD, ND = c["n_exp"], c["top_k"], c["exp_ff"], c["shared_ff"], c["dense_ff"], c["n_dense"]
assert FS % FE == 0, "shared expert width must be a multiple of the expert width (llama.cpp: n_ff_shexp = n_ff_exp * n_shared)"
is_global = [(i % c["global_every"] == c["global_every"] - 1) or i == L - 1 for i in range(L)]

sd = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=False)
sd = sd.get("model", sd)

w = gguf.GGUFWriter(a.out, "epode")
A = "epode"
w.add_name(a.name)
w.add_context_length(c["seq"])
w.add_embedding_length(d)
w.add_block_count(L)
w.add_feed_forward_length(FD)
w.add_head_count(H)
w.add_head_count_kv(HK)
w.add_key_length(HD)
w.add_value_length(HD)
w.add_layer_norm_rms_eps(float(torch.finfo(torch.float32).eps))   # the model's RMSNorm epsilon (training and reference code)
w.add_rope_freq_base(float(c.get("rope_theta_global") or c["rope_theta"]))   # global layers
w.add_float32(f"{A}.rope.freq_base_swa", float(c["rope_theta"]))             # sliding-window layers
w.add_sliding_window(c["window"])
w.add_array(f"{A}.attention.sliding_window_pattern", [not g for g in is_global])   # true = sliding window
w.add_expert_count(E)
w.add_expert_used_count(K)
w.add_expert_feed_forward_length(FE)
w.add_expert_shared_count(FS // FE)
w.add_leading_dense_block_count(ND)
w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
w.add_expert_weights_norm(True)
w.add_expert_weights_scale(1.0)
w.add_float32(f"{A}.final_logit_softcapping", float(c["softcap"]))
lam = [0.0] + [float(sd[f"blocks.{i}.attn.lam"].float()) for i in range(1, L)]
w.add_array(f"{A}.attention.value_residual_lambda", lam)
w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)

# tokenizer: byte-level BPE with the Qwen2 pre-tokenizer regex; ids 0-31 are control tokens (<|eot|> = 0 ends every document)
t = json.load(open(a.tokenizer))
vocab = t["model"]["vocab"]; n_vocab = len(vocab)
toks = [None] * n_vocab
for s_, i in vocab.items():
    toks[i] = s_
special = {x["id"]: x["content"] for x in t["added_tokens"] if x.get("special")}
for i, s_ in special.items():
    toks[i] = s_
assert all(x is not None for x in toks)
types = [gguf.TokenType.CONTROL if i in special else gguf.TokenType.NORMAL for i in range(n_vocab)]
merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"]["merges"]]
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("qwen2")
w.add_token_list(toks)
w.add_token_types(types)
w.add_token_merges(merges)
w.add_bos_token_id(0)
w.add_eos_token_id(0)
w.add_pad_token_id(0)
w.add_add_bos_token(False)   # training documents are plain text followed by <|eot|>; prompts start without a BOS
w.add_add_eos_token(False)


def put(name, x, f32=False):
    x = x.detach()
    if f32 or x.dim() < 2:
        w.add_tensor(name, x.float().contiguous().numpy())
    else:
        w.add_tensor(name, x.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16), raw_dtype=gguf.GGMLQuantizationType.BF16)


emb = sd["emb.weight"] if "emb.weight" in sd else sd["emb.base.weight"]
put("token_embd.weight", emb)
if "head.weight" in sd and not torch.equal(sd["head.weight"], emb):      # tied in Odyssey; write a separate head only if it differs
    put("output.weight", sd["head.weight"])
put("output_norm.weight", sd["norm.weight"])
for i in range(L):
    p, b = f"blocks.{i}.", f"blk.{i}."
    put(b + "attn_norm.weight", sd[p + "n1.weight"])
    wqg = sd[p + "attn.wqg.weight"]; wkv = sd[p + "attn.wkv.weight"]
    put(b + "attn_q.weight", wqg[:H * HD]); put(b + "attn_gate.weight", wqg[H * HD:])
    put(b + "attn_k.weight", wkv[:HK * HD]); put(b + "attn_v.weight", wkv[HK * HD:])
    put(b + "attn_output.weight", sd[p + "attn.wo.weight"])
    put(b + "attn_q_norm.weight", sd[p + "attn.qn.weight"]); put(b + "attn_k_norm.weight", sd[p + "attn.kn.weight"])
    put(b + "ffn_norm.weight", sd[p + "n2.weight"])
    if i < ND:
        w13 = sd[p + "ffn.w13.weight"]
        put(b + "ffn_gate.weight", w13[:FD]); put(b + "ffn_up.weight", w13[FD:]); put(b + "ffn_down.weight", sd[p + "ffn.w2.weight"])
    else:
        put(b + "ffn_gate_inp.weight", sd[p + "ffn.router"], f32=True)    # the router runs in fp32 in the reference
        put(b + "exp_probs_b.bias", sd[p + "ffn.bias"])
        w13 = sd[p + "ffn.w13"]
        put(b + "ffn_gate_exps.weight", w13[:, :FE]); put(b + "ffn_up_exps.weight", w13[:, FE:]); put(b + "ffn_down_exps.weight", sd[p + "ffn.w2"])
        s13 = sd[p + "ffn.shared.w13.weight"]
        put(b + "ffn_gate_shexp.weight", s13[:FS]); put(b + "ffn_up_shexp.weight", s13[FS:]); put(b + "ffn_down_shexp.weight", sd[p + "ffn.shared.w2.weight"])

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file(progress=True)
w.close()
print("WROTE", a.out, os.path.getsize(a.out))
