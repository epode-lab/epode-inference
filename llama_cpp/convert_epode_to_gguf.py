#!/usr/bin/env python3
"""convert_epode_to_gguf.py MODEL_DIR OUT.gguf [--gguf-py DIR] [--name NAME] - any Epode model (Note 0.5B, Verse 1B, Canto 3.3B,
Saga 7B, Odyssey 15B; base or instruct) -> BF16 GGUF for llama.cpp (architecture "epode"; needs the epode model in llama.cpp, see
README.md). Quantize the result with llama-quantize (Q8_0, Q6_K, Q4_K_M, ...).

MODEL_DIR is a Hugging Face model folder: config.json, model.safetensors (or sharded with model.safetensors.index.json),
tokenizer.json, tokenizer_config.json, generation_config.json. All Epode models share one architecture; what differs per model and
is written to the GGUF:
  * sizes (layers, width, heads, experts, top-k, expert / shared / dense widths, leading dense layers);
  * RoPE bases: global layers use rope_theta_global when set (Canto 3.3B: 1e6), else rope_theta; local layers use rope_theta;
  * input embedding scale: config emb_scale when set (Canto 3.3B: 1.0) as epode.embedding_scale, else sqrt(d) (llama.cpp default);
  * tied or separate output head (Canto 3.3B has its own head);
  * tokenizer: byte-level BPE; pre-tokenizer "qwen2" for the 49k (Note, Verse) and 65k (Saga, Odyssey) vocabularies and "dbrx"
    (cl100k) for Canto's 100k vocabulary; ids beyond the tokenizer (embedding rows padded to a multiple of 64) become unused tokens;
  * a leading document token: Note / Verse / Canto tokenizers prepend <|eot|> / <|endoftext|> (add_bos = true); Saga and Odyssey
    prompts start without it (their chat template writes it);
  * end-of-generation tokens from generation_config.json (Saga: <|eot|> and <|reserved_0|>) and the chat template of instruct models.
Tensor mapping (same as convert_odyssey_to_gguf.py):
  attn.wqg (queries, then gates) -> attn_q, attn_gate; attn.wkv (keys, then values) -> attn_k, attn_v
  MLP / expert w13 (gate rows, then up rows) -> ffn_gate(_exps|_shexp), ffn_up(...); ffn.router, ffn.bias -> ffn_gate_inp, exp_probs_b
  attn.lam (layers > 0) -> epode.attention.value_residual_lambda
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("model_dir"); ap.add_argument("out")
ap.add_argument("--gguf-py", default=None, help="gguf-py directory of the llama.cpp checkout (default: installed gguf package)")
ap.add_argument("--name", default=None)
a = ap.parse_args()
if a.gguf_py:
    sys.path.insert(0, a.gguf_py)
import gguf  # noqa: E402
from safetensors import safe_open  # noqa: E402

D = a.model_dir
c = json.load(open(os.path.join(D, "config.json")))
d, L, H, HK, HD = c["d"], c["n_layer"], c["n_head"], c["n_kv"], c["head_dim"]
E, K, FE, FS, FD, ND = c["n_exp"], c.get("moe_top_k", c.get("top_k")), c["exp_ff"], c["shared_ff"], c["dense_ff"], c["n_dense"]
NV = c.get("vocab_size", c.get("vocab"))
assert FS % FE == 0, "shared expert width must be a multiple of the expert width (llama.cpp: n_ff_shexp = n_ff_exp * n_shared)"
is_global = [(i % c["global_every"] == c["global_every"] - 1) or i == L - 1 for i in range(L)]


class Weights:                                       # lazy view over model.safetensors or its shards
    def __init__(self, d):
        idx = os.path.join(d, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
        self.h = [safe_open(os.path.join(d, f), "pt") for f in files]
        self.where = {k: h for h in self.h for k in h.keys()}

    def __contains__(self, k):
        return k in self.where

    def __getitem__(self, k):
        return self.where[k].get_tensor(k)


sd = Weights(D)
name = a.name or os.path.basename(os.path.normpath(D))
w = gguf.GGUFWriter(a.out, "epode")
A = "epode"
w.add_name(name)
w.add_context_length(c.get("seq", c.get("max_position_embeddings", 4096)))
w.add_embedding_length(d)
w.add_block_count(L)
w.add_feed_forward_length(FD)
w.add_head_count(H)
w.add_head_count_kv(HK)
w.add_key_length(HD)
w.add_value_length(HD)
w.add_layer_norm_rms_eps(float(torch.finfo(torch.float32).eps))
w.add_rope_freq_base(float(c.get("rope_theta_global") or c["rope_theta"]))   # global layers
w.add_float32(f"{A}.rope.freq_base_swa", float(c["rope_theta"]))             # sliding-window layers
w.add_sliding_window(c["window"])
w.add_array(f"{A}.attention.sliding_window_pattern", [not g for g in is_global])
w.add_expert_count(E)
w.add_expert_used_count(K)
w.add_expert_feed_forward_length(FE)
w.add_expert_shared_count(FS // FE)
w.add_leading_dense_block_count(ND)
w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
w.add_expert_weights_norm(True)
w.add_expert_weights_scale(1.0)
w.add_float32(f"{A}.final_logit_softcapping", float(c["softcap"]))
if c.get("emb_scale"):
    w.add_float32(f"{A}.embedding_scale", float(c["emb_scale"]))
lam = [0.0] + [float(sd[f"blocks.{i}.attn.lam"].float()) for i in range(1, L)]
w.add_array(f"{A}.attention.value_residual_lambda", lam)
w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)

# ---- tokenizer
t = json.load(open(os.path.join(D, "tokenizer.json")))
tc = json.load(open(os.path.join(D, "tokenizer_config.json"))) if os.path.exists(os.path.join(D, "tokenizer_config.json")) else {}
gc = json.load(open(os.path.join(D, "generation_config.json"))) if os.path.exists(os.path.join(D, "generation_config.json")) else {}
vocab = t["model"]["vocab"]
toks = [None] * NV
for s_, i in vocab.items():
    toks[i] = s_
special = {x["id"]: x["content"] for x in t["added_tokens"]}
for i, s_ in special.items():
    toks[i] = s_
n_pad = 0
for i in range(NV):
    if toks[i] is None:
        toks[i] = f"<|unused_{i}|>"; n_pad += 1
types = [gguf.TokenType.CONTROL if i in special else (gguf.TokenType.UNUSED if toks[i].startswith("<|unused_") else gguf.TokenType.NORMAL)
         for i in range(NV)]
merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"]["merges"]]
rx = [p.get("pattern", {}).get("Regex") for p in (t.get("pre_tokenizer") or {}).get("pretokenizers", []) if p.get("type") == "Split"]
rx = rx[0] if rx else ""
if rx.startswith("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"):
    pre = "qwen2"                                    # single digits (Note, Verse, Saga, Odyssey)
elif rx.startswith("'(?i:[sdmt]|ll|ve|re)") and "\\p{N}{1,3}" in rx:
    pre = "dbrx"                                     # cl100k-style (Canto)
else:
    raise SystemExit(f"unknown pre-tokenizer regex: {rx[:80]}")
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre(pre)
w.add_token_list(toks)
w.add_token_types(types)
w.add_token_merges(merges)
pp = t.get("post_processor") or {}
lead = None
if pp.get("type") == "TemplateProcessing" and pp["single"] and "SpecialToken" in pp["single"][0]:
    lead = pp["single"][0]["SpecialToken"]["id"]
tid = {s_: i for i, s_ in enumerate(toks)}
bos = tid[lead] if lead else tid.get(tc.get("bos_token") or "<|eot|>", 0)
eos_ids = gc.get("eos_token_id", bos)
eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
w.add_bos_token_id(bos)
w.add_eos_token_id(eos_ids[0])
if len(eos_ids) > 1:
    w.add_eot_token_id(eos_ids[1])                   # second end-of-generation token (Saga instruct: <|reserved_0|>)
pad = tid.get(tc.get("pad_token")) if isinstance(tc.get("pad_token"), str) else None
w.add_pad_token_id(pad if pad is not None else bos)
w.add_add_bos_token(lead is not None)                # Note / Verse / Canto: the tokenizer prepends the document token
w.add_add_eos_token(False)
if tc.get("chat_template"):
    w.add_chat_template(tc["chat_template"])
print("tokenizer:", pre, "vocab", NV, "padded", n_pad, "bos", bos, "add_bos", lead is not None, "eos", eos_ids,
      "chat_template", bool(tc.get("chat_template")), flush=True)


def put(nm, x, f32=False):
    x = x.detach()
    if f32 or x.dim() < 2:
        w.add_tensor(nm, x.float().contiguous().numpy())
    else:
        w.add_tensor(nm, x.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16), raw_dtype=gguf.GGMLQuantizationType.BF16)


emb = sd["emb.weight"]
assert emb.shape[0] == NV, (emb.shape, NV)
put("token_embd.weight", emb)
tied = c.get("tie_word_embeddings", True)
if "head.weight" in sd and not (tied or torch.equal(sd["head.weight"], emb)):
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
        put(b + "ffn_gate_inp.weight", sd[p + "ffn.router"], f32=True)
        put(b + "exp_probs_b.bias", sd[p + "ffn.bias"])
        w13 = sd[p + "ffn.w13"]
        put(b + "ffn_gate_exps.weight", w13[:, :FE]); put(b + "ffn_up_exps.weight", w13[:, FE:]); put(b + "ffn_down_exps.weight", sd[p + "ffn.w2"])
        s13 = sd[p + "ffn.shared.w13.weight"]
        put(b + "ffn_gate_shexp.weight", s13[:FS]); put(b + "ffn_up_shexp.weight", s13[FS:]); put(b + "ffn_down_shexp.weight", sd[p + "ffn.shared.w2.weight"])

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file(progress=False)
w.close()
print("WROTE", a.out, os.path.getsize(a.out), flush=True)
