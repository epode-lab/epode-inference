#!/usr/bin/env python3
"""convert_to_hf.py CKPT CONFIG TOKENIZER OUT_DIR - Odyssey 15B checkpoint -> Hugging Face-style directory (config.json, safetensors,
tokenizer) for the vLLM model in epode_vllm.py (architecture EpodeForCausalLM, model_type epode)."""
import json
import os
import sys

import torch
from safetensors.torch import save_file

ckpt, config, tokenizer, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
c = json.load(open(config))
sd = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
sd = sd.get("model", sd)
d, L, H, HK, HD = c["d"], c["n_layer"], c["n_head"], c["n_kv"], c["head_dim"]
FE, FS, FD, ND, E = c["exp_ff"], c["shared_ff"], c["dense_ff"], c["n_dense"], c["n_exp"]
is_global = [(i % c["global_every"] == c["global_every"] - 1) or i == L - 1 for i in range(L)]
W = {}
bf = lambda t: t.detach().to(torch.bfloat16).contiguous()
W["model.embed_tokens.weight"] = bf(sd["emb.weight"] if "emb.weight" in sd else sd["emb.base.weight"])
W["model.norm.weight"] = bf(sd["norm.weight"])
for i in range(L):
    p, q = f"blocks.{i}.", f"model.layers.{i}."
    W[q + "input_layernorm.weight"] = bf(sd[p + "n1.weight"]); W[q + "post_attention_layernorm.weight"] = bf(sd[p + "n2.weight"])
    wqg, wkv = sd[p + "attn.wqg.weight"], sd[p + "attn.wkv.weight"]
    W[q + "self_attn.q_proj.weight"] = bf(wqg[:H * HD]); W[q + "self_attn.gate_proj.weight"] = bf(wqg[H * HD:])
    W[q + "self_attn.k_proj.weight"] = bf(wkv[:HK * HD]); W[q + "self_attn.v_proj.weight"] = bf(wkv[HK * HD:])
    W[q + "self_attn.o_proj.weight"] = bf(sd[p + "attn.wo.weight"])
    W[q + "self_attn.q_norm.weight"] = bf(sd[p + "attn.qn.weight"]); W[q + "self_attn.k_norm.weight"] = bf(sd[p + "attn.kn.weight"])
    if i < ND:
        w13 = sd[p + "ffn.w13.weight"]
        W[q + "mlp.gate_proj.weight"] = bf(w13[:FD]); W[q + "mlp.up_proj.weight"] = bf(w13[FD:]); W[q + "mlp.down_proj.weight"] = bf(sd[p + "ffn.w2.weight"])
    else:
        W[q + "mlp.gate.weight"] = sd[p + "ffn.router"].float().contiguous()
        W[q + "mlp.expert_bias"] = sd[p + "ffn.bias"].float().contiguous()
        w13, w2 = sd[p + "ffn.w13"], sd[p + "ffn.w2"]
        for e in range(E):
            W[q + f"mlp.experts.{e}.gate_proj.weight"] = bf(w13[e, :FE]); W[q + f"mlp.experts.{e}.up_proj.weight"] = bf(w13[e, FE:])
            W[q + f"mlp.experts.{e}.down_proj.weight"] = bf(w2[e])
        s13 = sd[p + "ffn.shared.w13.weight"]
        W[q + "mlp.shared_experts.gate_proj.weight"] = bf(s13[:FS]); W[q + "mlp.shared_experts.up_proj.weight"] = bf(s13[FS:])
        W[q + "mlp.shared_experts.down_proj.weight"] = bf(sd[p + "ffn.shared.w2.weight"])
names = sorted(W); shards, cur, size, idx = [], {}, 0, {}
for n in names:
    cur[n] = W[n]; size += W[n].numel() * W[n].element_size()
    if size > 5e9:
        shards.append(cur); cur, size = {}, 0
if cur:
    shards.append(cur)
for k, sh in enumerate(shards):
    fn = f"model-{k + 1:05d}-of-{len(shards):05d}.safetensors"
    save_file(sh, os.path.join(out, fn), metadata={"format": "pt"})
    idx.update({n: fn for n in sh})
json.dump({"metadata": {}, "weight_map": idx}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
cfg = dict(architectures=["EpodeForCausalLM"], model_type="epode", vocab_size=c["vocab"], hidden_size=d, num_hidden_layers=L,
           num_attention_heads=H, num_key_value_heads=HK, head_dim=HD, num_dense_layers=ND, intermediate_size=FD, num_experts=E,
           num_experts_per_tok=c["top_k"], moe_intermediate_size=FE, num_shared_experts=FS // FE, sliding_window=c["window"],
           layer_types=["full_attention" if g else "sliding_attention" for g in is_global], rope_theta=c["rope_theta"],
           rope_theta_global=c.get("rope_theta_global") or c["rope_theta"], final_logit_softcapping=c["softcap"],
           value_residual_lambda=[0.0] + [float(sd[f"blocks.{i}.attn.lam"].float()) for i in range(1, L)],
           rms_norm_eps=float(torch.finfo(torch.float32).eps), max_position_embeddings=2 * c["seq"], hidden_act="silu",   # RoPE table; trained at seq
           tie_word_embeddings=True, bos_token_id=0, eos_token_id=0, pad_token_id=0, torch_dtype="bfloat16")
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
import shutil
shutil.copy(tokenizer, os.path.join(out, "tokenizer.json"))
json.dump(dict(tokenizer_class="PreTrainedTokenizerFast", bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>",
               add_bos_token=False, add_eos_token=False, model_max_length=c["seq"]), open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
json.dump(dict(bos_token_id=0, eos_token_id=0, pad_token_id=0), open(os.path.join(out, "generation_config.json"), "w"))
print("WROTE", out, len(W), "tensors,", len(shards), "shards")
