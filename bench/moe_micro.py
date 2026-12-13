#!/usr/bin/env python3
"""moe_micro.py CKPT CONFIG TOKENIZER OUT_JSON - routed-expert time of one MoE layer (real Odyssey weights, deployment config) for T
rows: the engine's Marlin call (vLLM's block-size rule) and every Marlin block size forced; routing from real hidden states is
replaced by uniform random top-2 choices (decode at large batch touches almost every expert). Also the bandwidth floor: bytes of
the distinct experts used / 3.35 TB/s."""
import json
import os
import sys

import torch

os.environ.setdefault("EPODE_DEPLOY", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
import modeling_epode as me  # noqa: E402
from load import load_odyssey  # noqa: E402
from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: E402
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new  # noqa: E402

ckpt, config, tokenizer, out = sys.argv[1:5]
model, tok = load_odyssey(ckpt, config, tokenizer)
model._fp8_prepare()
m = model.blocks[5].ffn
q, c = m._mq, model.config
E, K, D, F = c.n_exp, c.moe_top_k, c.d, c.exp_ff
ws = marlin_make_workspace_new(torch.device("cuda"), 4)
per_exp = 3 * D * F // 2 + 3 * D * F // 128 * 4     # 4-bit codes + g128 scales / zeros (approx.)


def gtime(fn, n=30):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for _ in range(n):
                fn()
    torch.cuda.synchronize(); best = 1e9
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); best = min(best, a.elapsed_time(b) * 1000 / n)
    return round(best, 1)


def forced(x, wt, idx, bs):
    sorted_ids, eids, npad = mm.moe_align_block_size(idx, bs, E, None, ignore_invalid_experts=True)
    return mm._fused_marlin_moe(hidden_states=x, w1=q['w1'][0], w2=q['w2'][0], bias1=None, bias2=None, w1_scale=q['w1'][1], w2_scale=q['w2'][1],
                                topk_weights=wt, topk_ids=idx, num_topk=K, quant_type=mm.ScalarType.from_id(q['qt']),
                                apply_router_weight_on_input=False, expert_map=None, block_size_m=bs, sorted_token_ids=sorted_ids,
                                expert_ids=eids, num_tokens_post_padded=npad, activation=MoEActivation.SILU, activation_func=None,
                                activation_config=None, global_scale1=None, global_scale2=None, w1_zeros=q['w1'][2], w2_zeros=q['w2'][2],
                                workspace=ws, intermediate_cache13=None, intermediate_cache2=None, output=None, mul_topk_weights_in_gemm2=True)


res = {}
for T in [int(v) for v in os.environ.get("TS", "1,8,32,64,128,256").split(",")]:
    g = torch.Generator(device="cuda").manual_seed(T)
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(E, device="cuda", generator=g)[:K] for _ in range(T)]).to(torch.int32)
    wt = torch.full((T, K), 1.0 / K, device="cuda")
    used = int(torch.unique(idx).numel())
    r = dict(experts_used=used, floor_us=round(used * per_exp / 3.35e6, 1))
    r["engine"] = gtime(lambda: mm.fused_marlin_moe(x, q['w1'][0], q['w2'][0], None, None, q['w1'][1], q['w2'][1], wt, idx, quant_type_id=q['qt'],
                                                    global_num_experts=E, activation=MoEActivation.SILU, workspace=ws,
                                                    w1_zeros=q['w1'][2], w2_zeros=q['w2'][2]))
    for bs in (8, 16, 32, 48, 64):
        try:
            r[f"bs{bs}"] = gtime(lambda: forced(x, wt, idx, bs))
        except Exception as e:  # noqa: BLE001
            r[f"bs{bs}"] = str(e)[:60]
    res[f"T{T}"] = r
    print(T, r, flush=True)
json.dump(res, open(out, "w"), indent=1)
