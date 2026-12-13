#!/usr/bin/env python3
"""machete_micro.py OUT_JSON - INT8 weights (symmetric, one scale per output row, as the engine's W8A16 path) through vLLM's Machete
kernel (Hopper mixed-input GEMM, weights uint8b128, one bf16 scale per row as a single K-wide group) against the engine's Triton _k_lin8, per decode shape and batch."""
import json
import os
import sys

import torch

os.environ.setdefault("EPODE_FP8", "1"); os.environ.setdefault("EPODE_FP8_PREFILL", "1"); os.environ.setdefault("EPODE_W8_INT8", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
import modeling_epode as me  # noqa: E402
import vllm._custom_ops as ops  # noqa: E402
from vllm.scalar_type import scalar_types  # noqa: E402

SHAPES = dict(qkv=(8192, 3072), wo=(3072, 3072), sh13=(3072, 3072), sh2=(3072, 1536), dense13=(18432, 3072), dense2=(3072, 9216),
              head=(65536, 3072))
U8 = scalar_types.uint8b128


def gtime(fn, n=50):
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
    return round(best, 2)


def prepack(q):                                       # q int8 (N, K) -> Machete B for uint8b128
    N, K = q.shape
    u = (q.to(torch.int32) + 128).t().contiguous()    # (K, N) values 1..255
    u = u.view(K // 4, 4, N)
    packed = (u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16) | (u[:, 3] << 24)).contiguous()   # (K/4, N) int32, GPTQ-style along K
    return ops.machete_prepack_B(packed.t().contiguous().t(), torch.bfloat16, U8, torch.bfloat16)


print("schedules", len(ops.machete_supported_schedules(torch.bfloat16, U8, torch.bfloat16, None, None, None, torch.bfloat16)), flush=True)
res = {}
for M in [int(v) for v in os.environ.get("MS", "1,8,32,64,128,256").split(",")]:
    for nm, (N, K) in SHAPES.items():
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        q, sc = me._fp8_quant(w)
        ref = torch.nn.functional.linear(x.float(), q.float() * sc[:, None])
        bq = prepack(q)
        gs = sc.to(torch.bfloat16).view(1, N).contiguous()          # one group over K: the per-row scale, in bf16 (Machete's only scale type)
        mach = lambda: ops.machete_mm(x, bq, U8, out_type=torch.bfloat16, b_group_scales=gs, b_group_size=K)
        r = dict(triton_w8=gtime(lambda: me._lin(x, w, (q, sc))), machete_w8=gtime(mach), bf16=gtime(lambda: torch.nn.functional.linear(x, w)))
        r["machete_relerr"] = round(float((mach().float() - ref).norm() / ref.norm()), 5)
        r["triton_relerr"] = round(float((me._lin(x, w, (q, sc)).float() - ref).norm() / ref.norm()), 5)
        r["floor_us"] = round(N * K / 3.35e6, 2)
        res[f"M{M}_{nm}"] = r
        print(M, nm, r, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
