#!/usr/bin/env python3
"""lin_micro.py OUT_JSON - per-call time (us) of the decode linears of Odyssey 15B at batch M, on random weights:
W8A16 INT8 and FP8 (Triton _k_lin8, as the engine), W8A8 FP8 (torch._scaled_mm, row-wise scales), BF16 cuBLAS for reference.
Every call is captured in a CUDA graph of 50 calls, so launch cost is that of the decode graph."""
import json
import os
import sys

import torch

os.environ.setdefault("EPODE_FP8", "1"); os.environ.setdefault("EPODE_FP8_PREFILL", "1")   # Triton W8A16 for every batch size
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
import modeling_epode as me  # noqa: E402

SHAPES = dict(qkv=(8192, 3072), wo=(3072, 3072), sh13=(3072, 3072), sh2=(3072, 1536), dense13=(18432, 3072), dense2=(3072, 9216),
              head=(65536, 3072))


def gtime(fn, n=50):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for _ in range(n):
                fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); best = min(best, a.elapsed_time(b) * 1000 / n)
    return round(best, 2)


res = {}
for M in [int(v) for v in os.environ.get("MS", "1,8,32,64,128,256").split(",")]:
    for nm, (N, K) in SHAPES.items():
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        r = {}
        r["bf16"] = gtime(lambda: torch.nn.functional.linear(x, w))
        me.W8_INT8 = True; qi = me._fp8_quant(w)
        r["w8a16_int8"] = gtime(lambda: me._lin(x, w, qi))
        me.W8_INT8 = False; qf = me._fp8_quant(w)
        r["w8a16_fp8"] = gtime(lambda: me._lin(x, w, qf))
        if me._lin_w8a8(x, *qf) is not None:
            r["w8a8_fp8"] = gtime(lambda: me._lin_w8a8(x, *qf))
            ref = torch.nn.functional.linear(x.float(), (qf[0].float() * qf[1][:, None])).float()
            r["w8a8_relerr"] = round(float((me._lin_w8a8(x, *qf).float() - ref).norm() / ref.norm()), 5)
        r["bytes_w8_us_at_peak"] = round(N * K / 3.35e6, 2)
        res[f"M{M}_{nm}"] = r
        print(M, nm, r, flush=True)
        del w, x, qi, qf
json.dump(res, open(sys.argv[1], "w"), indent=1)
