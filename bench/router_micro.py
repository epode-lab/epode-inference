#!/usr/bin/env python3
"""router_micro.py - the 3xTF32 tensor-core router kernel vs cuBLAS fp32 (time per call in a CUDA graph, max error vs fp64)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
import modeling_epode as me  # noqa: E402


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


R = torch.randn(80, 3072, device="cuda") * 0.02
for T in (16, 32, 64, 128, 256, 4096):
    x = torch.randn(T, 3072, device="cuda")
    ref = (x.double() @ R.double().t())
    z = me._router_logits(x, R)
    zc = torch.nn.functional.linear(x, R)
    print(T, "tc_us", gtime(lambda: me._router_logits(x, R)), "cublas_us", gtime(lambda: torch.nn.functional.linear(x, R)),
          "max_err_tc", float((z.double() - ref).abs().max()), "max_err_cublas", float((zc.double() - ref).abs().max()),
          "top2_same", float((z.topk(2).indices.sort(-1).values == zc.topk(2).indices.sort(-1).values).all(-1).float().mean()), flush=True)
