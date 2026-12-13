#!/usr/bin/env python3
"""lin8_sweep.py OUT_JSON - tile sweep of the W8A16 kernel _k_lin8 (INT8 weights, one scale per row) for the decode shapes of
Odyssey 15B at batch M; every config timed inside a CUDA graph of 50 calls. Prints the best config per (M, shape)."""
import itertools
import json
import os
import sys

import torch
import triton

os.environ.setdefault("EPODE_FP8", "1"); os.environ.setdefault("EPODE_W8_INT8", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
import modeling_epode as me  # noqa: E402

SHAPES = dict(qkv=(8192, 3072), wo=(3072, 3072), sh2=(3072, 1536), dense13=(18432, 3072), dense2=(3072, 9216), head=(65536, 3072))


def gtime(fn, n=50):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            for _ in range(n):
                fn()
    torch.cuda.synchronize(); best = 1e9
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); best = min(best, a.elapsed_time(b) * 1000 / n)
    return best


res = {}
for M in [int(v) for v in os.environ.get("MS", "16,32,64,128,256").split(",")]:
    for nm, (N, K) in SHAPES.items():
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        q, sc = me._fp8_quant(w)
        y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        rows = []
        for BM, BN, BK, W, S in itertools.product([16, 32, 64, 128], [16, 32, 64, 128], [64, 128, 256], [2, 4, 8], [2, 3, 4]):
            if BM > max(16, M) or BM * BN > 128 * 128 or (BM * BN >= 64 * 64 and W == 2) or (BM * BN <= 32 * 32 and W == 8):
                continue
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            try:
                t = gtime(lambda: me._k_lin8[grid](x, q, sc, y, M, N, x.stride(0), K=K, BM=BM, BN=BN, BK=BK, num_warps=W, num_stages=S))
            except Exception:
                continue
            rows.append((round(t, 2), dict(BM=BM, BN=BN, BK=BK, W=W, S=S)))
        rows.sort(key=lambda r: r[0])
        res[f"M{M}_{nm}"] = dict(best=rows[0][1], us=rows[0][0], top5=rows[:5], floor_us=round(N * K / 3.35e6, 2))
        print(M, nm, rows[0], "floor", round(N * K / 3.35e6, 2), flush=True)
        json.dump(res, open(sys.argv[1], "w"), indent=1)
