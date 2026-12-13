#!/usr/bin/env python3
"""a8i_micro.py OUT_JSON - INT8-activation x INT8-weight GEMM (activation quantization + _k_lin8a8) against the engine's W8A16 kernel
with the per-GPU tiles, per decode shape and batch; small tile sweep for _k_lin8a8; error vs the fp32 product with the same weights."""
import itertools
import json
import os
import sys

import torch
import triton

os.environ.setdefault("EPODE_FP8", "1"); os.environ.setdefault("EPODE_FP8_PREFILL", "1"); os.environ.setdefault("EPODE_W8_INT8", "1")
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
    return round(best, 2)


res = {}
for M in [int(v) for v in os.environ.get("MS", "32,64,128,256").split(",")]:
    for nm, (N, K) in SHAPES.items():
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        x[:, :8] *= 20                                  # a few outlier channels, as real activations have
        q, sc = me._fp8_quant(w)
        ref = torch.nn.functional.linear(x.float(), q.float() * sc[:, None])
        r = dict(w8a16=gtime(lambda: me._lin(x, w, (q, sc))))
        best = None
        for BM, BN, BK, W, S in itertools.product([32, 64, 128], [64, 128, 256], [64, 128], [4, 8], [3, 4]):
            if BM > max(32, M) or BM * BN > 128 * 256:
                continue
            me.A8I_CFG.update(BM=BM, BN=BN, BK=BK, W=W, S=S)
            try:
                t = gtime(lambda: me._lin_a8i(x, q, sc))
            except Exception:
                continue
            if best is None or t < best[0]:
                best = (t, dict(BM=BM, BN=BN, BK=BK, W=W, S=S))
        me.A8I_CFG.update(best[1])
        r.update(a8i=best[0], a8i_cfg=best[1])
        r["a8i_relerr"] = round(float((me._lin_a8i(x, q, sc).float() - ref).norm() / ref.norm()), 5)
        r["w8a16_relerr"] = round(float((me._lin(x, w, (q, sc)).float() - ref).norm() / ref.norm()), 5)
        res[f"M{M}_{nm}"] = r
        print(M, nm, r, flush=True)
        json.dump(res, open(sys.argv[1], "w"), indent=1)
