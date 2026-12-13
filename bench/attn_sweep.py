#!/usr/bin/env python3
"""attn_sweep.py OUT_JSON - tile sweep of the decode attention kernel _k_attn (INT8 KV cache, 4 KV heads x 6 query heads, head 128)
at batch B over L cache slots (global layer, no window): BN slots per iteration, warps, stages, KV splits NS; each config timed in a
CUDA graph. Bandwidth floor = KV bytes / 3.35 TB/s."""
import itertools
import json
import os
import sys

import torch
import triton

os.environ.setdefault("EPODE_KV8", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
import modeling_epode as me  # noqa: E402

HQ, HK, HD = 24, 4, 128


def gtime(fn, n=30):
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
for B, L in [(int(b), int(l)) for b, l in (x.split("x") for x in os.environ.get("CASES", "64x640,256x640,32x4225,64x4225").split(","))]:
    q = torch.randn(B, HQ, HD, device="cuda", dtype=torch.bfloat16)
    kc = torch.randint(-127, 127, (B, HK, L, HD), device="cuda", dtype=torch.int8); vc = torch.randint_like(kc, -127, 127)
    ks = torch.rand(B, HK, L, device="cuda") * 0.01; vs = torch.rand_like(ks) * 0.01
    pad = torch.zeros(B, device="cuda", dtype=torch.long); wpos = torch.full((1,), L - 1, device="cuda", dtype=torch.long)
    rows = []
    for BN, W, S, NS in itertools.product([32, 64, 128], [2, 4, 8], [1, 2, 3, 4], [1, 2, 4, 8]):
        op = torch.empty(B * HQ * NS, HD, device="cuda"); mp = torch.empty(B * HQ * NS, device="cuda"); lp = torch.empty_like(mp)
        y = torch.empty(B, HQ * HD, device="cuda", dtype=torch.bfloat16); qkv = torch.zeros(B, 2 * HQ * HD + 2 * HK * HD, device="cuda", dtype=torch.bfloat16)

        def run():
            me._k_attn[(B, HK, NS)](q, kc, vc, pad, wpos, op, mp, lp, kc.stride(0), kc.stride(1), HD ** -0.5, 1024, 0, ks, vs, ks.stride(0), ks.stride(1),
                                    HK=HK, G=HQ // HK, GP=16, HD=HD, BN=BN, NS=NS, LOCAL=False, RW=0, KV8=True, num_warps=W, num_stages=S)
            me._k_attn_out[(B, HQ)](op, mp, lp, qkv, y, HQ=HQ, HK=HK, HD=HD, NS=NS, NSP=max(2, me._np2(NS)))
        try:
            rows.append((round(gtime(run), 2), dict(BN=BN, W=W, S=S, NS=NS)))
        except Exception:
            continue
    rows.sort(key=lambda r: r[0])
    floor = B * HK * L * HD * 2 / 3.35e6
    cur = [r for r in rows if r[1] == dict(BN=64, W=4, S=3, NS=max(1, min(triton.cdiv(L, 256), -(-256 // (B * HK)), 32)))]
    res[f"B{B}_L{L}"] = dict(best=rows[0], current=cur[0] if cur else None, top5=rows[:5], floor_us=round(floor, 1))
    print(B, L, "best", rows[0], "current", cur[0] if cur else None, "floor", round(floor, 1), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
